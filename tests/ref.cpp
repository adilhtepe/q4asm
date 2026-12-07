// Reference tool for checking q4asm: runs the llama.cpp build of the fork on a token list.
//
//   ref <model.gguf> tokens "<text>"                 print the token ids of a text
//   ref <model.gguf> logits <out.bin> <id> <id> ...  decode the ids one batch, write the logits
//                                                    of every position (f32, n_tokens x n_vocab)
//   ref <model.gguf> argmax <chunk> <id> <id> ...    decode the ids in batches of <chunk>, print
//                                                    the argmax of the logits of every position
//                                                    and the negative log-likelihood of the
//                                                    next id of the list
//   ref <model.gguf> dump <dir> <id> <id> ...        as logits, and write every named graph
//                                                    node to <dir>/<name>#<k>.bin (f32 nodes
//                                                    only; k counts the nodes of that name,
//                                                    from 0) with <dir>/index.txt: name, type,
//                                                    shape
// Build: see the Makefile target build/ref.
#include "llama.h"
#include "ggml.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <map>
#include <string>
#include <vector>

static std::string g_dir;
static FILE * g_index = nullptr;
static std::map<std::string, int> g_seen;

static bool on_node(struct ggml_tensor * t, bool ask, void *) {
    if (ask) return true;
    fprintf(g_index, "%s\t%s\t%lld,%lld,%lld,%lld\n", t->name, ggml_type_name(t->type),
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
    if (t->type != GGML_TYPE_F32 || t->name[0] == 0) return true;
    std::string name = t->name;
    for (auto & c : name) if (c == '/' || c == ' ') c = '_';
    FILE * f = fopen((g_dir + "/" + name + "#" + std::to_string(g_seen[name]++) + ".bin").c_str(), "wb");
    if (!f) return true;
    std::vector<uint8_t> buf(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    fwrite(buf.data(), 1, buf.size(), f);
    fclose(f);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: see the comment at the top of ref.cpp\n"); return 2; }
    const std::string cmd = argv[2];
    llama_backend_init();
    llama_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);
    auto mp = llama_model_default_params();
    mp.vocab_only = cmd == "tokens";
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "ref: cannot load the model\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    if (cmd == "tokens") {
        std::vector<llama_token> ids(strlen(argv[3]) + 16);
        int n = llama_tokenize(vocab, argv[3], strlen(argv[3]), ids.data(), ids.size(), false, true);
        for (int i = 0; i < n; i++) printf("%d%c", ids[i], i + 1 < n ? ' ' : '\n');
        return 0;
    }

    std::vector<llama_token> ids;
    for (int i = 4; i < argc; i++) ids.push_back(atoi(argv[i]));
    auto cp = llama_context_default_params();
    cp.n_ctx = cmd == "argmax" ? 16384 : 4096;
    cp.n_batch = 2048;
    cp.n_threads = cp.n_threads_batch = 24;
    if (cmd == "dump") {
        g_dir = argv[3];
        g_index = fopen((g_dir + "/index.txt").c_str(), "w");
        if (!g_index) { fprintf(stderr, "ref: cannot write to %s\n", argv[3]); return 1; }
        cp.cb_eval = on_node;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ref: cannot create the context\n"); return 1; }
    if (cmd == "argmax") {
        const int chunk = atoi(argv[3]);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        llama_batch b = llama_batch_init(chunk, 0, 1);
        for (size_t at = 0; at < ids.size(); at += chunk) {
            b.n_tokens = std::min<size_t>(chunk, ids.size() - at);
            for (int i = 0; i < b.n_tokens; i++) {
                b.token[i] = ids[at + i]; b.pos[i] = at + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 1;
            }
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "ref: decode failed\n"); return 1; }
            for (int i = 0; i < b.n_tokens; i++) {
                const float * l = llama_get_logits_ith(ctx, i);
                int best = 0;
                for (int v = 1; v < n_vocab; v++) if (l[v] > l[best]) best = v;
                // negative log-likelihood of the token that follows in the list
                double sum = 0;
                for (int v = 0; v < n_vocab; v++) sum += exp((double) l[v] - l[best]);
                const size_t next = at + i + 1;
                const double nll = next < ids.size() ? log(sum) + l[best] - l[ids[next]] : 0.0;
                printf("pos %zu: argmax %d (%.4f) nll %.6f\n", at + i, best, l[best], nll);
            }
            fflush(stdout);
        }
        return 0;
    }
    llama_batch batch = llama_batch_init(ids.size(), 0, 1);
    for (size_t i = 0; i < ids.size(); i++) {
        batch.token[i] = ids[i]; batch.pos[i] = i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = 1;
    }
    batch.n_tokens = ids.size();
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "ref: decode failed\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(vocab);
    FILE * f = fopen(cmd == "dump" ? (g_dir + "/logits.bin").c_str() : argv[3], "wb");
    for (size_t i = 0; i < ids.size(); i++) {
        const float * l = llama_get_logits_ith(ctx, i);
        fwrite(l, sizeof(float), n_vocab, f);
        int best = 0;
        for (int v = 1; v < n_vocab; v++) if (l[v] > l[best]) best = v;
        printf("pos %zu: argmax %d (%.4f)\n", i, best, l[best]);
    }
    fclose(f);
    if (g_index) fclose(g_index);
    return 0;
}
