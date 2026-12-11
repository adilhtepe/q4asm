// q4g: a forward pass of qwen4exp with every layer on the iGPU (OpenCL).  Stage 1 of
// LLM-opti/input/ideas/igpu-full-pass-design.md: the trunk from an empty state, contexts up
// to 16384 tokens (block-sparse attention above 2051), logits of the last token of every batch.
// The mathematics is SPEC.md's; the kernels are gpu/q4g.cl.
//
// One pass enqueues the kernels of all blocks and waits once (unless -p or -d).
//
//   gcc -O2 -o build/q4g gpu/q4g.c -l:libOpenCL.so.1 -lm
//   build/q4g [-n blocks] [-b batch] [-d dumpfile] [-p] [-r repeats] <id,id,...> <model part 1> <model part 2>
//     -n  load and run only the first n blocks (development; the logits are then meaningless)
//     -b  tokens per batch (default 128, up to 512)
//     -d  write q4asm's dump format (40-byte header, floats) for bench/dump_cmp.py
//     -p  wait after every stage and print where the time goes
//     -a  print the argmax of every position and its margin over the second (checks; slow)
//     -r  run the ids this many times, each from an empty state (timing)
//     -k  write the state after the ids as a file of kept conversations for `q4asm serve -k`
//     -M  the draft-block file the server is started with (it is part of the file's model id)
#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

// OpenCL through libOpenCL.so.1; the headers are not installed on the laptop.
typedef struct _p *cl_platform_id; typedef struct _d *cl_device_id; typedef struct _c *cl_context;
typedef struct _q *cl_command_queue; typedef struct _m *cl_mem; typedef struct _g *cl_program;
typedef struct _k *cl_kernel; typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong;
cl_int clGetPlatformIDs(cl_uint, cl_platform_id *, cl_uint *);
cl_int clGetDeviceIDs(cl_platform_id, cl_ulong, cl_uint, cl_device_id *, cl_uint *);
cl_context clCreateContext(const intptr_t *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
cl_command_queue clCreateCommandQueue(cl_context, cl_device_id, cl_ulong, cl_int *);
cl_mem clCreateBuffer(cl_context, cl_ulong, size_t, void *, cl_int *);
cl_program clCreateProgramWithSource(cl_context, cl_uint, const char **, const size_t *, cl_int *);
cl_int clBuildProgram(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
cl_int clGetProgramBuildInfo(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
cl_kernel clCreateKernel(cl_program, const char *, cl_int *);
cl_int clSetKernelArg(cl_kernel, cl_uint, size_t, const void *);
cl_int clEnqueueNDRangeKernel(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, void *, void *);
cl_int clEnqueueReadBuffer(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, void *, void *);
cl_int clEnqueueWriteBuffer(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *, cl_uint, void *, void *);
cl_int clFinish(cl_command_queue);
cl_int clFlush(cl_command_queue);
enum { CL_RW = 1, CL_RO = 4, CL_USE_HOST = 8, CL_COPY_HOST = 32 };

enum { TMAX = 512, CTX = 16384, NCMAX = 2064, G = 16, GEMAX = 16, NVOC = 248320 };
static int GE = 4, FG = 4;                    // tokens per work item of an expert product, of a float product
static cl_context ctx; static cl_command_queue q; static cl_device_id dev;
static int T, TG, NG, prof, all; static FILE *dumpf;
static int opt_ple = 1, opt_rt = 0; static cl_kernel k_f32w, k_f32h, k_f32x;
static int opt_fuse = 1, opt_d4 = 0, opt_g4 = 0, opt_att = 0, opt_mx = 1;      // development switches (Q4G_FUSE, Q4G_D4, Q4G_G4 = 0 turns one off)

static void die(const char *fmt, ...) { va_list ap; va_start(ap, fmt); fputs("q4g: ", stderr); vfprintf(stderr, fmt, ap); fputc('\n', stderr); exit(1); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// ---- GGUF ----------------------------------------------------------------------------------
typedef struct { char name[80]; uint32_t type, nd; uint64_t d[4], size; const uint8_t *data; } tens;
static tens tt[1024]; static int ntt;
enum { F32 = 0, F16 = 1, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ4_NL = 20, BF16 = 30 };
static uint64_t r64(const uint8_t **p) { uint64_t v; memcpy(&v, *p, 8); *p += 8; return v; }
static uint32_t r32(const uint8_t **p) { uint32_t v; memcpy(&v, *p, 4); *p += 4; return v; }
static void skip(const uint8_t **p, uint32_t t) {
    static const int sz[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (t == 8) { uint64_t n = r64(p); *p += n; }
    else if (t == 9) { uint32_t et = r32(p); uint64_t n = r64(p); if (et == 8 || et == 9) for (uint64_t i = 0; i < n; i++) skip(p, et); else *p += n * sz[et]; }
    else if (t < 13) *p += sz[t];
    else die("unknown metadata type %u", t);
}
static void gguf(const char *path) {
    int fd = open(path, O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st)) die("cannot open %s", path);
    const uint8_t *m = mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0), *p = m;
    if (m == MAP_FAILED) die("cannot map %s", path);
    if (r32(&p) != 0x46554747) die("%s is not a GGUF file", path);
    r32(&p); uint64_t nt = r64(&p), nkv = r64(&p), align = 32; int first = ntt;
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl = r64(&p); const char *k = (const char *) p; p += kl; uint32_t t = r32(&p);
        if (kl == 17 && !memcmp(k, "general.alignment", 17) && t == 4) { const uint8_t *z = p; align = r32(&z); }
        skip(&p, t);
    }
    for (uint64_t i = 0; i < nt; i++) {
        tens *x = &tt[ntt++]; uint64_t nl = r64(&p);
        if (ntt > 1024 || nl >= sizeof x->name) die("tensor table");
        memcpy(x->name, p, nl); x->name[nl] = 0; p += nl; x->nd = r32(&p);
        uint64_t n = 1; for (uint32_t j = 0; j < x->nd; j++) { x->d[j] = r64(&p); n *= x->d[j]; }
        x->type = r32(&p); x->data = (const uint8_t *) r64(&p);
        int bb = x->type == F32 ? 4 : x->type == F16 || x->type == BF16 ? 2 : x->type == Q8_0 ? 34 : x->type == Q4_K ? 144 : x->type == Q5_K ? 176
               : x->type == Q6_K ? 210 : x->type == IQ4_NL ? 18 : 0, vb = x->type == F32 || x->type == F16 || x->type == BF16 ? 1 : x->type == Q8_0 || x->type == IQ4_NL ? 32 : 256;
        x->size = bb ? n / vb * bb : 0;
    }
    uint64_t base = ((uint64_t) (p - m) + align - 1) / align * align;
    for (int i = first; i < ntt; i++) tt[i].data = m + base + (uint64_t) tt[i].data;
}
static tens *find(const char *fmt, ...) {
    char name[96]; va_list ap; va_start(ap, fmt); vsnprintf(name, sizeof name, fmt, ap);
    for (int i = 0; i < ntt; i++) if (!strcmp(tt[i].name, name)) return &tt[i];
    die("the model has no tensor %s", name); return 0;
}

// ---- weights -------------------------------------------------------------------------------
static size_t pg(size_t n) { return (n + 4095) & ~(size_t) 4095; }
static double host_bytes;
static void *amap(size_t n) { void *p = mmap(0, pg(n), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (p == MAP_FAILED) die("out of memory"); host_bytes += pg(n); return p; }
static cl_mem hostbuf(void *p, size_t n) { cl_int e; cl_mem m = clCreateBuffer(ctx, CL_RO | CL_USE_HOST, pg(n), p, &e); if (e) die("the driver refused a buffer of %zu bytes (%d)", n, e); return m; }
static cl_mem rwbuf(size_t n) {              // zeroed
    cl_int e; cl_mem m = clCreateBuffer(ctx, CL_RW, n, 0, &e); if (e) die("buffer of %zu bytes (%d)", n, e);
    void *z = calloc(1, n); clEnqueueWriteBuffer(q, m, 1, 0, n, z, 0, 0, 0); free(z); return m;
}
// Q8_0 [n, rows] -> rows of (n/32 half scales, n int8), word-aligned.
static cl_mem w_q8(tens *x) {
    if (x->type != Q8_0 || x->nd != 2 || x->d[0] % 64) die("%s: not a Q8_0 matrix this engine can repack", x->name);
    size_t n = x->d[0], rows = x->d[1], nb = n / 32, rb = 2 * nb + n; uint8_t *dst = amap(rows * rb); const uint8_t *s = x->data;
    for (size_t r = 0; r < rows; r++) { uint8_t *row = dst + r * rb;
        for (size_t b = 0; b < nb; b++, s += 34) { memcpy(row + 2 * b, s, 2); memcpy(row + 2 * nb + 32 * b, s + 2, 32); } }
    return hostbuf(dst, rows * rb);
}
// Q6_K blocks of 210 bytes -> 212, so that every block starts on a word.
static cl_mem w_k6(tens *x) { size_t nb = x->size / 210; uint8_t *dst = amap(nb * 212);
    for (size_t i = 0; i < nb; i++) memcpy(dst + i * 212, x->data + i * 210, 210);
    return hostbuf(dst, nb * 212); }
static cl_mem w_raw(tens *x) { void *dst = amap(x->size); memcpy(dst, x->data, x->size); return hostbuf(dst, x->size); }
static float *t_f32(tens *x, size_t *count) {
    size_t n = 1; for (uint32_t j = 0; j < x->nd; j++) n *= x->d[j];
    float *f = malloc(n * 4); if (count) *count = n;
    if (x->type == F32) memcpy(f, x->data, n * 4);
    else if (x->type == F16) for (size_t i = 0; i < n; i++) { _Float16 h; memcpy(&h, x->data + 2 * i, 2); f[i] = (float) h; }
    else if (x->type == BF16) for (size_t i = 0; i < n; i++) { uint16_t h; memcpy(&h, x->data + 2 * i, 2); uint32_t u = (uint32_t) h << 16; memcpy(&f[i], &u, 4); }
    else die("%s: not a float tensor", x->name);
    return f;
}
static cl_mem fbuf(const float *f, size_t n) { cl_int e; cl_mem m = clCreateBuffer(ctx, CL_RO | CL_COPY_HOST, n * 4, (void *) f, &e); if (e) die("buffer (%d)", e); return m; }
static uint16_t f2h(float f) { uint32_t u; memcpy(&u, &f, 4); uint32_t s = u >> 16 & 0x8000, m = u & 0x7fffff; int e = (int) (u >> 23 & 255) - 127 + 15;
    if (e >= 31) return s | 0x7c00; if (e <= 0) { if (e < -10) return s; m |= 0x800000; return s | (m >> (14 - e)); } return s | e << 10 | m >> 13; }
static float h2f(uint16_t h) { int e = h >> 10 & 31; uint32_t m = h & 1023; float v = e ? ldexpf((float) (m | 1024), e - 25) : ldexpf((float) m, -24); return h & 0x8000 ? -v : v; }
// a float tensor as halves; reports how many values the conversion changes
static cl_mem w_half(tens *x) { size_t n; float *f = t_f32(x, &n); uint16_t *h = malloc(n * 2); size_t bad = 0;
    for (size_t i = 0; i < n; i++) { h[i] = f2h(f[i]); if (h2f(h[i]) != f[i]) bad++; }
    printf("q4g: %s as halves: %zu of %zu values change\n", x->name, bad, n);
    cl_int e; cl_mem m = clCreateBuffer(ctx, CL_RO | CL_COPY_HOST, n * 2, h, &e); if (e) die("buffer (%d)", e); free(f); free(h); return m; }
static cl_mem w_f32(tens *x) { size_t n; float *f = t_f32(x, &n); cl_mem m = fbuf(f, n); free(f); return m; }
// conv weights [4, 8192] (flat k + 4c) -> [k][8192]
static cl_mem w_conv(tens *x) { size_t n; float *f = t_f32(x, &n), *g = malloc(n * 4);
    for (int c = 0; c < 8192; c++) for (int k = 0; k < 4; k++) g[k * 8192 + c] = f[k + 4 * c];
    cl_mem m = fbuf(g, n); free(f); free(g); return m; }

static cl_kernel k_kq4, k_kq5, k_kq6, k_kq24, k_kq25;
typedef struct {
    int lin;
    cl_mem an, adi, aup, fn, fdi, fup, router, eg, eu, ed, sg, su, sd;
    cl_kernel kg, kd, kg2;                                       // the expert kernels for this block's formats
    cl_mem qkvg, ba, conv, dtb, ssa, snorm, sout, S, CW;      // linear attention
    cl_mem aq, ak, av, ao, qnorm, knorm, Kc, Vc;              // full attention
    cl_mem ikp, iqp, ikn, iqn, Kr, Pk; float *iknorm;                            // indexer: key projection, raw keys [CTX][128], norm gamma
} blk;
static blk B[40]; static int NB = 40;
static cl_mem ple_keyh, ple_valueh, ple_key, ple_value, ple_nk, ple_nq, ple_nc, ple_conv, PH, o_norm, o_down, o_up, o_w;
static tens *t_embd, *t_ple;

static void load_block(int il) {
    blk *b = &B[il]; b->lin = il % 4 != 3;
#define W(n) find("blk.%d." n ".weight", il)
    b->an = w_f32(W("hc_attn_norm")); b->adi = w_q8(W("hc_attn_down_inject")); b->aup = w_q8(W("hc_attn_up"));
    b->fn = w_f32(W("hc_ffn_norm")); b->fdi = w_q8(W("hc_ffn_down_inject")); b->fup = w_q8(W("hc_ffn_up"));
    float *r = malloc(257 * 2048 * 4), *a = t_f32(W("ffn_gate_inp"), 0), *s = t_f32(W("ffn_gate_inp_shexp"), 0);
    memcpy(r, a, 256 * 2048 * 4); memcpy(r + 256 * 2048, s, 2048 * 4); b->router = fbuf(r, 257 * 2048); free(r); free(a); free(s);
    tens *g = W("ffn_gate_exps"), *u = W("ffn_up_exps"), *d = W("ffn_down_exps");
    if (g->type != u->type || (g->type != Q4_K && g->type != Q5_K) || (d->type != Q5_K && d->type != Q6_K)) die("block %d: expert formats this engine has no kernel for", il);
    b->eg = w_raw(g); b->eu = w_raw(u); b->ed = d->type == Q6_K ? w_k6(d) : w_raw(d);
    b->kg = g->type == Q4_K ? k_kq4 : k_kq5; b->kg2 = g->type == Q4_K ? k_kq24 : k_kq25; b->kd = d->type == Q6_K ? k_kq6 : k_kq5;
    b->sg = w_q8(W("ffn_gate_shexp")); b->su = w_q8(W("ffn_up_shexp")); b->sd = w_q8(W("ffn_down_shexp"));
    if (b->lin) {
        b->qkvg = w_q8(W("attn_qkv_gate")); b->ba = w_q8(W("ssm_beta_alpha")); b->conv = w_conv(W("ssm_conv1d"));
        b->dtb = w_f32(find("blk.%d.ssm_dt.bias", il)); b->ssa = w_f32(find("blk.%d.ssm_a", il));
        b->snorm = w_f32(W("ssm_norm")); b->sout = w_q8(W("ssm_out"));
        b->S = rwbuf(32 * 128 * 128 * 4); b->CW = rwbuf(3 * 8192 * 4);
    } else {
        b->aq = w_q8(W("attn_q")); b->ak = w_q8(W("attn_k")); b->av = w_q8(W("attn_v")); b->ao = w_q8(W("attn_output"));
        b->qnorm = w_f32(W("attn_q_norm")); b->knorm = w_f32(W("attn_k_norm"));
        b->Kc = rwbuf((size_t) CTX * 512 * 2); b->Vc = rwbuf((size_t) CTX * 512 * 2);
        b->ikp = w_f32(W("indexer.k_proj")); b->iknorm = t_f32(W("indexer.k_norm"), 0); b->Kr = rwbuf((size_t) CTX * 128 * 4);
        b->iqp = w_f32(W("indexer.q_proj")); b->ikn = w_f32(W("indexer.k_norm")); b->iqn = w_f32(W("indexer.q_norm")); b->Pk = rwbuf((size_t) CTX / 4 * 128 * 4);
    }
    if (il == 1) {
        ple_key = w_f32(W("ple_key")); if (opt_ple == 2 || getenv("Q4G_AB")) { ple_keyh = w_half(W("ple_key")); ple_valueh = w_half(W("ple_value")); } ple_value = w_f32(W("ple_value")); ple_nk = w_f32(W("ple_norm_key"));
        ple_nq = w_f32(W("ple_norm_query")); ple_nc = w_f32(W("ple_norm_conv")); ple_conv = w_conv(W("ple_conv1d")); PH = rwbuf(9 * 8192 * 4);
    }
#undef W
}

// ---- kernels -------------------------------------------------------------------------------
static cl_kernel k_q80, k_q8k, k_q8p, k_f32p, k_kq4, k_kq5, k_kq6, k_q6k, k_rmsn, k_hc_mix, k_hc_comb, k_conv4, k_win_upd, k_delta,
                 k_rope, k_st16, k_att_sc, k_att_sm, k_att_out, k_ipool, k_iscore, k_isel, k_kq24, k_kq25, k_q8p4, k_delta4, k_att_sc2, k_rss, k_q80n, k_hc_mix2, k_route, k_group, k_ffn_sum, k_ple_gate, k_ple_gv;
static cl_program build(const char *src, const char *opt) {
    cl_int e; cl_program p = clCreateProgramWithSource(ctx, 1, &src, 0, &e);
    if (clBuildProgram(p, 1, &dev, opt, 0, 0)) { static char log[1 << 18]; clGetProgramBuildInfo(p, dev, 0x1183, sizeof log, log, 0); fputs(log, stderr); die("the kernels did not compile"); }
    return p;
}
static cl_kernel kern(cl_program p, const char *name) { cl_int e; cl_kernel k = clCreateKernel(p, name, &e); if (e) die("no kernel %s (%d)", name, e); return k; }
// Set the arguments of a kernel: per letter m a buffer, i an int, f a float.
static void args(cl_kernel k, const char *f, ...) {
    va_list ap; va_start(ap, f); cl_int e = 0;
    for (int i = 0; f[i] && !e; i++) {
        if (f[i] == 'm') { cl_mem m = va_arg(ap, cl_mem); e = clSetKernelArg(k, i, sizeof m, &m); }
        else if (f[i] == 'i') { cl_int v = va_arg(ap, int); e = clSetKernelArg(k, i, 4, &v); }
        else { float v = (float) va_arg(ap, double); e = clSetKernelArg(k, i, 4, &v); }
        if (e) die("kernel argument %d (%d)", i, e);
    }
    va_end(ap);
}
static void run(cl_kernel k, size_t g0, size_t g1) { size_t g[2] = { g0, g1 }; cl_int e = clEnqueueNDRangeKernel(q, k, g1 ? 2 : 1, 0, g, 0, 0, 0, 0); if (e) die("enqueue (%d)", e); }

// ---- profile and dump ----------------------------------------------------------------------
static struct { const char *name; double s; } st[64]; static int nst, cur = -1; static double tlast;
static void stage(const char *name) {
    if (!prof) return;
    clFinish(q); double t = now(); if (cur >= 0) st[cur].s += t - tlast;
    for (cur = 0; cur < nst && strcmp(st[cur].name, name); cur++);
    if (cur == nst) { st[nst].name = name; st[nst++].s = 0; }
    tlast = now();
}
static int pos0; static float *dtmp;
static void dump(const char *name, int il, int half, cl_mem buf, int base, int stride, int n) {
    if (!dumpf) return;
    clFinish(q);
    if (clEnqueueReadBuffer(q, buf, 1, 0, (size_t) T * stride * 4, dtmp, 0, 0, 0)) die("dump read %s", name);
    for (int t = 0; t < T; t++) {
        char h[40] = {0}; strncpy(h, name, 23); int32_t v[4] = { il, half, pos0 + t, n }; memcpy(h + 24, v, 16);
        fwrite(h, 1, 40, dumpf); fwrite(dtmp + (size_t) t * stride + base, 4, n, dumpf);
    }
}

// ---- the pass ------------------------------------------------------------------------------
static cl_mem bR, bXn, bLi, bAq, bAd, bGate, bX, bPz, bCv, bQk, bBa, bDo, bOn, bA, bKf, bVf, bQn, bKn, bOf,
              bLg, bSc, bSc2, bIdx, bNsel, bIq, bSel, bWt, bSlot, bGrp, bAq2, bAd2, bBs2, bGt, bUp, bAq3, bAd3, bBs3, bEx, bSg, bSu, bSh, bF, bPle, bG4, bG4x, bLogits;
#define EPSF 1e-6

// 3.1: bR -> out (2048 per token) and bLi (the raw sums of the 260 rows).
static void mix(cl_mem norm, cl_mem di, cl_mem up, cl_mem out, int head) {
    int rows = head ? 256 : 260, fused = opt_mx && (!dumpf || getenv("Q4G_DUMPMX"));   // a dump shows the normed streams, which the fused path does not form
    if (fused) {
        args(k_rss, "mm", bR, bG4x); run(k_rss, 4, T);
        args(k_q80n, "mmmmm", bR, norm, bG4x, bAq, bAd); run(k_q80n, 256, T);
    } else {
        args(k_rmsn, "miiimiiimiiiff", bR, 0, 8192, 2048, bXn, 0, 8192, 2048, norm, 2048, 1, 2048, EPSF, 1.0); run(k_rmsn, 4, T);
        args(k_q80, "miimiiiimm", bXn, 0, 8192, bXn, 0, 0, 0, 8192, bAq, bAd); run(k_q80, 256, T);
    }
    stage("mixer: down");
    { cl_kernel k = opt_g4 ? k_q8p4 : k_q8p; args(k, "mmmmiiiii", di, bAq, bAd, bLi, 0, 260, 8192, T, rows); run(k, rows, opt_g4 ? (T + 3) / 4 : TG); }
    stage("mixer: up");
    args(k_q80, "miimiiiimm", bLi, 0, 260, bLi, 0, 0, 1, 256, bAq, bAd); run(k_q80, 8, T);
    args(k_q8p, "mmmmiiiii", up, bAq, bAd, bGate, 0, 8192, 256, T, 8192); run(k_q8p, 8192, TG);
    stage("mixer: gate");
    if (fused) { args(k_hc_mix2, "mmmmm", bR, norm, bG4x, bGate, out); run(k_hc_mix2, 128, T); }
    else { args(k_hc_mix, "mmm", bXn, bGate, out); run(k_hc_mix, 128, T); }
}
static void prod(cl_mem w, cl_mem y, int yts, int n, int rows) {
    cl_kernel k = opt_g4 && rows <= 512 ? k_q8p4 : k_q8p;
    args(k, "mmmmiiiii", w, bAq, bAd, y, 0, yts, n, T, rows); run(k, rows, k == k_q8p4 ? (T + 3) / 4 : TG);
}
static void quant(cl_mem src, int sts, cl_mem src2, int s2base, int s2ts, int op, int n) {
    args(k_q80, "miimiiiimm", src, 0, sts, src2, s2base, s2ts, op, n, bAq, bAd); run(k_q80, n / 32, T);
}


// Development: dequantize one row of n values of a Q4_K or Q5_K tensor (ggml's formulas).
static void deq_k(const uint8_t *p, int type, int n, float *y) {
    for (int b = 0; b < n / 256; b++, p += type == Q4_K ? 144 : 176, y += 256) {
        _Float16 hd, hm; memcpy(&hd, p, 2); memcpy(&hm, p + 2, 2); const uint8_t *sc = p + 4, *qh = p + 16, *qs = type == Q4_K ? p + 16 : p + 48;
        for (int j = 0; j < 8; j++) {
            int s_ = j < 4 ? sc[j] & 63 : (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4), m_ = j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            for (int l = 0; l < 32; l++) { int qv = j & 1 ? qs[32 * (j / 2) + l] >> 4 : qs[32 * (j / 2) + l] & 15;
                if (type == Q5_K && (qh[l] >> j & 1)) qv += 16;
                y[32 * j + l] = (float) hd * s_ * qv - (float) hm * m_; }
        }
    }
}
// Development (Q4G_TRUE=1, blocks whose experts are Q4_K / Q4_K / Q5_K): the experts' part of
// token t in float arithmetic, weights dequantized, activations not quantized.
static void moe_true(int il, int t, const float *x, const int32_t *sel, const float *wt, float *mo) {
    tens *g = find("blk.%d.ffn_gate_exps.weight", il), *u = find("blk.%d.ffn_up_exps.weight", il), *d = find("blk.%d.ffn_down_exps.weight", il);
    static float row[2048], hh[512]; memset(mo, 0, 2048 * 4);
    for (int k = 0; k < 8; k++) { int e = sel[t * 8 + k];
        for (int r = 0; r < 512; r++) { double a = 0, b = 0;
            deq_k(g->data + ((size_t) e * 512 + r) * 1152, Q4_K, 2048, row); for (int i = 0; i < 2048; i++) a += row[i] * (double) x[t * 2048 + i];
            deq_k(u->data + ((size_t) e * 512 + r) * 1152, Q4_K, 2048, row); for (int i = 0; i < 2048; i++) b += row[i] * (double) x[t * 2048 + i];
            hh[r] = (float) (a / (1 + exp(-a)) * b); }
        for (int r = 0; r < 2048; r++) { double a = 0; deq_k(d->data + ((size_t) e * 2048 + r) * 352, Q5_K, 512, row);
            for (int i = 0; i < 512; i++) a += row[i] * (double) hh[i];
            mo[r] += wt[t * 8 + k] * (float) a; }
    }
}

// Development check (Q4G_CHECK=1): the gate product of the first group of block il against the
// same sums formed here from the file's bytes, and against the product with the float activation.
static void check_kq(int il) {
    static int8_t aq[TMAX * 2048]; static float ad[TMAX * 8], gt[TMAX * 8 * 512], x[TMAX * 2048]; static int16_t bs[TMAX * 128]; static int32_t grp[(TMAX * 8 + 256) * (GEMAX + 3)];
    clFinish(q);
    clEnqueueReadBuffer(q, bAq2, 1, 0, T * 2048, aq, 0, 0, 0); clEnqueueReadBuffer(q, bAd2, 1, 0, T * 8 * 4, ad, 0, 0, 0);
    clEnqueueReadBuffer(q, bBs2, 1, 0, T * 128 * 2, bs, 0, 0, 0); clEnqueueReadBuffer(q, bGrp, 1, 0, sizeof grp, grp, 0, 0, 0);
    clEnqueueReadBuffer(q, bGt, 1, 0, (size_t) T * 8 * 512 * 4, gt, 0, 0, 0); clEnqueueReadBuffer(q, bX, 1, 0, (size_t) T * 2048 * 4, x, 0, 0, 0);
    tens *g = find("blk.%d.ffn_gate_exps.weight", il);
    double e1 = 0, e2 = 0, nn = 0;
    for (int gi = 0; gi < 3; gi++) { int *gp = grp + gi * (GE + 3), e = gp[0], tk = gp[3], slot = gp[2]; if (!gp[1]) continue;
      for (int r = 0; r < 512; r++) {
        const uint8_t *p = g->data + ((size_t) e * 512 + r) * 1152; float acc = 0, facc = 0;
        for (int b = 0; b < 8; b++, p += 144) {
            _Float16 hd, hm; memcpy(&hd, p, 2); memcpy(&hm, p + 2, 2); const uint8_t *sc = p + 4, *qs = p + 16; int si = 0, sm = 0;
            for (int j = 0; j < 8; j++) {
                int s_ = j < 4 ? sc[j] & 63 : (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4), m_ = j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
                int d32 = 0;
                for (int l = 0; l < 32; l++) { int qv = j & 1 ? qs[32 * (j / 2) + l] >> 4 : qs[32 * (j / 2) + l] & 15;
                    d32 += qv * aq[tk * 2048 + b * 256 + 32 * j + l];
                    facc += ((float) hd * s_ * qv - (float) hm * m_) * x[tk * 2048 + b * 256 + 32 * j + l]; }
                si += s_ * d32; sm += m_ * (bs[tk * 128 + b * 16 + 2 * j] + bs[tk * 128 + b * 16 + 2 * j + 1]);
            }
            acc += ad[tk * 8 + b] * ((float) hd * si - (float) hm * sm);
        }
        float k = gt[(size_t) slot * 512 + r];
        e1 += (k - acc) * (double) (k - acc); e2 += (k - facc) * (double) (k - facc); nn += facc * (double) facc;
      } }
    fprintf(stderr, "check block %d gate: kernel against host integer sums %.2e, against float activations %.2e (relative L2)\n", il, sqrt(e1 / nn), sqrt(e2 / nn));
}

// -a: the argmax of a position, its margin over the second, and -log p of the token that follows.
static void report(int pos, const float *lg, int next) {
    int best = 0; for (int i = 1; i < NVOC; i++) if (lg[i] > lg[best]) best = i;
    float second = -1e30f; double se = 0;
    for (int i = 0; i < NVOC; i++) { if (i != best && lg[i] > second) second = lg[i]; se += exp((double) lg[i] - lg[best]); }
    printf("pos %d: argmax %d margin %.3f", pos, best, lg[best] - second);
    if (next >= 0) printf(" nll %.4f", log(se) - ((double) lg[next] - lg[best]));
    putchar('\n');
}

static void pass(const int32_t *tok, int64_t *prev1, int64_t *prev2, float *logits) {
    static float *emb, *ple;
    if (!emb) { emb = malloc((size_t) TMAX * 8192 * 4); ple = malloc((size_t) TMAX * 2048 * 4); }
    static const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    static const uint64_t pm[3] = { 23703573157769ull, 20109073645365ull, 8052911324071ull };
    static const uint64_t poff[16] = { 0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747 };
    static const uint64_t pvoc[16] = { 10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339 };
    stage("host: embeddings");
    for (int t = 0; t < T; t++) {
        if (tok[t] < 0 || tok[t] >= NVOC) die("token id %d is outside the vocabulary", tok[t]);
        const uint8_t *p = t_embd->data + (size_t) tok[t] * 1152; float *e = emb + (size_t) t * 8192;
        for (int b = 0; b < 64; b++, p += 18) { _Float16 h; memcpy(&h, p, 2); float d = (float) h;
            for (int j = 0; j < 16; j++) { e[32 * b + j] = d * kv[p[2 + j] & 15]; e[32 * b + 16 + j] = d * kv[p[2 + j] >> 4]; } }
        for (int s = 1; s < 4; s++) memcpy(e + 2048 * s, e, 2048 * 4);
        int64_t c[3] = { tok[t], 0, 0 }, pr[3] = { 0, *prev1, *prev2 }; int cut = 0;      // 7.1
        for (int s = 1; s < 3; s++) { int64_t x = cut ? -1 : pr[s]; cut = cut || x < 0 || x == 248044; c[s] = cut ? 248044 : x; }
        uint64_t m2 = (uint64_t) c[0] * pm[0] ^ (uint64_t) c[1] * pm[1], m3 = m2 ^ (uint64_t) c[2] * pm[2];
        for (int g = 0; g < 16; g++) {
            uint64_t row = (g < 8 ? m2 : m3) % pvoc[g] + poff[g]; const uint8_t *z = t_ple->data + row * 72; float *y = ple + (size_t) t * 2048 + 128 * g;
            for (int b = 0; b < 4; b++, z += 18) { _Float16 h; memcpy(&h, z, 2); float d = (float) h;
                for (int j = 0; j < 16; j++) { y[32 * b + j] = d * kv[z[2 + j] & 15]; y[32 * b + 16 + j] = d * kv[z[2 + j] >> 4]; } }
        }
        *prev2 = *prev1; *prev1 = tok[t];
    }
    clEnqueueWriteBuffer(q, bR, 0, 0, (size_t) T * 8192 * 4, emb, 0, 0, 0);
    clEnqueueWriteBuffer(q, bPle, 0, 0, (size_t) T * 2048 * 4, ple, 0, 0, 0);
    dump("ple_embd", 0, 0, bPle, 0, 2048, 2048);

    for (int il = 0; il < NB; il++) {
        blk *b = &B[il];
        if (il == 1) {                                                            // 7.3
            stage("ple");
            if (opt_ple) { cl_kernel k = opt_ple == 2 ? k_f32h : opt_ple == 3 ? k_f32x : k_f32w; int pg = opt_ple == 3 ? 16 : 8; args(k, "mmiimiiiii", opt_ple == 2 ? ple_keyh : ple_key, bPle, 0, 2048, bGate, 0, 8192, 2048, T, 8192); run(k, 8192, (T + pg - 1) / pg);
                args(k, "mmiimiiiii", opt_ple == 2 ? ple_valueh : ple_value, bPle, 0, 2048, bF, 0, 2048, 2048, T, 2048); run(k, 2048, (T + pg - 1) / pg); } else {
            args(k_f32p, "mmiimiiiii", ple_key, bPle, 0, 2048, bGate, 0, 8192, 2048, T, 8192); run(k_f32p, 8192, (T + FG - 1) / FG);
            args(k_f32p, "mmiimiiiii", ple_value, bPle, 0, 2048, bF, 0, 2048, 2048, T, 2048); run(k_f32p, 2048, (T + FG - 1) / FG); }
            args(k_rmsn, "miiimiiimiiiff", bGate, 0, 8192, 2048, bGate, 0, 8192, 2048, ple_nk, 2048, 1, 2048, EPSF, 1.0); run(k_rmsn, 4, T);
            args(k_rmsn, "miiimiiimiiiff", bR, 0, 8192, 2048, bXn, 0, 8192, 2048, ple_nq, 2048, 1, 2048, EPSF, 1.0); run(k_rmsn, 4, T);
            args(k_ple_gate, "mmm", bGate, bXn, bG4); run(k_ple_gate, 4, T);
            args(k_ple_gv, "mmm", bF, bG4, bCv); run(k_ple_gv, 128, T);
            dump("ple_gv", il, 0, bCv, 0, 8192, 8192);
            args(k_rmsn, "miiimiiimiiiff", bCv, 0, 8192, 2048, bXn, 0, 8192, 2048, ple_nc, 2048, 1, 2048, EPSF, 1.0); run(k_rmsn, 4, T);
            args(k_conv4, "miimimmimi", PH, 9, 3, bXn, 8192, ple_conv, bR, 8192, bCv, 1); run(k_conv4, 512, T);
            args(k_win_upd, "mimii", PH, 9, bXn, 8192, T); run(k_win_upd, 512, 0);
        }
        stage("mixer: norm, quantize");
        mix(b->an, b->adi, b->aup, bX, 0);
        dump("hc_norm", il, 0, bXn, 0, 8192, 8192); dump("hc_mixed", il, 0, bX, 0, 2048, 2048);
        if (b->lin) {                                                             // section 5
            stage("linear: products");
            quant(bX, 2048, bX, 0, 0, 0, 2048);
            prod(b->qkvg, bPz, 12288, 2048, 12288); prod(b->ba, bBa, 64, 2048, 64);
            dump("qkvz", il, 0, bPz, 0, 12288, 12288); dump("beta_alpha", il, 0, bBa, 0, 64, 64);
            stage("linear: conv, norm");
            args(k_conv4, "miimimmimi", b->CW, 3, 1, bPz, 12288, b->conv, bCv, 8192, bCv, 0); run(k_conv4, 512, T);
            args(k_win_upd, "mimii", b->CW, 3, bPz, 12288, T); run(k_win_upd, 512, 0);
            args(k_rmsn, "miiimiiimiiiff", bCv, 0, 8192, 128, bQk, 0, 4096, 128, bCv, 0, 0, 128, EPSF / 128, 0.08838834764831845); run(k_rmsn, 32, T);
            dump("conv_silu", il, 0, bCv, 0, 8192, 8192); dump("qk_l2", il, 0, bQk, 0, 4096, 4096);
            stage("linear: delta rule");
            if (opt_d4) { args(k_delta4, "mmmmmmmi", b->S, bBa, b->dtb, b->ssa, bQk, bCv, bDo, T); run(k_delta4, 32, 32); }
            else { args(k_delta, "mmmmmmmi", b->S, bBa, b->dtb, b->ssa, bQk, bCv, bDo, T); run(k_delta, 128, 32); }
            dump("delta_out", il, 0, bDo, 0, 4096, 4096);
            stage("linear: out");
            args(k_rmsn, "miiimiiimiiiff", bDo, 0, 4096, 128, bOn, 0, 4096, 128, b->snorm, 0, 1, 128, EPSF, 1.0); run(k_rmsn, 32, T);
            quant(bOn, 4096, bPz, 8192, 12288, 3, 4096);
            prod(b->sout, bA, 2048, 4096, 2048);
            dump("lin_out", il, 0, bA, 0, 2048, 2048);
        } else {                                                                  // section 4
            stage("attention: products");
            quant(bX, 2048, bX, 0, 0, 0, 2048);
            prod(b->aq, bPz, 8192, 2048, 8192); prod(b->ak, bKf, 512, 2048, 512); prod(b->av, bVf, 512, 2048, 512);
            args(k_f32p, "mmiimiiiii", b->ikp, bX, 0, 2048, b->Kr, pos0 * 128, 128, 2048, T, 128); run(k_f32p, 128, (T + FG - 1) / FG);   // 9.2 step 1
            stage("attention: norm, rope, cache");
            args(k_rmsn, "miiimiiimiiiff", bPz, 0, 8192, 512, bQn, 0, 4096, 256, b->qnorm, 0, 1, 256, EPSF, 1.0); run(k_rmsn, 16, T);
            args(k_rope, "miii", bQn, 4096, 256, pos0); run(k_rope, 16, T);
            args(k_rmsn, "miiimiiimiiiff", bKf, 0, 512, 256, bKn, 0, 512, 256, b->knorm, 0, 1, 256, EPSF, 1.0); run(k_rmsn, 2, T);
            args(k_rope, "miii", bKn, 512, 256, pos0); run(k_rope, 2, T);
            args(k_st16, "mimi", bKn, 512, b->Kc, pos0); run(k_st16, 32, T);
            args(k_st16, "mimi", bVf, 512, b->Vc, pos0); run(k_st16, 32, T);
            dump("attn_k", il, 0, bKn, 0, 512, 512); dump("attn_v", il, 0, bVf, 0, 512, 512);
            stage("attention: scores");
            { int nc = pos0 + T < NCMAX ? (pos0 + T + 15) & ~15 : NCMAX, np = (pos0 + T) / 4, b0 = pos0 / 4; size_t g3[3] = { nc, 4, T };
              if (np > b0) { args(k_ipool, "mmmi", b->Kr, b->ikn, b->Pk, b0); run(k_ipool, np - b0, 0); }            // 9.2 step 2
              if (np > 512) {                                                                                         // steps 3 and 4
                  args(k_f32p, "mmiimiiiii", b->iqp, bX, 0, 2048, bIq, 0, 512, 2048, T, 512); run(k_f32p, 512, (T + FG - 1) / FG);
                  args(k_rmsn, "miiimiiimiiiff", bIq, 0, 512, 128, bIq, 0, 512, 128, b->iqn, 0, 1, 128, EPSF, 1.0); run(k_rmsn, 4, T);
                  args(k_rope, "miii", bIq, 512, 128, pos0); run(k_rope, 4, T);
                  args(k_iscore, "mmmii", bIq, b->Pk, bSc2, CTX / 4, pos0); run(k_iscore, np, T);
              }
              args(k_isel, "mimmii", bSc2, CTX / 4, bIdx, bNsel, nc, pos0); run(k_isel, T, 0);                        // steps 5 and 6
              if (opt_att) { size_t g2[3] = { nc / 4, 8, T }; args(k_att_sc2, "mmmimm", bQn, b->Kc, bSc, nc, bIdx, bNsel);
                  if (clEnqueueNDRangeKernel(q, k_att_sc2, 3, 0, g2, 0, 0, 0, 0)) die("enqueue att_sc2"); }
              else { args(k_att_sc, "mmmimm", bQn, b->Kc, bSc, nc, bIdx, bNsel);
                  if (clEnqueueNDRangeKernel(q, k_att_sc, 3, 0, g3, 0, 0, 0, 0)) die("enqueue att_sc"); }
              args(k_att_sm, "mim", bSc, nc, bNsel); run(k_att_sm, 16, T);
              g3[0] = 16; args(k_att_out, "mimmmmm", bSc, nc, b->Vc, bPz, bOf, bIdx, bNsel);
              if (clEnqueueNDRangeKernel(q, k_att_out, 3, 0, g3, 0, 0, 0, 0)) die("enqueue att_out"); }
            dump("attn_gated", il, 0, bOf, 0, 4096, 4096);
            stage("attention: out");
            quant(bOf, 4096, bOf, 0, 0, 0, 4096);
            prod(b->ao, bA, 2048, 4096, 2048);
            dump("attn_out", il, 0, bA, 0, 2048, 2048);
        }
        stage("combine");
        args(k_hc_comb, "mmm", bR, bA, bLi); run(k_hc_comb, 128, T);
        dump("hc_combine", il, 0, bR, 0, 8192, 8192);
        stage("mixer: norm, quantize");
        mix(b->fn, b->fdi, b->fup, bX, 0);
        dump("hc_norm", il, 1, bXn, 0, 8192, 8192); dump("hc_mixed", il, 1, bX, 0, 2048, 2048);
        stage("ffn: router");                                                     // section 6
        if (opt_rt) { args(k_f32w, "mmiimiiiii", b->router, bX, 0, 2048, bLg, 0, 257, 2048, T, 257); run(k_f32w, 257, (T + 7) / 8); } else { args(k_f32p, "mmiimiiiii", b->router, bX, 0, 2048, bLg, 0, 257, 2048, T, 257); run(k_f32p, 257, (T + FG - 1) / FG); }
        stage("ffn: top-8, grouping");
        args(k_route, "mmm", bLg, bSel, bWt); run(k_route, T, 0);
        args(k_group, "mimim", bSel, T, bGrp, NG, bSlot); run(k_group, 1, 0);
        dump("moe_logits", il, 1, bLg, 0, 257, 256);
        stage("ffn: experts");
        args(k_q8k, "miimiiiimmm", bX, 0, 2048, bX, 0, 0, 0, 2048, bAq2, bAd2, bBs2); run(k_q8k, 8, T);
        if (opt_fuse) { args(b->kg2, "mmmmmmmmii", b->eg, b->eu, bAq2, bAd2, bBs2, bGrp, bGt, bUp, 2048, 512); run(b->kg2, 512, NG); }
        else {
            args(b->kg, "mmmmmmiii", b->eg, bAq2, bAd2, bBs2, bGrp, bGt, 2048, 512, 0); run(b->kg, 512, NG);
            args(b->kg, "mmmmmmiii", b->eu, bAq2, bAd2, bBs2, bGrp, bUp, 2048, 512, 0); run(b->kg, 512, NG);
        }
        stage("ffn: experts down");
        if (getenv("Q4G_CHECK") && il < 2) check_kq(il);
        args(k_q8k, "miimiiiimmm", bGt, 0, 512, bUp, 0, 512, 2, 512, bAq3, bAd3, bBs3); run(k_q8k, 2, T * 8);
        args(b->kd, "mmmmmmiii", b->ed, bAq3, bAd3, bBs3, bGrp, bEx, 512, 2048, 1); run(b->kd, 2048, NG);
        stage("ffn: shared expert");
        quant(bX, 2048, bX, 0, 0, 0, 2048);
        prod(b->sg, bSg, 512, 2048, 512); prod(b->su, bSu, 512, 2048, 512);
        quant(bSg, 512, bSu, 0, 512, 2, 512);
        prod(b->sd, bSh, 2048, 512, 2048);
        args(k_ffn_sum, "mmmmmm", bEx, bSlot, bWt, bSh, bLg, bF); run(k_ffn_sum, 128, T);
        dump("ffn_out", il, 1, bF, 0, 2048, 2048); dump("moe_topk", il, 1, bSel, 0, 8, 8); dump("moe_weights", il, 1, bWt, 0, 8, 8);
        if (dumpf) {                                                          // the experts' part alone, summed here
            static float ex[TMAX * 8 * 2048], wt[TMAX * 8], mo[2048]; static int32_t sl[TMAX * 8];
            clEnqueueReadBuffer(q, bEx, 1, 0, (size_t) T * 8 * 2048 * 4, ex, 0, 0, 0); clEnqueueReadBuffer(q, bWt, 1, 0, T * 8 * 4, wt, 0, 0, 0); clEnqueueReadBuffer(q, bSlot, 1, 0, T * 8 * 4, sl, 0, 0, 0);
            static float xx[TMAX * 2048], tr[2048]; static int32_t se[TMAX * 8]; int tru = getenv("Q4G_TRUE") && il == 0;
            if (tru) { clEnqueueReadBuffer(q, bX, 1, 0, (size_t) T * 2048 * 4, xx, 0, 0, 0); clEnqueueReadBuffer(q, bSel, 1, 0, T * 8 * 4, se, 0, 0, 0); }
            for (int t = 0; t < T; t++) { memset(mo, 0, sizeof mo);
                for (int k = 0; k < 8; k++) for (int d = 0; d < 2048; d++) mo[d] += wt[t * 8 + k] * ex[(size_t) sl[t * 8 + k] * 2048 + d];
                if (tru) { moe_true(il, t, xx, se, wt, tr); double e = 0, n = 0; for (int d = 0; d < 2048; d++) { e += (mo[d] - tr[d]) * (double) (mo[d] - tr[d]); n += tr[d] * (double) tr[d]; }
                    fprintf(stderr, "block %d token %d: the kernels' experts against float arithmetic: %.5f\n", il, t, sqrt(e / n)); memcpy(mo, tr, sizeof mo); }
                char h[40] = {0}; strcpy(h, "moe_out"); int32_t hv[4] = { il, 1, pos0 + t, 2048 }; memcpy(h + 24, hv, 16); fwrite(h, 1, 40, dumpf); fwrite(mo, 4, 2048, dumpf); }
        }
        stage("combine");
        args(k_hc_comb, "mmm", bR, bF, bLi); run(k_hc_comb, 128, T);
        dump("hc_combine", il, 1, bR, 0, 8192, 8192);
        clFlush(q);
    }
    stage("head");                                                                // section 8
    mix(o_norm, o_down, o_up, bX, 1);
    dump("hc_mixed", 40, 0, bX, 0, 2048, 2048);
    args(k_q8k, "miimiiiimmm", bX, 0, 2048, bX, 0, 0, 0, 2048, bAq2, bAd2, bBs2); run(k_q8k, 8, T);
    for (int t = 0; all && t < T - 1; t++) {                                      // -a: every position
        args(k_q6k, "mmmmmii", o_w, bAq2, bAd2, bBs2, bLogits, 2048, t); run(k_q6k, NVOC, 0);
        if (clEnqueueReadBuffer(q, bLogits, 1, 0, (size_t) NVOC * 4, logits, 0, 0, 0)) die("reading the logits");
        report(pos0 + t, logits, tok[t + 1]);
    }
    args(k_q6k, "mmmmmii", o_w, bAq2, bAd2, bBs2, bLogits, 2048, T - 1); run(k_q6k, NVOC, 0);
    if (clEnqueueReadBuffer(q, bLogits, 1, 0, (size_t) NVOC * 4, logits, 0, 0, 0)) die("reading the logits");
    stage("end");
    if (dumpf) { char h[40] = {0}; strcpy(h, "logits"); int32_t v[4] = { 40, 0, pos0 + T - 1, NVOC }; memcpy(h + 24, v, 16); fwrite(h, 1, 40, dumpf); fwrite(logits, 4, NVOC, dumpf); }
}

// ---- hand-over to q4asm: a file of kept conversations (q4asm serve -k), src/gen.s keep_seq ----
// One record: the ids fed and the state after them, no checkpoints.  The draft block's caches
// (block 40) are left zero: they only decide how often drafts are accepted, not the text.
static uint64_t gguf_id; static void gid(const char *path) { struct stat st; if (stat(path, &st)) die("cannot stat %s", path); gguf_id = (gguf_id * 1000003ull + (uint64_t) st.st_size) ^ (uint64_t) st.st_mtime; }
static float f16r(float x) { return (float) (_Float16) x; }
static void rd(cl_mem m, size_t n, void *dst) { if (clEnqueueReadBuffer(q, m, 1, 0, n, dst, 0, 0, 0)) die("reading state back"); }
static void write_keep(const char *path, const int32_t *ids, int n, int64_t prev1, int64_t prev2) {
    enum { MAX_CTX = 98304, N_CK = 8, CW_SIZE = 3 * 8192 * 4, LSTATE = CW_SIZE + 32 * 128 * 128 * 4, O_RING = 30 * LSTATE, SET_SIZE = O_RING + 9 * 8192 * 4 };
    const uint64_t state_size = SET_SIZE + 11 * 32 * 128 * 4 + 8192 * 4 + 16, ctx_size = 11ull * (2ull * MAX_CTX * 1024 + (MAX_CTX / 4) * 512);
    if (NB != 40) die("-k needs all 40 blocks");
    FILE *f = fopen(path, "wb"); if (!f) die("cannot write %s", path);
    uint64_t head[8] = { 0, 1, MAX_CTX, N_CK, state_size, ctx_size, gguf_id, 1 }; memcpy(head, "q4kept01", 8);
    fwrite(head, 8, 8, f);
    uint64_t n64 = n; fwrite(&n64, 8, 1, f);
    uint32_t *pad = calloc(1, ((size_t) 4 * n + 7) & ~(size_t) 7); memcpy(pad, ids, (size_t) 4 * n); fwrite(pad, 1, ((size_t) 4 * n + 7) & ~(size_t) 7, f); free(pad);
    int64_t ck[2 * N_CK]; for (int i = 0; i < N_CK; i++) { ck[i] = -1; ck[N_CK + i] = 0; } fwrite(ck, 8, 2 * N_CK, f);
    uint8_t *st = calloc(1, state_size); float *kr = malloc((size_t) CTX * 128 * 4);
    uint8_t *ctxb = calloc(1, (size_t) 11 * (((size_t) n << 11) + ((((size_t) n + 3) >> 2) << 9))), *cp = ctxb;
    int ab = 0;
    for (int il = 0; il < 40; il++) {
        blk *b = &B[il];
        if (b->lin) { uint8_t *o = st + (size_t) (il - il / 4) * LSTATE; rd(b->CW, CW_SIZE, o); rd(b->S, 32 * 128 * 128 * 4, o + CW_SIZE); continue; }
        rd(b->Kr, (size_t) n * 128 * 4, kr);
        float *ring = (float *) (st + SET_SIZE + (size_t) ab++ * 32 * 128 * 4);
        for (int p = n > 32 ? n - 32 : 0; p < n; p++) for (int c = 0; c < 128; c++) ring[(p & 31) * 128 + c] = f16r(kr[(size_t) p * 128 + c]);
        rd(b->Kc, (size_t) n << 10, cp); cp += (size_t) n << 10; rd(b->Vc, (size_t) n << 10, cp); cp += (size_t) n << 10;
        for (int pool = 0; pool * 4 + 3 < n; pool++) {                            // 9.2 step 2, as qsa_pool
            float pk[128]; double ss = 0; float *o = (float *) cp + (size_t) pool * 128;
            for (int c = 0; c < 128; c++) { const float *s0 = kr + (size_t) pool * 4 * 128 + c;
                pk[c] = (((f16r(s0[0]) + f16r(s0[128])) + f16r(s0[256])) + f16r(s0[384])) * 0.25f; ss += (double) pk[c] * pk[c]; }
            float sc = 1.0f / sqrtf((float) (ss / 128) + 1e-6f), theta = (float) (pool * 4);
            for (int c = 0; c < 128; c++) pk[c] = pk[c] * sc * b->iknorm[c];
            for (int j = 0; j < 32; j++) { float cs = (float) cos((double) theta), sn = (float) sin((double) theta), x0 = pk[j], x1 = pk[j + 32];
                pk[j] = x0 * cs - x1 * sn; pk[j + 32] = x0 * sn + x1 * cs; uint32_t u = 0x3f1ab32b; float th; memcpy(&th, &u, 4); theta *= th; }
            for (int c = 0; c < 128; c++) o[c] = f16r(pk[c]);
        }
        cp += (((size_t) n + 3) >> 2) << 9;
    }
    rd(PH, 9 * 8192 * 4, st + O_RING);
    if (clEnqueueReadBuffer(q, bR, 1, (size_t) (T - 1) * 8192 * 4, 8192 * 4, st + SET_SIZE + 11 * 32 * 128 * 4, 0, 0, 0)) die("reading the hidden state");
    memcpy(st + state_size - 16, &prev1, 8); memcpy(st + state_size - 8, &prev2, 8);
    fwrite(st, 1, state_size, f); fwrite(ctxb, 1, (size_t) 11 * (((size_t) n << 11) + ((((size_t) n + 3) >> 2) << 9)), f);
    if (fclose(f)) die("writing %s", path);
    free(st); free(kr); free(ctxb);
}

static void reset_state(void) {
    void *z = calloc(1, (size_t) CTX * 512 * 2 > 32 * 128 * 128 * 4 ? (size_t) CTX * 512 * 2 : 32 * 128 * 128 * 4);
    for (int il = 0; il < NB; il++) if (B[il].lin) { clEnqueueWriteBuffer(q, B[il].S, 0, 0, 32 * 128 * 128 * 4, z, 0, 0, 0); clEnqueueWriteBuffer(q, B[il].CW, 0, 0, 3 * 8192 * 4, z, 0, 0, 0); }
    if (NB > 1) clEnqueueWriteBuffer(q, PH, 0, 0, 9 * 8192 * 4, z, 0, 0, 0);
    clFinish(q); free(z);
}

int main(int c, char **v) {
    int batch = 128, reps = 1, a = 1; const char *dumpname = 0, *keepname = 0, *mfile = 0;
    for (; a < c && v[a][0] == '-' && v[a][1] && !(v[a][1] >= '0' && v[a][1] <= '9'); a++) {
        if (!strcmp(v[a], "-p")) prof = 1;
        else if (!strcmp(v[a], "-a")) all = 1;
        else if (a + 1 < c && !strcmp(v[a], "-n")) NB = atoi(v[++a]);
        else if (a + 1 < c && !strcmp(v[a], "-b")) batch = atoi(v[++a]);
        else if (a + 1 < c && !strcmp(v[a], "-r")) reps = atoi(v[++a]);
        else if (a + 1 < c && !strcmp(v[a], "-d")) dumpname = v[++a];
        else if (a + 1 < c && !strcmp(v[a], "-k")) keepname = v[++a];
        else if (a + 1 < c && !strcmp(v[a], "-M")) mfile = v[++a];
        else die("unknown option %s", v[a]);
    }
    if (c - a != 3 || batch < 1 || batch > TMAX || NB < 1 || NB > 40) die("usage: q4g [-n blocks] [-b batch] [-d dump] [-p] [-r repeats] <ids> <model part 1> <model part 2>");
    static int32_t ids[CTX]; int nid = 0, batch0 = batch; double absum[2] = {0, 0}; int abn[2] = {0, 0};
    for (char *s = v[a]; *s; ) { if (nid == CTX) die("this program takes up to %d tokens", CTX); ids[nid++] = strtol(s, &s, 10); if (*s == ',') s++; else if (*s) die("the ids are numbers separated by commas"); }
    gguf(v[a + 1]); gguf(v[a + 2]); gid(v[a + 1]); gid(v[a + 2]); if (mfile) gid(mfile);
    t_embd = find("token_embd.weight"); t_ple = find("per_layer_token_embd.weight");
    if (t_embd->type != IQ4_NL || t_ple->type != IQ4_NL) die("the embedding tables are not IQ4_NL");

    cl_platform_id pl; cl_int e;
    if (clGetPlatformIDs(1, &pl, 0) || clGetDeviceIDs(pl, 1 << 2, 1, &dev, 0)) die("no OpenCL GPU");
    ctx = clCreateContext(0, 1, &dev, 0, 0, &e); q = clCreateCommandQueue(ctx, dev, 0, &e);
    char path[4096]; ssize_t pl_ = readlink("/proc/self/exe", path, sizeof path - 32); if (pl_ < 0) die("readlink");
    path[pl_] = 0; strcpy(strrchr(path, '/'), "/../gpu/q4g.cl");
    FILE *f = fopen(path, "rb"); if (!f) die("cannot read %s", path);
    static char src[1 << 17]; src[fread(src, 1, sizeof src - 1, f)] = 0; fclose(f);
    char opt[128]; double t0 = now();
    if (getenv("Q4G_GE")) GE = atoi(getenv("Q4G_GE"));
    if (getenv("Q4G_FUSE")) opt_fuse = atoi(getenv("Q4G_FUSE"));
    if (getenv("Q4G_D4")) opt_d4 = atoi(getenv("Q4G_D4"));
    if (getenv("Q4G_G4")) opt_g4 = atoi(getenv("Q4G_G4"));
    if (getenv("Q4G_FG")) FG = atoi(getenv("Q4G_FG"));
    if (getenv("Q4G_PLE")) opt_ple = atoi(getenv("Q4G_PLE"));
    if (GE < 1 || GE > GEMAX || FG < 1 || FG > 8) die("Q4G_GE is 1 to 16, Q4G_FG 1 to 8");
    sprintf(opt, "-cl-std=CL3.0 -DG=%d -DGE=%d -DFG=%d", G, GE, FG); cl_program p = build(src, opt);
    strcat(opt, " -DFIVE"); cl_program p5 = build(src, opt);
#define K(n) k_##n = kern(p, #n)
    K(q80); K(q8k); K(q8p); K(f32p); K(q6k); K(rmsn); K(hc_mix); K(hc_comb); K(conv4); K(win_upd); K(delta); K(rope); K(st16); K(att_sc); K(att_sm); K(att_out); K(ipool); K(iscore); K(isel);
    K(route); K(group); K(ffn_sum); K(ple_gate); K(ple_gv); K(f32w); K(f32h); K(f32x);
    k_kq4 = kern(p, "kq"); k_kq5 = kern(p5, "kq"); k_kq6 = kern(p, "kq6"); k_kq24 = kern(p, "kq2"); k_kq25 = kern(p5, "kq2"); k_delta4 = kern(p, "delta4"); k_att_sc2 = kern(p, "att_sc2"); k_rss = kern(p, "rss"); k_q80n = kern(p, "q80n"); k_hc_mix2 = kern(p, "hc_mix2");
    sprintf(opt, "-cl-std=CL3.0 -DG=4 -DGE=%d -DFG=%d", GE, FG); k_q8p4 = kern(build(src, opt), "q8p");     // few rows: smaller groups, more work items
    fprintf(stderr, "q4g: kernels built in %.1f s\n", now() - t0); t0 = now();
    for (int il = 0; il < NB; il++) load_block(il);
    o_norm = w_f32(find("output_hc_norm.weight")); o_down = w_q8(find("output_hc_down.weight")); o_up = w_q8(find("output_hc_up.weight"));
    tens *ow = find("output.weight"); if (ow->type != Q6_K) die("the output layer is not Q6_K"); o_w = w_raw(ow);
    fprintf(stderr, "q4g: %d blocks, %.2f GiB of weights in %.1f s\n", NB, host_bytes / 1073741824.0, now() - t0);

    size_t P = (size_t) TMAX * 8; NG = 0;
    bR = rwbuf(TMAX * 8192 * 4); bXn = rwbuf(TMAX * 8192 * 4); bLi = rwbuf(TMAX * 260 * 4); bAq = rwbuf(TMAX * 8192); bAd = rwbuf(TMAX * 256 * 4);
    bGate = rwbuf(TMAX * 8192 * 4); bX = rwbuf(TMAX * 2048 * 4); bPz = rwbuf(TMAX * 12288 * 4); bCv = rwbuf(TMAX * 8192 * 4); bQk = rwbuf(TMAX * 4096 * 4);
    bBa = rwbuf(TMAX * 64 * 4); bDo = rwbuf(TMAX * 4096 * 4); bOn = rwbuf(TMAX * 4096 * 4); bA = rwbuf(TMAX * 2048 * 4); bKf = rwbuf(TMAX * 512 * 4);
    bVf = rwbuf(TMAX * 512 * 4); bQn = rwbuf(TMAX * 4096 * 4); bKn = rwbuf(TMAX * 512 * 4); bOf = rwbuf(TMAX * 4096 * 4); bLg = rwbuf(TMAX * 257 * 4); bSc = rwbuf((size_t) TMAX * 16 * NCMAX * 4); bSc2 = rwbuf((size_t) TMAX * (CTX / 4) * 4); bIdx = rwbuf((size_t) TMAX * NCMAX * 4); bNsel = rwbuf(TMAX * 4); bIq = rwbuf(TMAX * 512 * 4);
    bSel = rwbuf(P * 4); bWt = rwbuf(P * 4); bSlot = rwbuf(P * 4); bGrp = rwbuf((P + 256) * (GEMAX + 3) * 4);
    bAq2 = rwbuf(TMAX * 2048); bAd2 = rwbuf(TMAX * 8 * 4); bBs2 = rwbuf(TMAX * 128 * 2); bGt = rwbuf(P * 512 * 4); bUp = rwbuf(P * 512 * 4);
    bAq3 = rwbuf(P * 512); bAd3 = rwbuf(P * 2 * 4); bBs3 = rwbuf(P * 32 * 2); bEx = rwbuf(P * 2048 * 4); bSg = rwbuf(TMAX * 512 * 4); bSu = rwbuf(TMAX * 512 * 4);
    bSh = rwbuf(TMAX * 2048 * 4); bF = rwbuf(TMAX * 2048 * 4); bPle = rwbuf(TMAX * 2048 * 4); bG4 = rwbuf(TMAX * 4 * 4); bG4x = rwbuf(TMAX * 4 * 4); bLogits = rwbuf((size_t) NVOC * 4);
    dtmp = malloc((size_t) TMAX * 12288 * 4); float *logits = malloc((size_t) NVOC * 4);
    if (dumpname && !(dumpf = fopen(dumpname, "wb"))) die("cannot write %s", dumpname);
    clFinish(q);

    for (int rep = 0; rep < reps; rep++) {
        if (rep) reset_state();
        const char *ab = getenv("Q4G_AB");                          // development: one switch on in even runs, off in odd runs
        if (ab) { int on = !(rep & 1);
            if (!strcmp(ab, "fuse")) opt_fuse = on; else if (!strcmp(ab, "d4")) opt_d4 = on; else if (!strcmp(ab, "g4")) opt_g4 = on; else if (!strcmp(ab, "att")) opt_att = on; else if (!strcmp(ab, "mx")) opt_mx = on; else if (!strcmp(ab, "rt")) opt_rt = on; else if (!strcmp(ab, "ple1")) opt_ple = on; else if (!strcmp(ab, "ple2")) opt_ple = on * 2;
            else if (!strcmp(ab, "b2")) batch = on ? batch0 * 2 : batch0; else die("Q4G_AB is fuse, d4, g4 or b2"); }
        if (prof) { for (int i = 0; i < nst; i++) st[i].s = 0; cur = -1; }    // the profile shows the last run
        int64_t prev1 = -1, prev2 = -1; double tr = now(), tfirst = 0;
        for (pos0 = 0; pos0 < nid; pos0 += T) {
            T = nid - pos0 < batch ? nid - pos0 : batch; TG = (T + G - 1) / G; NG = T * 8 / GE + (T * 8 < 256 ? T * 8 : 256);   // groups: at most one partly filled per expert in use
            double tb = now();
            pass(ids + pos0, &prev1, &prev2, logits); clFinish(q);
            int best = 0; for (int i = 1; i < NVOC; i++) if (logits[i] > logits[best]) best = i;
            double dt = now() - tb; if (pos0 == 0) tfirst = dt;
            int mhz = 0; { FILE *g = fopen("/sys/class/drm/card1/gt_act_freq_mhz", "r"); if (g) { if (fscanf(g, "%d", &mhz) != 1) mhz = 0; fclose(g); } }
            if (all) report(pos0 + T - 1, logits, pos0 + T < nid ? ids[pos0 + T] : -1);
            printf("run %d: tokens %d..%d: %.1f ms, %.1f tokens/s, argmax after the last %d (%.3f), GPU at %d MHz\n", rep, pos0, pos0 + T - 1, dt * 1e3, T / dt, best, logits[best], mhz);
        }
        double dt = now() - tr;
        if (rep >= 2) { absum[rep & 1] += dt; abn[rep & 1]++; }
        printf("run %d: %d tokens in %.3f s = %.1f tokens/s", rep, nid, dt, nid / dt);
        if (nid > batch) printf(" (%.1f without the first batch)", (nid - batch) / (dt - tfirst));
        putchar('\n');
        if (dumpf) { fclose(dumpf); dumpf = 0; }
        if (keepname && rep == reps - 1) { double tk = now(); write_keep(keepname, ids, nid, prev1, prev2); fprintf(stderr, "q4g: state of %d tokens written to %s in %.2f s\n", nid, keepname, now() - tk); }
    }
    if (getenv("Q4G_AB") && abn[0] && abn[1])
        printf("A/B %s: on %.3f s (%d runs), off %.3f s (%d runs), on is %.1f%% %s\n", getenv("Q4G_AB"), absum[0] / abn[0], abn[0], absum[1] / abn[1], abn[1],
               100 * fabs(1 - (absum[0] / abn[0]) / (absum[1] / abn[1])), absum[0] / abn[0] < absum[1] / abn[1] ? "faster" : "slower");
    if (prof) { stage("end"); double sum = 0; for (int i = 0; i < nst; i++) sum += st[i].s;
        for (int i = 0; i < nst; i++) if (st[i].s > 0) printf("%-32s %8.1f ms %5.1f%%\n", st[i].name, st[i].s * 1e3, 100 * st[i].s / sum); }
    return 0;
}
