# Project workflow guide

Scope: this directory (`asm-engine`), the q4asm program. It sits inside the git-ignored
`output/` directory of a llama.cpp fork; that repository's own instructions govern the fork,
not this program, except where this guide names them.
Purpose: find the current project authorities. This map grants no execution permissions.

## What q4asm is

An inference engine for one model, Qwen4-35B-A3B (GGUF, architecture `qwen4exp`), written
from scratch in x86-64 assembly: GNU as, Intel syntax, Linux, static, no libc. It is a
standalone command-line program. It does not replace the llama.cpp server that serves the
model in production, and nothing here may stop, restart or reconfigure that server.

Goal, in order (owner's decision, 2026-12-07): first produce the same tokens as llama.cpp;
after that, reach the speed of llama.cpp on the same model and machine.

Status and next steps: [plan.md](plan.md).

## Sources

| Concern | Read when / scope | Authoritative source |
|---|---|---|
| Instructions | Every task | [CLAUDE.md](../CLAUDE.md) |
| Model mathematics (requirements for the forward pass) | Any work on layers, state, sampling | [SPEC.md](../SPEC.md); its section 14 lists what is uncertain |
| Milestones and open items | Planning; choosing the next task | [plan.md](plan.md) |
| Engineering rules R1-R6 | Any change under `src/` | [standards.md](standards.md) |
| Decisions | Before changing toolchain, kernel design, goals, version control | [decisions.md](decisions.md) |
| Code map | Finding a routine | [Code map](#code-map) below |
| Build | Building; cwd: the directory that holds the Makefile | [Makefile](../Makefile) |
| Commands, options, server routes | Running the program | [usage.md](usage.md) |
| Checks and test identities | Verifying a change | [Verification](#verification) below |
| Environment | Running anything | [Environment](#environment) below |
| Performance findings | Speed work (milestone M7) | [perf-review-2026-12-07.md](../perf-review-2026-12-07.md) |
| Fork instructions | Only if code is moved into the fork repository | `CLAUDE.md` and `AGENTS.md` at the fork's root |

## Code map

| File | Owns |
|---|---|
| `src/defs.inc` | Syntax mode, system call numbers, table layouts (`T_*`, `K_*`), ggml type ids (`GT_*`), limits (`MAX_CTX`), the section timer macros, the kernel view (`SEG_*`) |
| `src/main.s` | `_start`, options (`-t` threads, `-b` batch), command dispatch, the single-tensor benchmark `bench-mv` |
| `src/gguf.s` | Maps a GGUF file; fills the tensor table and the metadata table |
| `src/dequant.s` | Dequantization to f32 for F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL |
| `src/thread.s` | Worker threads (raw `clone`, pinned), `pool_run` (every thread once), `pool_rows` (row jobs per NUMA node with stealing), what an idle thread prefetches ([D22](decisions.md#d22)) |
| `src/blas.s` | Products: `mv_begin` / `mv_act` / `mv_seg` / `mv_pair` / `mv_run`, `linear`, `dot_f32`, per-type timing |
| `src/qdot.s` | Activation quantization, the row job `mv_rows`, integer kernels (Q8_0 rearranged, Q4_K, Q5_K, Q6_K) and the f32 fallback kernel |
| `src/math.s`, `src/math2.s` | `expf`, `vexp8`, `sigmoidf`, `siluf`, `softplusf`, `sincos` |
| `src/vec.s` | RMS norm, element-wise silu / sigmoid / scale / swiglu, whole-tensor dequantization, half-precision rounding |
| `src/model.s` | Tensor lookup per block, weight placement (`model_localize`), workspaces and state sets, the batched forward pass (`fwd_batch`, `fwd_commit`), the indexer and sparse attention, dump records, the forced-expert test hook |
| `src/tok.s`, `src/unitab.inc` | Tokenizer: tables from the model file, pre-tokenizer, BPE; Unicode classes (generated data) |
| `src/gen.s` | Committed token sequence, `gen_feed`, the sampler |
| `src/json.s` | JSON reading and writing |
| `src/chat.s` | Chat template, request parameters, prefix reuse, generation loop, tool calls, streaming |
| `src/http.s` | Socket, request reading, routes |
| `src/util.s`, `src/io.s` | Strings, numbers, lookup, memory, file mapping; buffered output, `die`, `exit_ok` |
| `tests/` | Reference scripts (gguf-py), the llama.cpp reference tool `ref.cpp`, checkers `fwd_check.py`, `fwd_route.py`, `tok_check.py` |

Data flow: `gguf_load` -> `tok_init`, `model_init`, `model_localize` -> (`serve`: request ->
`chat_complete` -> prompt tokens -> `gen_feed` -> `fwd_batch` per batch -> `sample` -> text
to the client).

## Verification

Rule: [R5](standards.md#r5). Expected values come from an independent oracle, never from
q4asm itself.

| Test ID | Checks | Oracle | State |
|---|---|---|---|
| T-LIST | `q4asm list` over both split files | gguf-py tensor table (`tests/list_ref.py`) | Passed by hand; no saved command |
| T-DEQUANT | One tensor per quantization type, bit for bit | gguf-py `dequantize` (`tests/dequant_check.py`) | Passed by hand |
| T-LINEAR | `q4asm test-linear` on selected tensors | NumPy product on gguf-py weights | Passed once; checker not saved |
| T-EXP | `q4asm test-exp` | NumPy `exp` | Passed once inside +-80; checker not saved |
| T-FWD1 | One token: intermediate vectors of all 40 blocks and the logits | llama.cpp node dumps (`build/ref1`) | `make check-fwd` |
| T-FWD5 | Five tokens with the experts forced to llama.cpp's choice: the mapped vectors, state, logits | llama.cpp node dumps (`build/ref5`) | `make check-fwd` |
| T-FWD5F | Five tokens, free expert choice: argmax of the logits | llama.cpp logits (`build/ref5`) | `make check-fwd` |
| T-FWD5B | As T-FWD5, the five tokens in one batch | llama.cpp node dumps (`build/ref5`) | `make check-fwd` |
| T-TOK | Tokenizer on 28 texts (Turkish, code, white space, numbers, CJK, emoji, long pieces without a break) | llama.cpp tokenizer (`build/ref ... tokens`) | `make check-tok` |
| T-CHAT | `q4asm render`: the prompt of 13 requests, some in three JSON spellings; `q4asm toolcall`: which of 60 parameter values become JSON | The chat template of the model file rendered by jinja2; hand-written expectations from llama.cpp's rule ([D11](decisions.md#d11)) | `make check-chat` |
| T-SPEC | Greedy generation with 1, 2 and 3 drafts per round against none, five prompts, one beyond 2051 tokens: tokens, logits of a later position, pooled keys | q4asm without drafts (which T-FWD* tie to llama.cpp) | `make check-spec` |
| T-BATCH | The logits of 48 tokens run one at a time, 5 at a time and 16 at a time are the same bit for bit (kernels for several activations, state sets) | q4asm one token at a time (which T-FWD* tie to llama.cpp) | `make check-batch` |
| T-PPL | Perplexity of a 2600-token text and agreement on the most likely token | llama.cpp with batches of 8 and of 256 (`build/ref ... argmax`) | By hand: `tests/nll_check.py`, result in [plan.md](plan.md); not in `make check` (it writes a 2.6 GB dump) |
| T-SRV | The server over HTTP: routes, stream against non-stream, limits, seeds, UTF-8, tool calls, cache and checkpoints, and about 45 malformed or hostile requests after which the server must still answer | The protocol and the answers expected from the model | `make check-srv` |

Test IDs are stable: keep an ID when a test moves or is renamed, retire it explicitly, never
reuse it. They are separate from rule IDs (R*) and milestone IDs (M*).

`make check` runs T-TOK, T-CHAT, T-FWD*, T-BATCH, T-SPEC and T-SRV and fails on any mismatch (about
25 minutes; T-SRV starts a server of its own on port 8197, `PORT=` changes it). T-LIST,
T-DEQUANT, T-LINEAR and T-EXP are not in it; see [plan.md](plan.md).

Reference data: `tests/ref.cpp` built against the fork's llama.cpp libraries (`make
build/ref`) produces token ids, logits and every named intermediate tensor for a token list;
`make refs` writes `build/ref1` and `build/ref5` (it loads the model in llama.cpp, about
two minutes). `make check-fwd` runs T-FWD1, T-FWD5 and T-FWD5F against them. The other
reference tests hard-code the location of gguf-py.

Limit stated by the specification: bit-exact logits against llama.cpp are not reachable from
the mathematics alone (SPEC.md section 14, point 1). The acceptance criterion for the
forward pass is in [plan.md](plan.md).

## Environment

- Toolchain: GNU binutils (`as`, `ld`) on Linux x86-64. Processor level: AVX and F16C only
  ([R2](standards.md#r2)).
- The model is two GGUF split files outside this directory; their location is passed on the
  command line and is not recorded here.
- The machine is shared with a production inference server that maps the same model file.
  Runs here compete with it for processors and memory bandwidth. Do not drop the page cache.
- `build/` holds objects, the reference tool and reference dumps; it is generated and can be
  rebuilt, but the dumps take a model load each.

## Work and collaboration

- Requirements owner: SPEC.md for mathematics, plan.md for milestones. No hosted tracker.
- Version control: this directory gets its own local git repository, `build/` excluded
  ([D4](decisions.md#d4)), branch `main`. Commit every step that passes `make check` (owner's decision, 2026-12-08);
  no remote, no push, no pull requests.
- Before an edit made by a script, run `tools/snap.sh <label>`: it packs the sources into
  `snapshots/`, so that work since the last commit survives a script that goes wrong.

## Workflow routing

Default for matching development tasks (owner's choice, 2026-12-07):

| Requested outcome | Skill |
|---|---|
| Project setup or refresh | `agent-engineering:setup-project` |
| Plan only | `agent-engineering:plan-change` |
| Full implementation workflow | `agent-engineering:deliver-change` |
| Implement an accepted slice only | `agent-engineering:implement-change` |
| Verify only | `agent-engineering:verify-change` |
| Analyze a change | `agent-engineering:review-change` |
| Correct review findings | `agent-engineering:remediate-findings` |
| Authorized commit | `agent-engineering:publish-change` (commit only; push and pull requests are out of scope here) |

Skill selection authorizes nothing by itself: no commit, no test run during review, no
production change.

## Adoption record

Approach: Adopt our recommended baseline (selected by the owner, 2026-12-07).
Workflow selection: Default for matching tasks (selected by the owner, 2026-12-07).

| Practice | Disposition | Source or decision | Scope and rationale |
|---|---|---|---|
| Engineering rules R1-R6 | Accepted | [standards.md](standards.md) | All of `src/`; owner accepted all six |
| Independent-oracle verification | Established | Shared workflow contract; [R5](standards.md#r5) | Every kernel and layer |
| Stable test IDs (T-*) | Accepted | This guide, Verification | All checks; owner accepted with `make check` |
| `make check` as the single check command | Accepted | This guide, Verification | Requirement accepted; the target is not written |
| Requirements owners (SPEC.md, plan.md) | Accepted | Owner's answer | Mathematics and milestones |
| Decision record | Accepted | [decisions.md](decisions.md) | Significant trade-offs only |
| Own local git repository | Accepted | [D4](decisions.md#d4) | Created 2026-12-07; no remote |
| Goal order: correctness, then llama.cpp speed | Accepted | [D3](decisions.md#d3) | Whole program |
| Default workflow routing | Accepted | This guide, Workflow routing | Development tasks in this directory |
| In-program timer and benchmark command | Proposed | perf-review PERF-004 | Speed work only; blocks nothing now |

Documentation coverage: every baseline topic has a source above. Gaps: no glossary (terms
are defined in SPEC.md where used); no saved build line for the reference tool; no check
catalog until `make check` exists.
