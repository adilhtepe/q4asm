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
| Checks and test identities | Verifying a change | [Verification](#verification) below |
| Environment | Running anything | [Environment](#environment) below |
| Performance findings | Speed work (milestone M7) | [perf-review-2026-12-07.md](../perf-review-2026-12-07.md) |
| Fork instructions | Only if code is moved into the fork repository | `CLAUDE.md` and `AGENTS.md` at the fork's root |

## Code map

| File | Owns |
|---|---|
| `src/defs.inc` | Syntax mode, system call numbers, table layouts (`T_*`, `K_*`), ggml type ids (`GT_*`) |
| `src/main.s` | `_start`, command dispatch |
| `src/gguf.s` | Maps a GGUF file; fills the tensor table and the metadata table |
| `src/dequant.s` | Dequantization to f32 for F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL |
| `src/blas.s` | `dot_f32`, `linear`, `linear_at` (matrix-vector product on quantized tensors) |
| `src/math.s` | `expf` |
| `src/util.s` | Strings, numbers, tensor lookup, memory, raw output |
| `src/io.s` | Buffered output, `die`, `exit_ok` |
| `tests/` | Reference scripts (gguf-py) and the llama.cpp reference tool `ref.cpp` |

Data flow today: `gguf_load` -> tensor table -> `dequant` / `linear_at`. There is no
forward pass, tokenizer, sampler or generation loop yet.

## Verification

Rule: [R5](standards.md#r5). Expected values come from an independent oracle, never from
q4asm itself.

| Test ID | Checks | Oracle | State |
|---|---|---|---|
| T-LIST | `q4asm list` over both split files | gguf-py tensor table (`tests/list_ref.py`) | Passed by hand; no saved command |
| T-DEQUANT | One tensor per quantization type, bit for bit | gguf-py `dequantize` (`tests/dequant_check.py`) | Passed by hand |
| T-LINEAR | `q4asm test-linear` on selected tensors | NumPy product on gguf-py weights | Passed once; checker not saved |
| T-EXP | `q4asm test-exp` | NumPy `exp` | Passed once inside +-80; checker not saved |

Test IDs are stable: keep an ID when a test moves or is renamed, retire it explicitly, never
reuse it. They are separate from rule IDs (R*) and milestone IDs (M*).

Accepted requirement: one command, `make check`, runs every test above and fails on any
mismatch. It does not exist yet; see [plan.md](plan.md). Until then there is no check
catalog, and a passing state is only what the last manual run showed.

Reference data: `tests/ref.cpp` built against the fork's llama.cpp libraries produces token
ids, logits and every named intermediate tensor for a token list. Its build line is not
recorded anywhere yet. The reference tests hard-code the location of gguf-py.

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
  ([D4](decisions.md#d4)), branch `main`. Commit only when the owner asks;
  no remote, no push, no pull requests.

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
