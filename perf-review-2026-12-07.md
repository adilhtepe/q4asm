# Performance Review: q4asm (assembly inference engine for Qwen4-35B-A3B)

**Date:** 2026-12-07
**Mode:** Full review
**Reviewed by:** Automated performance review, `backend-performance-review` v2.0.0

---

## 1. Decision summary

### Overall assessment

q4asm is at the correctness stage: it reads the model file, dequantizes all eight tensor
formats and computes a matrix-vector product, but it has no forward pass and no token loop
yet. The one compute routine that will sit on the token path (`linear_at`) is built for
checking, not for speed, and nothing in the program measures time. No finding here is a
defect in what exists today; all four describe what will bound speed once generation runs.
Review confidence is Medium: the code is small and was read in full, but there is no runtime
measurement of q4asm at all.

### Top three actions

| Order | Finding | Action | Why now |
|:--|:--|:--|:--|
| 1 | **PERF-004 (P2)** | Add a timing command that reports seconds and bytes of weights read for one matrix-vector product | Sequenced first although P2: without it, PERF-001 and PERF-002 cannot be validated |
| 2 | **PERF-001 (P1)** | Keep `linear_at` as the reference path; add dot kernels that read the quantized row directly | It is the routine every layer will call per token |
| 3 | **PERF-002 (P1)** | Decide the threading design before the forward pass fixes buffer ownership | A single shared `rowbuf` already blocks parallel rows |

### Key unknowns

| Unknown | Decision it changes | How to resolve it |
|:--|:--|:--|
| Whether q4asm has a speed target, or is a correctness demonstration only | Severity of PERF-001/002/003; with no target they drop to Low | Owner's answer |
| Actual time per token of q4asm | Confidence of every finding (none can be `Confirmed`) | The timing command of PERF-004, once a token loop exists |
| Whether q4asm will run next to the production server | PERF-003: page placement and page-cache sharing | Owner's answer |

### Validation commands

No repository-local command can time q4asm today: there is no timing in the program and no
benchmark target in the Makefile (see PERF-004). The one measurement that needs no code change:

| Finding / unknown | Safety | Command or procedure | Decision it unlocks |
|:--|:--|:--|:--|
| PERF-001 | `safe-on-production` (reads the model file; competes for CPU and memory bandwidth with the production server on the same box while it runs) | `perf stat -e task-clock,page-faults ./q4asm test-linear blk.0.ssm_out.weight <split 1> <split 2> > /dev/null` | Baseline time of one 2048-row Q8_0 product through the dequantize-then-dot path |

---

## 2. Scope and method

**Reviewed:** every file under `src/` (`blas.s`, `dequant.s`, `gguf.s`, `io.s`, `main.s`,
`math.s`, `util.s`, `defs.inc`), `Makefile`, `tests/`.
**Not reviewed:** `SPEC.md` (model mathematics, no code); `build/` (generated output and
reference dumps); the llama.cpp fork that the tests use as an oracle.

**Evidence available:** Uninstrumented. There is no timer, counter, benchmark, profile or
load test for q4asm. The tests check values only.

**Ranking method:** Structural signals only. The ranking is inference from the code.

**Reference depth:** the skill has no reference for assembly programs or inference engines;
the stack detector matched nothing. Analysis uses the general principles (repeated work,
serialized work, resources) only.

### Review completeness

| | |
|:--|:--|
| **Repository coverage** | All 8 source files, the Makefile and the 3 test files, read in full |
| **Critical paths** | 1 analyzed / 1 identified (the matrix-vector product; the token loop does not exist yet) |
| **Shared resources** | 2 analyzed / 2 identified (`rowbuf`, the mapped model file) |
| **Technology support** | x86-64 assembly: generic |
| **Runtime evidence** | None for q4asm. Measurements of llama.cpp on the same model and machine exist (see §4) |
| **Overall review confidence** | **Medium** |

### What this review could not determine

| Unknown | Why | What would resolve it |
|:--|:--|:--|
| Time per token, time per matrix-vector product | No evidence exists | Timing command (PERF-004) |
| Share of time in dequantization versus the dot product | No evidence exists | `perf record` on `test-linear` |
| Cost of the layers not yet written (attention, state-space scan, MoE routing, softmax over 248320 logits) | No evidence exists: no code | Review again when the forward pass exists |
| Micro-architectural quality of the kernels (port use, store forwarding) | Technology unsupported | A hand review with `perf` counters or llvm-mca |

---

## 3. Architecture overview

| Component | Technology | Version | Support tier | Role |
|:--|:--|:--|:--|:--|
| q4asm | x86-64 assembly, GNU as, static, no libc | binutils 2.46 | generic | Command-line program: `list`, `dequant`, `test-linear`, `test-exp` |
| Model file | GGUF v3, two split files, mapped read-only | — | generic | Weights; the only data source |
| Reference tool | C++ on the fork's llama.cpp libraries | — | not reviewed | Oracle for the tests |

**Shared resources:** `rowbuf` (one static 64 KiB buffer, `src/blas.s:6`); the mapped model
file (page cache shared with every other process that maps it).

---

## 4. Workload model

**Known**

- The machine has AVX and F16C but no AVX2 or FMA — source: a note of the owner about the server.
- q4asm is single-process, single-threaded, one command per run — source: `src/main.s:23-48`.
- The model has 41 blocks and 912 tensors; the dense per-layer tensors are Q8_0 — source: `q4asm list` output checked against gguf-py.

**Assumed**

- `linear_at` becomes the matrix-vector routine of the token loop — affects: PERF-001, PERF-002.
- Generation speed matters for this program — affects: PERF-001, PERF-002, PERF-003.

**Unknown**

- Speed target; whether it runs beside the production server; context lengths to support.

**Derived**

- None. No time or throughput figure for q4asm is derived in this report.

**Measured** (llama.cpp on the same model and machine, not q4asm)

- 46 % of generation time in the Q8_0 dot kernel; flat from 16 threads; about 3.0–3.3 GB of weights read per token; interpretation: bound by memory bandwidth — source: `input/ideas/qwen4-lossless-speed-design.md:31-35` of the parent repository.

### Questions that would change the ranking

| # | Value | Question | Decision dimensions | What it would change |
|:--|:--|:--|:--|:--|
| 1 | highest | Is there a speed target for q4asm (for example, the speed of llama.cpp on this model)? | severity, recommendation | Without one, PERF-001/002/003 become Low and only PERF-004 remains |
| 2 | medium | Will q4asm run while the production server is serving? | severity | PERF-003 only |

---

## 5. Critical path analysis

| # | Path | Blocking | Datastore ops | Bounded | Instrumented | Notes |
|:--|:--|:--|:--|:--|:--|:--|
| 1 | `linear_at` → `dequant` → `dot_f32`, once per output row | yes | reads one weight row from the mapped file | by tensor size | no | Only compute path that exists; today reached only from `test-linear` |

**Amplification points:** one `dequant` call and one `dot_f32` call per output row; inside
`dq_q4_k` and `dq_q5_k`, one `call k4_scale_min` per 32 elements.

**Paths deliberately not analyzed in depth, and why:** `list` and `dequant` commands and the
GGUF parser — run once per process, off the token path.

---

## 6. Layer analysis

### 6.1 Application

- Every row of every product is first expanded to f32 in `rowbuf`, then multiplied
  (`src/blas.s:93-101`). The dequantizers work four elements at a time in 128-bit registers
  (`src/dequant.s:81`, `:147`). → PERF-001.
- There is no thread creation anywhere in `src/` (no `clone`, no `futex`). `rowbuf` is a
  single static buffer. → PERF-002.
- The model is mapped with `PROT_READ`, `MAP_PRIVATE` and no further advice or placement
  (`src/gguf.s:48-54`). → PERF-003.

### 6.7 Observability

- No clock or counter is read anywhere in `src/` (no `clock_gettime`, no `rdtsc`). The
  Makefile has no benchmark target. The tests compare values only. → PERF-004.

---

## 7. Findings

### PERF-001 — Each weight row is dequantized to f32 before the dot product

| | |
|:--|:--|
| **Root cause** | `ROOT-001` |
| **Severity** | High |
| **Confidence** | Medium |
| **Priority** | P1 |
| **Category** | serialization |
| **Location** | `src/blas.s:73` (`linear_at`) |
| **Tags** | needs-measurement |

**Problem**
`linear_at` decodes a full weight row into a temporary f32 buffer and then runs a separate
f32 dot product over it, for every output row of every product.

**Performance principle**
Do not materialize an intermediate representation that the consumer reads once and discards;
work on the stored form.

**Evidence**
`src/blas.s:93-101`: `call dequant` into `rowbuf`, then `call dot_f32` on `rowbuf`.
`src/dequant.s:73-92` (Q8_0) and `:120-161` (Q4_K): four elements per step, integer to float
conversion per element, and `call k4_scale_min` per sub-block (`:131`, `:179`). No runtime
evidence exists for q4asm.

**Impact**
Position: critical path (the only matrix-vector routine). Frequency: per output row, per
token. Growth: O(n) in weight elements touched per token. Blast radius: the whole program.

**Conditions**
Matters when `linear_at` is the product used during generation and generation speed is a
goal. Both are assumptions (§4). While the program only checks values, this costs nothing
that anyone waits for.

**Counter-evidence**
Looked for extra memory traffic from the temporary: the largest row in the model is 8192
elements (32 KiB of f32), which is the size of an L1 data cache on this processor family, so
the buffer does not add main-memory traffic. The cost is processor work, not bandwidth.
Looked for a second, direct kernel: none exists.

**Why this might not matter**
llama.cpp on this model is bound by memory bandwidth from 16 threads up (§4, measured). If
q4asm reaches that bound, per-element processor work stops being the limit. Below that
bound — single-threaded, as now — it is the limit.

**Recommendation**
Keep `linear_at` as the reference path that the direct kernels are tested against. Add
kernels that multiply the stored integers by the activation vector and apply the block scale
once per block, as the Q8_0 and K-quant formats allow. This removes the per-element
conversion and the temporary, which is the cause, rather than speeding up the conversion.

**Alternatives**

| Option | | Why |
|:--|:--|:--|
| A — direct quantized dot kernels | **preferred** | Removes the work; same approach as ggml, so results can be compared kernel by kernel |
| B — widen the dequantizers to 8 floats per step | | Halves loop count but keeps the conversion and the temporary |
| C — dequantize the whole model to f32 once at load | | About 4× the memory of the file's quantized tensors and 4× the bytes read per token on a bandwidth-bound machine |

**Trade-offs**
ggml's direct kernels quantize the activation vector first, so results differ in the last
bits from the dequantize-then-dot path; the reference path must stay for comparison. Without
AVX2 the integer multiply-add has to be done in 128-bit halves, which is more code per format.

**Validation**
Baseline: the `perf stat` command in §1 on the current path. After the change: the same
command on the same tensor through the new kernel. Expectation: lower task-clock; no figure
is claimed. Falsifier: task-clock unchanged. Guard: value comparison of the new kernel
against `linear_at` within a stated tolerance.

---

### PERF-002 — All work runs on one thread, and the row buffer is a single shared static

| | |
|:--|:--|
| **Root cause** | `ROOT-002` |
| **Severity** | High |
| **Confidence** | Medium |
| **Priority** | P1 |
| **Category** | concurrency |
| **Location** | `src/main.s:23` (`_start`), `src/blas.s:6` (`rowbuf`) |
| **Tags** | scalability-risk |

**Problem**
The program never creates a thread, and `linear_at` writes every row through one static
buffer, so rows cannot be computed in parallel as written.

**Performance principle**
Independent units of work should not be forced through one executor or one piece of shared
mutable state.

**Evidence**
No `clone` or `futex` system call in `src/` (searched). `rowbuf` is declared once in `.bss`
(`src/blas.s:6`) and used by address in `linear_at` (`:95`, `:98`). No runtime evidence.

**Impact**
Position: critical path. Frequency: per token. Growth: O(n) in model size with a fixed
divisor of one core. Blast radius: the whole program.

**Conditions**
Matters when generation speed is a goal. The machine has 48 logical processors; llama.cpp
measurements on this model show speed rising to 16 threads and flat beyond (§4).

**Counter-evidence**
Looked for any per-thread storage or thread-local addressing: none. Looked for evidence that
more threads would not help: the llama.cpp thread scan shows a gain up to 16 threads, which
supports the finding rather than refuting it.

**Why this might not matter**
Threading before the forward pass is correct multiplies the cost of every later bug. The
order "correct first, parallel second" is defensible; the finding is about not building in
the obstacle (the shared buffer), not about adding threads today.

**Recommendation**
Pass the scratch buffer to `linear_at` as an argument (or take it from the caller's stack)
now, so the routine is re-entrant. Add a fixed worker pool with row ranges per worker when
the forward pass is verified.

**Alternatives**

| Option | | Why |
|:--|:--|:--|
| A — re-entrant kernels now, worker pool after verification | **preferred** | Costs one register today; keeps single-threaded debugging |
| B — worker pool now | | Parallel bugs on top of unverified mathematics |
| C — processes instead of threads | | No shared state to coordinate, but duplicated state per process and no gain over A |

**Trade-offs**
A worker pool in assembly without libc needs `clone`, per-thread stacks and `futex` waits:
new failure modes (lost wake-ups, stack overruns) and harder debugging.

**Validation**
Baseline: time per token single-threaded (needs PERF-004). Measurement: the same at 8, 16
and 24 workers. Expectation: improvement up to the bandwidth bound seen with llama.cpp.
Falsifier: no gain from 1 to 8 workers. Guard: identical output for 1 and N workers.

---

### PERF-003 — Model pages are mapped without read-ahead advice or placement

| | |
|:--|:--|
| **Root cause** | `ROOT-003` |
| **Severity** | Medium |
| **Confidence** | Medium |
| **Priority** | P2 |
| **Category** | io |
| **Location** | `src/gguf.s:48` (`gguf_load`) |
| **Tags** | needs-measurement |

**Problem**
The model file is mapped with a plain private read-only mapping; first touch of each page
takes a fault, and which NUMA node holds a page is left to whoever touched it first.

**Performance principle**
Fix the placement and the warm-up of large read-mostly data deliberately instead of
inheriting it from access order.

**Evidence**
`src/gguf.s:48-54`: `mmap` with `PROT_READ`, `MAP_PRIVATE`, no `MAP_POPULATE`, and no
`madvise` or `mbind` call anywhere in `src/` (searched). No runtime evidence.

**Impact**
Position: critical path on first use of each page, then none. Frequency: once per page per
cold start. Growth: O(n) in file size. Blast radius: the program; on a two-node machine,
steady-state speed too if pages sit on the far node.

**Conditions**
Matters on a cold page cache, and in steady state only on a multi-node machine when several
threads read the weights (so after PERF-002). When the production server already has the
same file mapped, the pages are warm and their placement is the one that server chose.

**Counter-evidence**
The same model file is mapped by the production server on this machine, so in practice the
pages are usually already in the page cache; that lowers the cold-start part of this finding
and is reflected in the Medium severity.

**Why this might not matter**
Single-threaded and with a warm cache — the present state — neither faults nor placement are
visible. This is a future risk tied to PERF-002.

**Recommendation**
When threading is added, decide placement explicitly (interleave across both nodes, or bind
per tensor to the node of the workers that read it) and measure both.

**Alternatives**

| Option | | Why |
|:--|:--|:--|
| A — decide placement together with the threading design | **preferred** | Placement only matters once more than one node reads |
| B — `MAP_POPULATE` now | | Removes later faults but makes every short command (`list`) read the whole file |

**Trade-offs**
Explicit placement means `mbind`/`move_pages` calls and a dependence on page-cache state that
another process controls.

**Validation**
`perf stat -e page-faults` on a run, cold and warm (`safe-on-production`, but dropping the
page cache to make it cold is `not-safe-on-production`: it evicts the production server's
model pages). Falsifier: no difference in time per token between placements.

---

### PERF-004 — Nothing in the program measures time

| | |
|:--|:--|
| **Root cause** | `ROOT-004` |
| **Severity** | Medium |
| **Confidence** | High |
| **Priority** | P2 |
| **Category** | observability |
| **Location** | `src/main.s:23` (`_start`) |
| **Tags** | quick-win |

**Problem**
q4asm cannot report how long anything took, and there is no benchmark target, so no later
optimization can be justified or guarded.

**Performance principle**
A system has to be able to report its own cost before that cost is tuned.

**Evidence**
No `clock_gettime` or `rdtsc` in `src/` (searched); `Makefile` has only the build and `clean`
targets; `tests/dequant_check.py` and `tests/list_ref.py` compare values.

**Impact**
Position: offline (it is tooling). Frequency: per optimization attempt. Growth: O(1).
Blast radius: every other finding in this report — none can reach `Confirmed`.

**Conditions**
Applies as soon as any speed work starts. It does not affect correctness work.

**Counter-evidence**
External tools (`perf stat`, `time`) can time a whole run without code changes; that covers
whole-command timing and is why this is Medium, not High. It does not separate load time
from compute time or one layer from another.

**Why this might not matter**
If q4asm stays a correctness demonstration, external timing of whole runs is enough.

**Recommendation**
Add a `bench` command that times a fixed number of products on a named tensor and prints
seconds and bytes of weights read, and later a per-token timer in the generation loop.

**Alternatives**

| Option | | Why |
|:--|:--|:--|
| A — in-program timer around the compute only | **preferred** | Separates load from compute, usable per layer |
| B — external `perf stat` only | | No code, but mixes load, page faults and compute |

**Trade-offs**
A few dozen lines and one more system call; the timer itself must stay out of inner loops.

**Validation**
The command prints a time that agrees with `perf stat` task-clock for the same run within
the cost of loading. Guard: the benchmark target in the Makefile.

---

### Considered and not reported

| Observation | Location | Why discarded | Revisit when |
|:--|:--|:--|:--|
| `find_tensor` scans all 912 entries with a byte compare | `src/util.s:36` | Called once per command today | It is called per token; resolve tensors once at load instead |
| `alloc` maps new memory on every call and never frees | `src/util.s:72` | One or two calls per process today | It is called inside the token loop |
| `expf` is scalar | `src/math.s:27` | No caller on a hot path yet (softmax over 248320 logits is not written) | The sampler exists |
| `out_char` pushes one byte through `out_bytes` | `src/io.s:58` | Listing only | Token text output proves slow |

### Adjacent findings — outside performance scope

### COR-001 — The GGUF parser does not check the file bounds

| | |
|:--|:--|
| **Kind** | Correctness |
| **Confidence** | High |
| **Risk** | Low |
| **Location** | `src/gguf.s:27` |

**Problem** Lengths and counts read from the file are used to advance the cursor without a
check against the end of the mapping; `r14` is saved for that purpose but never set.

**Evidence** `src/gguf.s:70-72` (key length), `:201-203` (string), `:205-218` (array); no
comparison against the mapped size anywhere in the file.

**Impact** Low: a truncated or damaged file ends in a segmentation fault or a silently wrong
tensor table instead of an error message. The input is a local file the owner chose.

**Recommendation** Keep the end of the mapping and compare the cursor after each advance.

**Trade-offs** A compare and branch per metadata item; not on any hot path.

**Validation** Run `q4asm list` on a truncated copy of the file and expect the error message.

**Would need** A fuzzing pass over the parser if untrusted files ever become an input.

### COR-002 — Kernels silently assume row lengths and types they do not check

| | |
|:--|:--|
| **Kind** | Correctness |
| **Confidence** | High |
| **Risk** | Medium |
| **Location** | `src/blas.s:54`, `src/blas.s:73`, `src/dequant.s:74` |

**Problem** Three unchecked assumptions: a row longer than 16384 elements overruns `rowbuf`;
an unsupported type makes `type_row_bytes` divide by zero; and a row length that is not a
multiple of the block size loses its tail without a message.

**Evidence** `src/blas.s:6` (fixed size) against `:93-97` (no length check); `:11-12` (zero
entries in `blk_elems`) against `:61` (`div rcx`); `src/dequant.s:74`, `:121` (`shr` drops
the remainder).

**Impact** Medium: all tensors of the present model satisfy the assumptions, so results are
right today, but a wrong result from a dropped tail would not be detected by anything.

**Recommendation** Check the three conditions once per call in `linear_at` and stop with a
message.

**Trade-offs** Three compares per product.

**Validation** A test that calls `test-linear` on a tensor with a short first dimension and
expects either a correct result or the error.

**Would need** A correctness-focused test pass over every tensor shape in the model.

---

## 8. Prioritized action plan

### P1 — High priority

| Order | ID | Priority | Effort | Why here |
|:--|:--|:--|:--|:--|
| 2 | PERF-001 | P1 | days | After the timer exists and the forward pass is verified |
| 3 | PERF-002 | P1 | hours now (re-entrant buffer), days later (worker pool) | The buffer change is cheap before more callers exist |

### P2 — Medium priority

| Order | ID | Priority | Effort | Why here |
|:--|:--|:--|:--|:--|
| 1 | PERF-004 | P2 | hours | Sequenced first because it is cheap and every other validation depends on it |
| 4 | PERF-003 | P2 | hours | Only meaningful together with threading |

**If only one thing is done:** add the timer (PERF-004) — until then nothing else here can be shown to matter or to have worked.

---

## 9. Validation plan

### PERF-001

- **Baseline:** time of one product on a fixed tensor through the current path — safe-on-production: yes
- **Change:** direct quantized dot kernel for the same format
- **Measurement:** task-clock of the product
- **Expectation:** lower; no magnitude claimed
- **Falsifier:** unchanged task-clock
- **Guard:** value comparison against `linear_at`
- **Commands:**
  - `safe-on-production` `perf stat -e task-clock,page-faults ./q4asm test-linear blk.0.ssm_out.weight <split 1> <split 2> > /dev/null` — baseline of the dequantize-then-dot path, including load

### Instrumentation gaps to close first

An in-program timer and a benchmark command (PERF-004). Until they exist, the only
measurement available mixes file mapping, page faults and compute.

---

## 10. Machine-readable output

```json
{
  "schema_version": "1.0",
  "mode": "full",
  "reproducibility": {
    "generated_at": "2026-12-07",
    "skill_version": "2.0.0",
    "spec": "backend-performance-review",
    "model": "Claude Code",
    "repository": { "name": "q4asm (not a git repository; no commit)" }
  },
  "completeness": {
    "review_confidence": "Medium",
    "evidence_available": "uninstrumented",
    "ranking_method": "structural-signals-only",
    "repository_coverage": "all 8 source files, Makefile and 3 test files read in full",
    "critical_paths_identified": 1,
    "critical_paths_analyzed": 1,
    "shared_resources_identified": 2,
    "shared_resources_analyzed": 2,
    "technology_support": [ { "technology": "x86-64 assembly (GNU as)", "tier": "generic" } ],
    "unknowns": [
      { "subject": "time per token and per product", "reason": "no-evidence-exists", "what_would_resolve_it": "in-program timer (PERF-004)" },
      { "subject": "cost of layers not yet written", "reason": "no-evidence-exists", "what_would_resolve_it": "review again when the forward pass exists" },
      { "subject": "micro-architectural quality of the kernels", "reason": "technology-unsupported", "what_would_resolve_it": "hand review with perf counters" }
    ]
  },
  "assumptions": {
    "known": [ "single process, single thread (src/main.s:23-48)", "AVX and F16C, no AVX2 or FMA" ],
    "unknown": [ "speed target", "whether it runs beside the production server", "context lengths" ],
    "assumed": [ "linear_at becomes the product of the token loop", "generation speed matters" ],
    "derived": [],
    "measured": [ "llama.cpp on the same model: 46 % in the Q8_0 dot kernel, flat from 16 threads, 3.0-3.3 GB read per token (input/ideas/qwen4-lossless-speed-design.md:31-35)" ]
  },
  "decision_changing_questions": [
    { "question": "Is there a speed target for q4asm?", "what_it_would_change": "without one PERF-001/002/003 become Low", "decision_dimensions": ["severity", "recommendation"], "expected_decision_value": "highest", "affects": ["PERF-001", "PERF-002", "PERF-003"] },
    { "question": "Will q4asm run while the production server is serving?", "what_it_would_change": "PERF-003 severity", "decision_dimensions": ["severity"], "expected_decision_value": "medium", "affects": ["PERF-003"] }
  ],
  "root_causes": [
    { "id": "ROOT-001", "description": "weights are converted to f32 on every use", "findings": ["PERF-001"] },
    { "id": "ROOT-002", "description": "no parallel execution and a shared static scratch buffer", "findings": ["PERF-002"] },
    { "id": "ROOT-003", "description": "page warm-up and NUMA placement left to access order", "findings": ["PERF-003"] },
    { "id": "ROOT-004", "description": "no timing in the program", "findings": ["PERF-004"] }
  ],
  "findings": [
    {
      "id": "PERF-001", "stable_id": "637e80e870c656f8", "root_cause_id": "ROOT-001", "state": "OPEN",
      "severity": "High", "confidence": "Medium", "priority": "P1", "category": "serialization",
      "location": { "file": "src/blas.s", "line": 73, "symbol": "linear_at" },
      "tags": ["needs-measurement"],
      "problem": "Each weight row is dequantized to an f32 buffer and then multiplied, for every output row.",
      "performance_principle": "Do not materialize an intermediate representation the consumer reads once; work on the stored form.",
      "evidence": ["src/blas.s:93-101", "src/dequant.s:73-92", "src/dequant.s:120-161", "no runtime evidence"],
      "evidence_quality": "Moderate",
      "impact": { "position": "critical-path", "frequency": "per-item", "growth": "O(n)", "blast_radius": "service", "amplification": "one dequant call and one dot call per output row" },
      "conditions": "linear_at is the product used during generation and generation speed is a goal; both assumed.",
      "counter_evidence": ["largest row is 8192 elements (32 KiB f32), so the temporary adds processor work, not main-memory traffic", "no direct kernel exists"],
      "why_this_might_not_matter": "llama.cpp on this model is bandwidth-bound from 16 threads; at that bound per-element processor work is not the limit.",
      "recommendation": "Keep linear_at as the reference; add kernels that multiply the stored integers and apply the block scale once per block.",
      "alternatives": ["direct quantized dot kernels (preferred)", "widen dequantizers to 8 floats", "dequantize the whole model once at load"],
      "trade_offs": "Last-bit differences from the reference path; more code per format without AVX2.",
      "validation": { "commands": [ { "command": "perf stat -e task-clock,page-faults ./q4asm test-linear blk.0.ssm_out.weight <split 1> <split 2> > /dev/null", "purpose": "baseline of the dequantize-then-dot path, including load", "safety": "safe-on-production" } ] }
    },
    {
      "id": "PERF-002", "stable_id": "c798a31c11babab3", "root_cause_id": "ROOT-002", "state": "OPEN",
      "severity": "High", "confidence": "Medium", "priority": "P1", "category": "concurrency",
      "location": { "file": "src/main.s", "line": 23, "symbol": "_start" },
      "tags": ["scalability-risk"],
      "problem": "No thread is ever created and linear_at writes through one static buffer.",
      "performance_principle": "Independent units of work should not be forced through one executor or one piece of shared mutable state.",
      "evidence": ["no clone or futex in src/", "src/blas.s:6", "src/blas.s:95", "no runtime evidence"],
      "evidence_quality": "Moderate",
      "impact": { "position": "critical-path", "frequency": "per-request", "growth": "O(n)", "blast_radius": "service" },
      "conditions": "Generation speed is a goal; llama.cpp on this model gains up to 16 threads.",
      "counter_evidence": ["no per-thread storage found", "the llama.cpp thread scan supports rather than refutes the finding"],
      "why_this_might_not_matter": "Threading before the forward pass is verified multiplies the cost of later bugs.",
      "recommendation": "Make linear_at re-entrant now (scratch buffer as an argument); add a worker pool after verification.",
      "alternatives": ["re-entrant kernels now, pool later (preferred)", "pool now", "processes"],
      "trade_offs": "clone, per-thread stacks and futex waits without libc; harder debugging.",
      "validation": { "commands": [] }
    },
    {
      "id": "PERF-003", "stable_id": "965e885d49215dcd", "root_cause_id": "ROOT-003", "state": "OPEN",
      "severity": "Medium", "confidence": "Medium", "priority": "P2", "category": "io",
      "location": { "file": "src/gguf.s", "line": 48, "symbol": "gguf_load" },
      "tags": ["needs-measurement"],
      "problem": "The model is mapped without read-ahead advice or NUMA placement.",
      "performance_principle": "Fix placement and warm-up of large read-mostly data deliberately.",
      "evidence": ["src/gguf.s:48-54", "no madvise or mbind in src/", "no runtime evidence"],
      "evidence_quality": "Moderate",
      "impact": { "position": "critical-path", "frequency": "rare", "growth": "O(n)", "blast_radius": "service" },
      "conditions": "Cold page cache, or several threads reading on a two-node machine.",
      "counter_evidence": ["the production server maps the same file, so pages are usually warm"],
      "why_this_might_not_matter": "Single-threaded with a warm cache, neither faults nor placement are visible.",
      "recommendation": "Decide placement explicitly together with the threading design and measure both options.",
      "alternatives": ["decide with threading (preferred)", "MAP_POPULATE now"],
      "trade_offs": "mbind/move_pages calls and dependence on page-cache state another process controls.",
      "validation": { "commands": [] }
    },
    {
      "id": "PERF-004", "stable_id": "32a013266ecdc237", "root_cause_id": "ROOT-004", "state": "OPEN",
      "severity": "Medium", "confidence": "High", "priority": "P2", "category": "observability",
      "location": { "file": "src/main.s", "line": 23, "symbol": "_start" },
      "tags": ["quick-win"],
      "problem": "The program cannot report how long anything took and has no benchmark target.",
      "performance_principle": "A system has to report its own cost before that cost is tuned.",
      "evidence": ["no clock_gettime or rdtsc in src/", "Makefile has build and clean only", "tests compare values only"],
      "evidence_quality": "Strong",
      "impact": { "position": "offline", "frequency": "rare", "growth": "O(1)", "blast_radius": "service" },
      "conditions": "Any speed work starts.",
      "counter_evidence": ["perf stat and time can time whole runs without code changes"],
      "why_this_might_not_matter": "If q4asm stays a correctness demonstration, external timing is enough.",
      "recommendation": "Add a bench command timing a fixed number of products, later a per-token timer.",
      "alternatives": ["in-program timer (preferred)", "external perf stat only"],
      "trade_offs": "A few dozen lines and one more system call.",
      "validation": { "commands": [] }
    }
  ],
  "considered_not_reported": [
    { "observation": "find_tensor scans all entries", "why_discarded": "called once per command", "location": "src/util.s:36", "revisit_when": "called per token" },
    { "observation": "alloc never frees", "why_discarded": "one or two calls per process", "location": "src/util.s:72", "revisit_when": "called in the token loop" },
    { "observation": "expf is scalar", "why_discarded": "no hot caller yet", "location": "src/math.s:27", "revisit_when": "the sampler exists" }
  ],
  "adjacent_findings": [
    { "id": "COR-001", "kind": "correctness", "confidence": "High", "risk": "Low", "problem": "The GGUF parser does not check file bounds.", "evidence": ["src/gguf.s:70-72", "src/gguf.s:201-203", "src/gguf.s:205-218"], "recommendation": "Compare the cursor against the end of the mapping after each advance.", "location": "src/gguf.s:27", "assessed_properly_by": "fuzzing of the parser" },
    { "id": "COR-002", "kind": "correctness", "confidence": "High", "risk": "Medium", "problem": "Kernels assume row length <= 16384, a supported type, and whole blocks, without checks.", "evidence": ["src/blas.s:6", "src/blas.s:61", "src/dequant.s:74"], "recommendation": "Check the three conditions once per call in linear_at.", "location": "src/blas.s:73", "assessed_properly_by": "a correctness test pass over every tensor shape" }
  ]
}
```

---

## 11. Notes on this review

- Findings are classified by evidence grade; none is `Confirmed`, because no runtime artifact for q4asm exists.
- No runtime metric of q4asm in this report was estimated. The only figures are llama.cpp measurements cited from the parent repository's design note, and sizes read from the code.
- The review skill targets backend services; for an assembly inference engine only its general principles apply.
