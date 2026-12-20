# The development server: the complete record

This file exists only on the branch `dl360p`. The branch is `main` plus everything that
is specific to the one machine q4asm was written and measured on: its hardware as the
system reports it, its system settings, where things are on its disks, the services that
run there and the rules for working next to them, and every constant in the source that
was chosen by a measurement on it.

`main` describes the same machine in general terms ([hardware.md](hardware.md)) and keeps
paths and accounts out. Nothing in the source code differs between the two branches.

What is deliberately not here: network addresses, credentials, and anything about other
users' work on the machine.

Recorded 2026-12-08.

## Hardware

| | |
|---|---|
| System | HP ProLiant DL360p Gen8, BIOS P71 of 2019-05-24, host name `dl360p` |
| Processors | 2 x Intel Xeon E5-2697 v2 @ 2.70 GHz (family 6, model 62, stepping 4, microcode 0x42e) |
| Cores | 12 per socket, 2 hardware threads per core, 48 logical processors |
| Clock | 1.2 to 3.5 GHz; the time-stamp counter runs at 2.7 GHz (the cycle counts of the timers) |
| Memory | 8 x 16 GB DDR3 with ECC at 1600 MT/s: slots 1, 4, 9 and 12 of each processor, one module in each of its four channels; the other 16 slots are empty |
| Memory per node | node 0: 64,404 MB, node 1: 64,451 MB; node distance 10 local, 20 remote |

Caches of one core, from `/sys/devices/system/cpu/cpu0/cache`:

| Cache | Size | Sets | Ways | Line | Shared by |
|---|---|---|---|---|---|
| L1 data | 32 KB | 64 | 8 | 64 | the two hardware threads of the core |
| L1 instruction | 32 KB | 64 | 8 | 64 | the same |
| L2 | 256 KB | 512 | 8 | 64 | the same |
| L3 | 30,720 KB | 24,576 | 20 | 64 | all 12 cores of the socket |

Numbering of the logical processors, which `pin_self` in `src/thread.s` assumes:

| Node | First hardware thread of every core | Second hardware thread |
|---|---|---|
| 0 | 0 to 11 | 24 to 35 |
| 1 | 12 to 23 | 36 to 47 |

Thread k of q4asm runs on processor k for k below 12 and on processor 12 + (k - 12) for
the second half of the threads; with more than 24 threads the second round uses the
siblings.

Processor flags (`/proc/cpuinfo`):

    fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi
    mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc arch_perfmon
    pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf pni pclmulqdq dtes64
    monitor ds_cpl vmx smx est tm2 ssse3 cx16 xtpr pdcm pcid dca sse4_1 sse4_2 x2apic popcnt
    tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm cpuid_fault epb pti intel_ppin ssbd
    ibrs ibpb stibp tpr_shadow flexpriority ept vpid fsgsbase smep erms xsaveopt dtherm ida
    arat pln pts vnmi md_clear flush_l1d

What the engine uses of them: `avx`, `f16c`, `ssse3`, `sse4_1`, and `constant_tsc`
for the `rdtsc` timers. What is absent and shaped the
code: `avx2`, `fma`, `bmi1`, `bmi2`, `avx512*`.

Not recorded: the state of the hardware prefetchers (reading the register needs
privileges that were not used). The behaviour of the adjacent-line prefetcher and of the
stream prefetcher was observed through measurements
([D20](decisions.md#d20), [D22](decisions.md#d22)), so both are on.

## System

| | |
|---|---|
| Distribution | Ubuntu 26.04.1 LTS |
| Kernel | Linux 7.0.0-44-generic x86_64 |
| Transparent huge pages | `madvise` (defrag `madvise`); the engine does not ask for them, see [D20](decisions.md#d20) |
| Explicit huge pages | none reserved |
| Automatic NUMA balancing | off (`kernel.numa_balancing = 0`) |
| Hardware threads | on (`smt: on`); the engine uses one per core |
| Frequency scaling | driver `intel_cpufreq`, governor `schedutil`, turbo on |
| Isolated processors | none |
| `perf_event_paranoid` | 4: no performance counters for ordinary accounts, which is why every measurement of the project is a cycle count taken by the program itself |
| Swappiness | 60 |

Tools the project was built and checked with: GNU assembler and linker 2.46 (Binutils for
Ubuntu), GNU Make 4.4.1, g++ 15.2.0 (for `tests/ref.cpp` only), Python 3.14.4.

## Where things are

| What | Path |
|---|---|
| This repository | `/home/claude/llama.cpp-ivy-bridge/output/goal40/asm-engine` (inside the git-ignored `output/` directory of a llama.cpp fork; the fork's own instructions do not govern this program) |
| The model | `/opt/qwen4-bench/Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-00001-of-00002.gguf` (24,719,106,144 bytes) and `...-00002-of-00002.gguf` (11,520,258,240 bytes) |
| Qwen's updated draft block (2026-12-07, [D39](decisions.md#d39)) | `/data/nvme/models/qwen4-35b-a3b-mtp1207-q5_k.gguf` (1,685,523,936 bytes, Unsloth's `MTP/mtp-Qwen4-35B-A3B-Q5_K.gguf`), served with `-M` until 2026-12-18 and still the `MTP` of [`local.mk`](../local.mk), so `make check` runs with it; its Q8_0 version `/data/nvme/models/qwen4-35b-a3b-mtp1207-q8_0.gguf` (2,006,805,984 bytes) was measured and is not used |
| The draft block trained here for Turkish and code (2026-12-18, [D85](decisions.md#d85)) | `~/.local/lib/q4asm/mtp-qwen4-35b-a3b-tr-code-1218-q8_0.gguf` (915,170,592 bytes, sha256 `d273568f...`, read-only), next to the installed binary, served with `-M` since 2026-12-18; it carries its table for `-s gain`. The tools, data and earlier blocks of the training are under `build/exp/head` (not in the repository), where `out/mtp-run2.gguf` is the same file under a second name |
| The list of the draft head ([D41](decisions.md#d41)) | `~/.local/lib/q4asm/draft-ids.txt`, a copy of `data/draft-ids.txt` (24,313 ids since 2026-12-20, [D86](decisions.md#d86); the 8,426 ids before are `draft-ids.txt.prev-86fdd9f` next to it), read by the service with `-F`; the texts it was made from are in this machine's scratch space only, the prompts in `data/draft-prompts.json` |
| The reference llama.cpp | the worktree `/home/claude/llama.cpp-ivy-bridge/output/goal40/src-qwen4`, branch `goal40-qwen4` at commit `423c5e3e1`, built in `build/bin`; not to be modified |
| gguf-py | `gguf-py` inside that worktree |
| Reference dumps | `build/ref1`, `build/ref5` in this repository (`make refs`) |
| Snapshots of the sources | `snapshots/` (`tools/snap.sh`), not tracked |

[`local.mk`](../local.mk) holds the two paths the Makefile needs and is tracked on this
branch, so `make check` works here without arguments.

## Services

| Service | Account | Address | Notes |
|---|---|---|---|
| q4asm | `claude` | 127.0.0.1:8189 | systemd user unit `q4asm`, installed and enabled 2026-12-07 from [`deploy/q4asm.service`](../deploy/q4asm.service), which on this branch has the real paths. `systemctl --user status q4asm`; log: `journalctl --user -u q4asm`; `systemctl --user disable --now q4asm` removes it |
| The llama.cpp server the model is served by in production | `agent` | 127.0.0.1:8088 | `llama-server` of the fork with its own speculative decoding (`ngram-mod` and `draft-mtp`); maps the same model file. It is what the "llama.cpp" columns of [plan.md](plan.md) were measured on |
| The test server of `make check` | whoever runs it | 127.0.0.1:8197 | started and stopped by T-SRV (`PORT=` changes it) |

q4asm holds about 11 GB while it runs, plus about 2.2 GB for every conversation of 48,000
tokens it keeps (up to four), and uses no processor time between requests.

## Rules for working on this machine

- **The production server is not this project's.** Nothing here may stop, restart or
  reconfigure it, or change the model it serves. Only timings may be taken from it, never
  the content of its conversations.
- **q4asm is the default model of the agent framework** (OpenClaw 2026.12.4, account
  `agent`) since 2026-12-08, as decided: provider `q4asm` in its
  `openclaw.json`, `agents.defaults.model.primary` = `q4asm/qwen4-35b-a3b`, and the
  llama.cpp server (`dl360p-local/qwen4-35b-a3b`) as the fallback. The file as it was
  before is next to it (`openclaw.json.bak-20261208-q4asm`). The first hour of real use is
  what [D25](decisions.md#d25) records; the default went back to the llama.cpp server for
  the two hours it took to build that, and to q4asm again with build e3c995f. Two test sessions through the gateway in turn: 258 s for the first prompt of 17,118 tokens, then 5 to 11 s per turn.
- **What follows for work here.** While the unit is stopped for a measurement, the
  framework's requests go to the fallback, and the llama.cpp server at work disturbs the
  measurement: look at `top` first and measure when the framework is quiet. A restart of
  the unit used to lose the conversations it holds; since build e6498cd it writes them to
  `~/.local/state/q4asm/kept.bin` when it is stopped and reads them when it starts
  (`-k`, [D25](decisions.md#d25); measured through the framework: 277 s for a new prompt of 17,668 tokens, 11 s for the next turn after a restart of the unit). Since build 95689bd the unit runs with `-K 600`: after ten idle minutes the file is written too ([D30](decisions.md#d30)), so a kill or a crash loses only what came after the last such writing. Since build 89c022b it runs with `-M` and the updated draft block ([D39](decisions.md#d39)); the file of kept conversations written before that start was not read, because its identity includes the files of the model. Since build 123829f the draft head is a matrix of its own, half on each socket ([D40](decisions.md#d40)); the file of kept conversations stays valid across that change (same files, same state). Since build ec08883 it runs with `-F` and the list of `data/draft-ids.txt`, installed as `~/.local/lib/q4asm/draft-ids.txt` next to the binary ([D41](decisions.md#d41)): Turkish answers get drafts for nearly all of their tokens; the list does not change the state of a conversation, so the file of kept conversations stays valid too. Since build 13b2132 it makes a third draft while first drafts are mostly right ([D42](decisions.md#d42)). Since build 9f48f5d the batch job of the delta rule hands out quarters of heads ([D43](decisions.md#d43)); the state is the same bit for bit, so the file of kept conversations stays valid. Since build a66ac68 the main thread does the feed-forward half's own work for a single token while the shared expert's products run ([D44](decisions.md#d44)); results the same bit for bit. Without a file the next
  prompt of every session is processed from its start: with prompts of 40,000 tokens
  that is ten minutes each. Since build bf102f8 a prompt goes 128 tokens a batch
  ([D48](decisions.md#d48)): 240 s for 17,327 tokens through a server of its own, 246 s
  before. Since build e416166 the checkpoints spread over the whole sequence
  ([D49](decisions.md#d49)): a new session that begins like the one before goes back into
  what they share, and the log line (`journalctl --user -u q4asm`) says per request how many
  tokens came from the cache and how many the prompt shared.
  Since build 946af80 it runs with `-L ~/.local/state/q4asm/requests`: every chat request
  is saved there as it came, with the token ids of its prompt (`tools/ids_text.py` shows them
  as text), so that real sessions can be read and replayed; at the traffic of 2026-12-10
  that is about 100 MB a day, and nothing deletes the files.
  Since build 65fd5da a new session pins a checkpoint 128 tokens before where it parts from
  the session before ([D50](decisions.md#d50)), so the next new session of the framework
  goes back there instead of 2,800 to 6,400 tokens earlier, and a further draft follows only
  one at least 0.95 probable ([D51](decisions.md#d51)). The file of kept conversations stays
  valid (same state; a pinned checkpoint is a bit of its age).
  Since build fa0f1f3 the ends of the last six prompts stay among the checkpoints
  ([D52](decisions.md#d52)): a request of the framework that goes on from an answer a few
  turns back no longer processes thousands of shared tokens again.
  Since build f6416b5 a request that changes the end of the one before goes back as far
  the second time ([D53](decisions.md#d53)). Prompt speed hardly falls with the context
  (66 tokens/s after 59,000 tokens); the slower prompts in the journal at long contexts
  ran beside another request or beside the llama.cpp server at work.
  Since build 13b34f7 the unit runs with `-P` ([D54](decisions.md#d54)): the model files
  lie on the ZFS dataset `ssd/opt` (records of 128 KB, zstd), where a row of the n-gram
  table that is not in the page cache costs 0.5 to 0.9 ms, and only 2.2 of the 10.7 GB of
  that split were in it; text the server had not seen before ran 12 to 38% slower in
  generation and a fifth slower in prompts. With the tables in memory the server holds
  about 22 GB before its conversations, and starts in 15 to 35 s.
  Since build 04e5289 the rows of the float tensors are unpacked once for all activations
  of a batch ([D55](decisions.md#d55)): prompts 2% faster.
  Since build d59492d the 512 best pools of a long context are found in two passes over
  the scores ([D56](decisions.md#d56)): the framework's contexts of 65,000 to 72,000 tokens
  decode 1.0% (with drafts) to 1.4% faster.
  Since build 673da8c the draft head takes up the tokens of every prompt
  ([D57](decisions.md#d57)): answers in the framework's long conversations come 2.6% faster
  (36.3 tokens per second in contexts of 65,000 to 72,000 tokens).
  Since build 8a9a522 a change of conversation is copied on all threads
  ([D58](decisions.md#d58)): a request that comes back to a kept conversation of 65,000
  tokens starts 1.3 to 2.3 s sooner (17 of the framework's 41 requests of an evening).
  Since build 533fc31 the float matrices of a prompt batch are multiplied in groups of
  rows ([D59](decisions.md#d59)): prompts 1.3% faster.
  Since build 5075e3e the last chunks of a prompt batch's row jobs are smaller
  ([D60](decisions.md#d60)): prompts another 1.1% faster.
  Since build 4a09385 the small matrices of a prompt batch go out in one piece a
  thread ([D61](decisions.md#d61)): prompts another 2.3% faster; a prompt of 17,327 tokens
  takes 218 s (79 tokens per second).
  Since build 7630ab8 the sampler asks the tool grammar about few tokens and the draft
  block's caches are filled without its attention ([D62](decisions.md#d62),
  [D63](decisions.md#d63)): the framework's requests, which carry tools and are sampled
  at temperature 1.0, generate 7.1% faster in its long conversations (34.0 tokens per
  second in contexts of 65,000 to 72,000 tokens where it was 31.6; 37.1 at temperature
  0).
  Since build e6e3966 the tool of a call is looked up once and the first bytes of the
  tokens are tested sixteen at a time ([D64](decisions.md#d64),
  [D65](decisions.md#d65)): another 2.1% (34.7 tokens per second; 37.9 at temperature
  0).
  Since build 4b0cd83 the indexer scores the pools of a long context for 8 tokens of a
  prompt batch at a time, the four heads of a score together
  ([D66](decisions.md#d66)): a new message of 4,330 tokens at the end of the
  framework's long conversations is processed 4.5% faster (76 tokens per second), a
  prompt of 17,327 tokens in 214 s (81 tokens per second).
  Since build eb295b1 the sum of the values in attention takes its half floats
  converted once and two heads a pass ([D67](decisions.md#d67)): such a message
  another 2.1% faster (78 tokens per second), generation in those conversations 0.7%
  (35.3 tokens per second with the framework's sampling; 38.4 at temperature 0).
  Since build 6ccb6b2 the private copy of the Q8_0 rows holds the values of every four
  blocks interleaved, and the sums of the blocks need no horizontal adds
  ([D68](decisions.md#d68)): such a message another 2.2% faster (79.5 tokens per
  second), generation in those conversations 0.9% (35.8 tokens per second with the
  framework's sampling; 38.6 at temperature 0), a prompt of 17,327 tokens in 210 s
  (83 tokens per second).
  Since build a5d93e1 the passes of a prompt batch over rows that are in the cache run a
  kernel made for that ([D69](decisions.md#d69)): such a message another 2.7% faster
  (81 tokens per second), generation in those conversations 0.8% (36.0 tokens per second
  with the framework's sampling; 39.1 at temperature 0), a prompt of 17,327 tokens in
  199 s (87 tokens per second).
  Since build 1fbcdba the experts' K blocks are stored with the weights of every two
  sub-blocks interleaved, and one multiply applies both scales
  ([D70](decisions.md#d70)): such a message another 2.5% faster (84 tokens per
  second), generation in those conversations 1.6% (36.7 tokens per second with the
  framework's sampling; 39.8 at temperature 0), a prompt of 17,327 tokens in 194 s
  (90 tokens per second).
  Since build 3354b2b the K kernels have fewer instructions around their products
  ([D71](decisions.md#d71)): such a message another 0.9% faster (84 tokens per
  second); generation as before (36.9 tokens per second with the framework's
  sampling; 40.1 at temperature 0).
  Since build ae6ffd7 the passes of a prompt batch over rows in the cache take two
  activations at a time ([D72](decisions.md#d72)): such a message another 4.2% faster
  (88 tokens per second), generation in those conversations 1.3% (37.1 tokens per
  second with the framework's sampling; 40.4 at temperature 0), a prompt of 17,327
  tokens in 181 s (96 tokens per second).
  Since build 80f01a7 the Q8_0 kernel of a token and its drafts takes the absolute
  values of the weights once for all of them ([D73](decisions.md#d73)): generation in
  those conversations 2.8% faster (38.3 tokens per second with the framework's
  sampling; 41.5 at temperature 0).
  Since build b0a143d the K kernels take two activations a step
  ([D74](decisions.md#d74)): a new message at the end of the framework's long
  conversations another 2.4% faster (92 tokens per second), a prompt of 17,327 tokens
  in 179 s (97 tokens per second).
  Since build b07e348 the passes over cached Q8_0 rows take four activations
  ([D75](decisions.md#d75)): a new message at the end of those conversations another
  0.8 to 1.0% faster, a prompt of 17,327 tokens in 174 s (99.5 tokens per second).
  Since build b871dac the kernel of a token and its drafts addresses them by the step
  ([D76](decisions.md#d76)): generation with drafts in those conversations 0.8% faster.
  Since build 4f14105 a token with its drafts writes one version of the delta-rule
  state and computes the accepted one when drafts are rejected ([D77](decisions.md#d77)):
  drafted generation 2.2 to 2.5% faster.
  Since build fcb5f58 the draft head holds 4 bits a weight, 76 MB a draft step instead of
  110 ([D78](decisions.md#d78)): drafted code 1.2% faster, Turkish unchanged.
- **The model file is checked as it is read** ([D80](decisions.md#d80)): the deployed files load
  as before, and `make check` now starts with T-GGUF (29 damaged files, a few seconds;
  one is sparse, 11.5 GB on paper, in `build/gguf-tmp`).
- **The unit ran with `-s auto` from 2026-12-14 to 2026-12-17** ([D81](decisions.md#d81)): the
  drafting thresholds and the depth of the drafts follow the text. The option came
  with build 491cbf5 (it stands before `-k` on the command line: the options have a
  fixed order). With it the last answer of the framework's long conversations was
  5.2% faster with the framework's sampling (41.5 tokens per second against 39.4) and
  1.4% at temperature 0 (43.7 against 43.1), new code 8.2% (40.1 against 36.9),
  Turkish 2.3%; English prose was 0.6% slower, more than the 0.5% a change may lose
  on any workload by the rule of these measurements. It was decided to take the
  option all the same, for what the conversations gain. The values of its sets were
  found on this machine with the draft block and the list the unit names; to go back,
  take `-s auto` out of the unit. The same build tokenizes long pieces without a
  break faster (65,000 letters in 190 ms, 643 before); ordinary prompts are unchanged.
- **The unit runs with the draft block trained here since 2026-12-18**
  ([D85](decisions.md#d85)), with build 86fdd9f, the first that reads a block's table
  for `-s gain` from its file. Against the downloaded block, on fresh servers with the
  unit's options, three rounds in turn with at most four foreign processes busy: the
  eight fixed prompts 43.33 tokens per second against 41.21 on code (+5.1%) and 33.72
  against 31.50 on Turkish (+7.1%); with the first build of the change +6.8% and +8.4%,
  ten Turkish prompts +8.1%, sixteen requests +4.0%, the copy requests level as sets.
  The code of eight longer prompts is level (-1.3% in one chain, +1.2% in the next).
  The targets set for that work, 45 on code and 40 on Turkish, were not reached. It
  was decided to install the block. Before that the whole of `make check` passed with
  the build (341 lines, none failed) and T-SPEC and T-AGAIN with the trained block
  (100 lines). Asked of the installed service right after, the eight fixed prompts
  gave the answers of the measurements, which are those with the downloaded block,
  with 1,081 of 1,337 drafts accepted as measured; 17 processes of other sessions
  were busy then, so the speeds of that run (25.9 to 38.7) say nothing. The file of
  kept conversations (4 conversations) was not read by the new start, as with every
  change of the draft block's file, and is written anew. To go back, put
  `-M /data/nvme/models/qwen4-35b-a3b-mtp1207-q5_k.gguf` in the unit; the build before
  is `q4asm.prev-2ad363e` next to the installed one, and the new build runs the
  downloaded block as the old one did.
- **The service runs build 74a29ad since 2026-12-20** ([D86](decisions.md#d86)): the draft
  head in two stages, the kernels for passes with drafts and the longer list; the options of
  the unit are the same. The eight fixed prompts asked of the installed service gave the
  answers they gave before. The speed was measured on a disturbed night and is to
  be measured again. To go back: copy `q4asm.prev-86fdd9f` and `draft-ids.txt.prev-86fdd9f` over
  `q4asm` and `draft-ids.txt` in `~/.local/lib/q4asm` with the unit stopped.
- **The unit runs with `-s gain` since 2026-12-17** ([D84](decisions.md#d84)), with
  build 2ad363e (the build before, 08d994a, does not have the option). Against
  `-s auto` it was 6.1% faster on new code (44.5 tokens per second against 42.0), 3.4%
  on English prose and 3 to 14% on questions about a context of 102,000 characters,
  measured here with other sessions' work on the machine; a routine copied out of that
  context was 0.9% slower, and a change may lose 0.5% on no workload, so the unit was
  left as it was until copy requests were measured as a class. They were on
  2026-12-17: 20 synthetic requests, three rounds, 63.28 tokens per second against
  62.49 over all (+1.3%), the classes between -0.6% and +2.5%, single requests 4.6%
  behind to 12.8% ahead; three changes to a copy's start were built and none passed.
  It was decided to install the option as it is. Before that the tree was built anew
  and the whole of `make check` run (331 passed, none failed); asked of the installed
  service right after, five of the copy requests and two of the eight fixed prompts
  gave the answers of the measurements, the fixed prompts at 38.5 to 41.1 tokens per
  second (code) and 26.7 to 30.7 (Turkish) with other sessions' work on the machine.
  The file of kept conversations was read by the new build as it was (4
  conversations). To go back, put `-s auto` in the unit; the binary before is
  `q4asm.prev-08d994a` next to the installed one.
- **The context holds 131,072 tokens since build 5baff3c** ([D82](decisions.md#d82)); it
  held 98,304. The unit's file of kept conversations is read by the new build as it
  is. On 2026-12-14 the two settings beside it were raised to 131,072 as well: the
  llama.cpp server that stands in for this one runs with `-c 131072` (the start script
  of the account `agent`; the script as it was is next to it,
  `start_moe_dl360p.sh.bak-20261214-ctx98304`; the unit was started again, 100 s to
  its first answer), and the framework's provider entries for q4asm and for that
  server name the window (`contextWindow` in `openclaw.json`, set with
  `openclaw config set`, which needs no restart of the gateway; the file as it was:
  `openclaw.json.bak-20261214-ctx98304`). The framework compacts a conversation at
  84% of the window, about 110,000 tokens now and 82,600 before. T-CTX on this
  machine (`make check-ctx`, the unit stopped): 111,252 prompt tokens in 1,189 s, the
  answer at 32.9 tokens per second with drafts, a file of kept conversations of
  3.8 GB for that one conversation.
- **Reasoning is there for a request that asks for it since build 35fdcd9**
  ([D83](decisions.md#d83)), and the framework asks for it at `low` since 2026-12-16.
  Until then its requests carried `model`, `messages`, `stream`, `stream_options`,
  `tools`, `tool_choice` and `max_completion_tokens`, and its provider entry said
  `"reasoning": false`. It was decided to turn reasoning on after two measurements on
  this machine with build 08d994a (their scripts and files are not part of this
  repository). On 256 questions of one turn, graded by program, the answer without
  reasoning under a limit of 2,560 tokens was right in 80.9% and the answer with
  reasoning `low` in 90.6% (9.8 points, 95% interval 5.5 to 14.1, for 19% more tokens);
  `high` and `xhigh` gave 87.9% and 89.5% for 60% more tokens, so no more than `low`.
  On 56 tasks of two to eight tool calls 53 were solved without reasoning and 56 with
  `low`, with no wrong call in either run and 5% more tokens: that test is too easy for
  the model to tell the two apart (3 against 0, p 0.25).
  The setting is two values of `openclaw.json`, set with `openclaw config set` and taken
  without a restart of the gateway: `models.providers.q4asm.models[0].reasoning` is
  `true` and `agents.defaults.thinkingDefault` is `"low"` (the file as it was:
  `openclaw.json.bak-20261216-reasoning`). A turn of the framework in a state directory
  of its own carried `reasoning_effort` `low` after that. The entry of the llama.cpp
  server stays without reasoning.
  What it costs: the effort stands in the system line of the prompt, so a conversation
  the service kept from before shares only its first nine tokens with its next request
  and is processed again once, about nine minutes for one of 49,000 tokens; the tokens
  of the reasoning count against the 8,192 the framework allows an answer; and a client
  that does not send the reasoning back with the answer has that answer processed again
  in the next turn (175 tokens for an answer of 163 in the measurement of D83).
- **The replay measurements name their conversations.** The directory of `-L` keeps
  growing, and `tools/replay.py` takes the shortest ends of a conversation it finds: give
  it a list file (`prep` writes it, the other modes read it), or the runs no longer
  match the state file of `prep`.
- **One q4asm at a time.** Two do not fit the memory of node 0 next to the page cache of
  the model file, and both get slower. Stop the unit before `make check` and before every
  measurement (`systemctl --user stop q4asm`), start it again afterwards.
- **Do not drop the page cache.** Others use the machine; the model file is 36 GB of it.
- **The model file is not to be requantized or changed.** The lossy option `-q` works in
  memory only and is off.
- **Compare alternating runs only.** Other accounts' programs take a few percent of a
  core at any time, and the speed drifts by 2 to 3% over a night. Two builds are compared
  by running them in turn, four to six times each, plain (`-s 0`) and with drafts.
- **Find processes by exact name** (`pgrep -x q4asm`). A pattern search that matches the
  command line of the searching shell kills that shell.
- **Commit every step that passes `make check` and push it** (`main`, then this branch
  rebased onto it), without asking: decided on 2026-12-08.

## What was measured here

The numbers are owned by [plan.md](plan.md) and [decisions.md](decisions.md). The ones
that describe the machine itself:

| Measurement | Value | How |
|---|---|---|
| Memory read by 24 threads, 12 per node | 91.5 GB/s, three runs within 1% | `tools/membw.c`, no other q4asm running |
| The same while the q4asm service was loaded | 59 to 84 GB/s | the service's 11 GB compete for node 0 |
| One large Q8_0 product out of the caches | 83 to 85 GB/s | `q4asm bench-mv blk.0.attn_qkv_gate.weight 20` |
| The same product with the multiplies replaced by loads | 84.5 to 84.7 GB/s | a build made for the measurement |
| Weights read by one pass | 2.9 GB | timers of `gen`, megabytes per weight format |
| One pass, plain | about 47 ms (126 million cycles) | `q4asm -s 0 gen 300` on the essay prompt |
| A further token in the same pass | 47 million cycles before [D24](decisions.md#d24); the weights it reads alone (265 MB) are a third of that | `q4asm fwd -b N` on 48 tokens |
| The three benchmark requests through the service | generation 50.8-51.0, 30.1-31.4, 25.1-25.9 tokens/s; prompts 59-73 | `tests/bench_requests.py 8189 3`, 2026-12-08, build 307d189 |
| The Q8_0 kernel on weights in a cache, one thread | 6.3 to 6.4 cycles per block of 32 weights and activation | `q4asm -t 1 -b 8 bench-mv blk.0.ssm_beta_alpha.weight 200` |
| The 26 MB Q8_0 product with 1, 2, 3 and 4 activations | 280, 272, 279 and 303 million cycles for 300 products (a run per activation: 293, 312, 344) | `q4asm -b N bench-mv blk.0.attn_qkv_gate.weight 10` |
| Start of the server | about 5 s with the file in the page cache | copies 10.5 GB of weights |
| 48 threads against 24, batch of 32 | 13% slower | |
| 2 MB pages for the weights | 70% slower | all pages on one node |

Per-thread timing of a product of 2.2 MB with fixed shares (build with counters,
2026-12-08): all threads start 3,500 to 4,400 cycles after the main thread begins to set
the job up; they end, on average, 45 to 46 thousand cycles after it on both nodes; the
product is complete at 57 to 60 thousand. The bus alone needs 66.7 thousand cycles for
2.2 MB that are not in a cache.

## Constants chosen on this machine

Every one of these is in the source of both branches. They are listed here because their
values come from measurements on this server and would have to be found again on another.

| Constant | Value | Where | What it is, and what set it |
|---|---|---|---|
| processor map | 0-11, 12-23, then siblings +12 | `pin_self`, `src/thread.s` | the numbering above |
| default threads | 24 | `src/main.s` | one per core; 48 measured 13% slower |
| `SPIN` | 200,000 pauses | `src/thread.s` | how long a worker spins before it sleeps: longer than any gap between two products of a request |
| `STEAL_SPIN` | 3,000 pauses (about 13 microseconds) | `src/thread.s` | how long the main thread waits before it takes over fixed shares nobody started |
| `SHARE_SHIFT` | 3 (8 parts) | `src/thread.s` | parts of a fixed share; 4 and 16 measured, [D22](decisions.md#d22) |
| spacing of shared words | 128 bytes | `src/thread.s` | the pair of lines the adjacent-line prefetcher couples, [D22](decisions.md#d22) |
| `WARM_MAX` | 1 MB | `src/thread.s` | most an idle thread prefetches of the next product |
| `mv_static` | 4 MB | `src/blas.s` | below this a product gives fixed shares; 2 and 8 MB measured |
| `mv_small`, `mv_big` | 256 KB, 512 KB | `src/blas.s` | 1, 2 or 4 chunks per thread for products handed out in chunks, [D21](decisions.md#d21) |
| `node_split` | 144 of 256 | `src/blas.s` | rows of a matrix below 4 MB that node 0 takes: node 1 starts every small product about 10 thousand cycles behind |
| `AUX_HELPERS` | 2 (threads 1 and 2) | `src/thread.s` | cores of processor 0 that share the short calls per token with the main thread; with drafts one helper gave 2.4%, two 3.1%, [D24](decisions.md#d24) |
| `tok_par` thresholds | 2 to 3 tokens: helpers; 4 and more: all threads | `src/model.s` | a job for all threads costs more than three short calls take |
| `DJB_G` | 7 tokens | `src/model.s` | tokens a row of the delta-net state goes through before it is written: with the row, 8 slots of 512 bytes are the 4 KB period of L1 |
| `DJB_S` | 4 parts of a head | `src/model.s` | units of the batch job of the delta rule: 16 heads of a socket as 64 units for its 12 threads; against whole heads, drafted code in a screen of two rounds: 2 parts -2.2%, 4 and 8 parts -3.3%; 4 kept, [D43](decisions.md#d43) |
| `SIDE_MAX` | 1 token | `src/model.s` | largest batch whose feed-forward work the main thread does beside a product (`side_set`): 3 gained no more on plain decoding (1.9% against 1.7%) and made prompts 0.5% slower, [D44](decisions.md#d44) |
| `Q8M_G` | 4 activations | `src/qdot.s` | activations a Q8_0 row is multiplied with while it is read from memory; 2 and 3 measured, more no longer hide behind the wait for memory, [D24](decisions.md#d24) |
| `PF_D` | 1536 bytes | `src/qdot.s` | prefetch distance of the Q8_0 kernel across the 4 KB page boundary, [D20](decisions.md#d20) |
| `PF_K` | 768 bytes | `src/qdot.s` | the same for the Q4_K, Q5_K and Q6_K kernels; 1536 measured slightly slower with drafts, [D22](decisions.md#d22) |
| `ATT_CH` | 128 cells | `src/defs.inc` | cells per row of the attention score job |
| value slices gathered | 32 dimensions | `attn_v_job`, `src/model.s` | avoids the 1024-byte stride that maps to 32 of the 512 sets of L2 |
| `mtp_rows` | 65,536 | `src/model.s` | rows of the output layer the draft head computes; copied at load into a matrix of their own, 110 MB, split over the sockets ([D40](decisions.md#d40)) |
| `sp_depth`, `sp_chain`, `sp_min`, `sp_min2`, `sp_low`, `sp_hi` | 3, 0.90, 0.55, 0.45, 0.40, 0.80 | `src/gen.s` | drafts per round and the probabilities that gate them: a draft costs about 20 ms of arithmetic here, a saved pass 47 ms, [D13](decisions.md#d13), [D21](decisions.md#d21); the third draft only while at least 80% of first drafts were right lately, [D42](decisions.md#d42) |
| batch threshold for per-token work on the workers | 4 tokens | `tok_par`, `src/model.s` | below it the hand-out costs more than it saves, [D19](decisions.md#d19) |
| `N_SETS`, `N_CK` | 17, 16 | `src/model.s`, `src/gen.s` | state versions per batch and checkpoints kept, 66 MB each: about 2.2 GB |

Measured again on 2026-12-10 with the build of [D42](decisions.md#d42), three rounds of
plain decoding, decoding with the block of `-M` and the list of `-F`, and a prompt of about
2,900 tokens, the build in the tree run both first and last in every round (the first run
of a round is 0.4 to 1.3% slower by its place alone): `mv_static` 2 and 8 MB, `mv_big`
256 KB and 1 MB, `STEAL_SPIN` 1500 and 6000, `Q8M_G` 8, `AUX_HELPERS` 3, `ATT_CH` 64 and
256. None was faster by 0.7% on any of the three; `ATT_CH` 64 changes the bits of prompt
processing. The values above stay. The service's anonymous memory, the private weights
and the state, was 11.46 GiB on node 0 and 11.39 GiB on node 1 after a start, and
`numa_balancing` is 0, so the kernel does not move it later.

## Keeping this branch

The branch is `main` with one commit on top. After `main` moves:

```bash
git switch dl360p
```

```bash
git rebase main
```

```bash
git push --force-with-lease origin dl360p
```

What the commit holds: this file, `local.mk` (and its line removed from `.gitignore`), the
real paths in `deploy/q4asm.service`, and the notice at the top of the README.
