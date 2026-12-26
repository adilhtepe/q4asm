# The Ryzen 9 7950X

The record of the machine the AVX-512 kernels were written and measured on (2026-12-26,
[D91](../decisions.md#d91)). It owns the numbers it quotes.

## The machine

| | |
|---|---|
| Processor | AMD Ryzen 9 7950X (Zen 4): 16 cores, 32 hardware threads, 64 MB L3 in two halves |
| Vector instructions | AVX2, FMA, F16C, AVX-512 (F, DQ, BW, VL, VNNI and others). No AVX-VNNI: `vpdpbusd` exists in the EVEX form only, so before D91 the program took the AVX2 kernels here |
| Memory | 62,368 MiB, one memory node |
| Use | A shared server: containers and other sessions run beside the engine. The load average was 7 to 11 during the measurements |

## What the program takes

`./q4asm env`: `processor: AVX2 and AVX-512 with VNNI`, `kernels: avx512 (zk_zen4.s,
kfile.inc)`, 16 threads. The expert stacks stay in the mapped file.

## Measured

Model: Unsloth's `Qwen4-35B-A3B-UD-Q4_K_XL`. Millions of time-stamp cycles, whole run;
the prompt is 512 random token ids, `-b 64 fwd`; three rounds, the middle one.

| | `Q4ASM_ISA=avx2` | `avx512` | |
|---|---|---|---|
| Prompt, 8 threads | 25,227 | 16,660 | 1.51 times as fast |
| Prompt, 16 threads | 14,635 | 10,228 | 1.43 times |
| of it the Q8_0 rows, 8 threads | 10,651 | 5,198 | 2.05 times |
| `-s 0 gen 60`, 8 threads (one round) | 18,794 | 18,691 | the same: the memory is the limit |

The first form of the Q8_0 kernel, on rows in the order of the file, needed 8,673 for the
rows and 20,135 for the prompt with 8 threads; storing eight blocks in turn gave the rest.

## Checks

On this machine, 2026-12-26: T-PLACE (list renewed), T-ARGS, T-GGUF, T-LIST, T-DEQUANT,
T-EXP, T-MATH, T-LINEAR, T-LORA, T-KFILE, T-TOKFILE, T-IO, T-ABS, T-MAKE, T-MACENV, T-ISA with the
model (the logits of 48 tokens the same with avx, avx2 and avx512), T-CHAT, T-BATCH, T-TWO,
T-SPEC and T-SRV pass.
Not run: the
checks against llama.cpp (T-TOK, T-FWD), which is not installed here, T-MACHO
(`llvm-objdump` is missing), and T-MACEMU as a whole; T-AGAIN skipped itself (no
file with a draft block).
