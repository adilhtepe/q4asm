# Decisions

Only decisions that were actually taken, with their trade-offs. Add an entry when a later
change would otherwise have to rediscover why.

<a id="d1"></a>**D1 - GNU as, Intel syntax, no libc (2026-12-07).** The owner asked for an
engine built from scratch in raw assembly. GNU as and ld were the assemblers already on the
machine. Cost: file access, memory, output and later threads are written on system calls
directly.

<a id="d2"></a>**D2 - Standalone program; production stays on llama.cpp (2026-12-07).**
Chosen by the owner over also moving the production server (HTTP API, chat template and tool
calls in assembly) and over replacing only the hot kernels inside llama.cpp. Cost: the
engine does not serve any client.

<a id="d3"></a>**D3 - Correctness first, then the speed of llama.cpp (2026-12-07).** Chosen
by the owner over "correctness only" and over "faster than llama.cpp". Consequence: the
dequantize-then-dot path in `linear_at` stays as the reference that faster kernels are
tested against; speed work starts after the forward pass matches. Measurements of llama.cpp
on this model show a memory-bandwidth bound, so there is no evidence that exceeding its
speed is reachable.

<a id="d4"></a>**D4 - Own local git repository (2026-12-07).** Chosen by the owner over
moving the code into the fork repository and over leaving it untracked. `build/` is
excluded. No remote. Created on 2026-12-07, branch `main`.
