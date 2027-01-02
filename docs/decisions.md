# Decisions

Only decisions that were actually taken, with their trade-offs. Add an entry when a later
change would otherwise have to rediscover why.

<a id="d1"></a>**D1 - GNU as, Intel syntax, no libc (2026-12-07).** The request was an engine built from scratch in raw assembly. GNU as and ld were the assemblers already on the
machine. Cost: file access, memory, output and later threads are written on system calls
directly.

<a id="d2"></a>**D2 - Standalone program; production stays on llama.cpp (2026-12-07).**
Chosen over also moving the production server (HTTP API, chat template and tool
calls in assembly) and over replacing only the hot kernels inside llama.cpp. Cost: the
engine does not serve any client.

<a id="d3"></a>**D3 - Correctness first, then the speed of llama.cpp (2026-12-07).** Chosen over "correctness only" and over "faster than llama.cpp". Consequence: the
dequantize-then-dot path in `linear_at` stays as the reference that faster kernels are
tested against; speed work starts after the forward pass matches. Measurements of llama.cpp
on this model show a memory-bandwidth bound, so there is no evidence that exceeding its
speed is reachable.

<a id="d4"></a>**D4 - Own local git repository (2026-12-07).** Chosen over
moving the code into the fork repository and over leaving it untracked. `build/` is
excluded. No remote. Created on 2026-12-07, branch `main`.

<a id="d5"></a>**D5 - Forward pass follows llama.cpp where the mathematics leaves a choice
(2026-12-07, M4).** K, V and the query of the full-attention blocks are rounded to half
precision, because llama.cpp keeps its caches in F16 (SPEC.md section 11). The top-8 router
choice takes the lowest index on equal probabilities. Contexts are limited to 2048 tokens:
below 2051 tokens the block-sparse selection equals dense causal attention (SPEC.md 9.3), so
the indexer is not computed and its keys are not stored. Longer contexts stop with an error
until the indexer is implemented. Tokens are processed one at a time; a batch is a loop.

<a id="d6"></a>**D6 - What "matches llama.cpp" can mean with float matrix products
(2026-12-07, M4, measured).** llama.cpp quantizes activations before integer dot products;
q4asm's reference path multiplies in f32. Measured on token 760: llama.cpp differs from
itself by 4.3% in the logits (relative L2) and picks different experts in 2 of 40 blocks
between its one-token and its five-token run at the same position; q4asm differs from
llama.cpp by 2.6%. The router's 8th and 9th probabilities are often within 1-2%, so this
noise changes the expert choice in about one block in ten, and later blocks then diverge.
Consequence for M6: the same tokens as llama.cpp on every prompt need llama.cpp's own
arithmetic (activation quantization to Q8_K / Q8_0 and integer dot products), which is also
the fast kernel of M7. Until then, equality is tested with the experts forced to llama.cpp's
choice (`q4asm fwd-route`, a test hook).

<a id="d7"></a>**D7 - Goal widened (2026-12-07).** Entirely in assembly, written
for this model and this server, fast above all, with an endpoint OpenClaw can connect to,
ideally without loss of quality. The reference points: production llama.cpp gives
more than 20 tokens per second here; the wish is to approach or pass 40. This replaces the
"standalone tool, correctness first" scope of [D2](#d2) and [D3](#d3); the production
server itself still stays untouched until it is switched over.

<a id="d8"></a>**D8 - Arithmetic of the products (2026-12-07).** Activations are quantized
to int8 per product (one scale per 32 values for Q8_0 weights, per 256 for the K-quants)
and multiplied in integers, as llama.cpp does; this is the quality of production, and it is
what makes the kernels fast. The f32 path (dequantize, then dot) remains for tensor types
without an integer kernel. Weights are copied at start into private memory: each matrix
half on the NUMA node whose threads read it, Q8_0 rows rearranged (scales first, then
values; type id `GT_Q8R`). The copy is lossless.

<a id="d9"></a>**D9 - Threads and jobs (2026-12-07).** Raw `clone` threads pinned to the
cores of this server (topology fixed in `thread.s`). A product is one "row job": rows are
split per NUMA node, threads take chunks of their own node first and then help the other
node, and the job is complete when all rows are done, not when all threads have reported;
a core that the system gives to another process does not stall the job. Element-wise work
that follows a product (sigmoid, the causal conv) runs inside the job as a post-op.

<a id="d10"></a>**D10 - Batches and versioned state (2026-12-07).** The forward pass takes a
batch of up to 8 consecutive tokens; every product reads its weights once for the batch.
Token t reads state set t and writes set t + 1 (conv windows, delta-net state, PLE
history), and K/V and indexer keys are written by absolute position, so accepting only the
first n tokens of a batch is a pointer swap. This is the base for prompt processing and
for speculative decoding.

<a id="d11"></a>**D11 - What the engine implements of the chat protocol (2026-12-07,
revised the same day after the second review).** The chat template of the model is
written out in `chat.s` with thinking off ("Reasoning effort is set to off."), as
production runs it; T-CHAT compares it with the template in the model file. Like the
template it writes tool definitions and non-text values as JSON in the spelling of
llama.cpp's `tojson` (strings decoded and written again, one blank after `,` and `:`),
takes `reasoning_content` or `reasoning`, and puts a run of tool results into the order of
the calls they answer, because a result carries no label. Special tokens are recognized
only where the template puts them, never inside message text (llama.cpp's server does
recognize them there; the template's own note says the model's encoder does not). Image,
audio and video parts are left out. Known differences from the template: numbers are
copied as the client wrote them (`1e3` stays `1e3`); roles, part types and tool-call ids
are compared as written, without decoding escapes; more than 64 tool results in a row
are ordered in groups of 64, and with more than 256 calls in one message the results stay
as sent.

Tool calls of the model (`<tool_call><function=..><parameter=..>`) become OpenAI
`tool_calls`. A parameter value is sent as JSON when it is one valid JSON value of a type
the tool's schema allows for that parameter (`type` as a name or a list of names, else
the types of the `enum` values or of `const`; a parameter with none of these, with
`anyOf`, or not in the schema allows every type), and as a string otherwise; when the
schema allows no string, any valid JSON value is sent as JSON. This follows the parser
llama.cpp uses for this template (`common/parsers/qwen3-coder.cpp`: JSON alternatives of
the declared types first, then the text). The difference that remains: llama.cpp also
constrains the sampler with a grammar built from the tool list, so its tool calls cannot
name an unknown tool or parameter; q4asm sampled freely and read what the model wrote,
until [D37](#d37).

One request at a time; the token sequence of the last request is kept and a new prompt
that starts with it only processes the rest.

<a id="d12"></a>**D12 - Measured limit of lossless speed (2026-12-07).** One token reads
about 3.0 GB of weights (Q8_0 tensors 1.8 GB, experts 0.6 GB, output layer 0.4 GB). The
kernels read 55-75 GB/s on 24 cores; 12 cores give nearly the same, and all eight memory
channels are populated, so the memory bus is the limit: about 25 tokens per second if the
arithmetic were free. Beyond that the weights read per token must shrink (several tokens
per pass through speculative decoding, a cheaper output layer) or the Q8_0 tensors must be
stored with fewer bits, which is lossy and needs a decision of its own.
Measured again 2026-12-07 with a program that only reads memory (24 threads pinned as the
engine pins them, each over its own 768 MB): 59-84 GB/s in four runs, so at most 20-28
passes of 3 GB a second if the arithmetic cost nothing; the engine makes 20. New text
therefore stays near 22-26 tokens/s with speculative decoding, and about 40 is reached
only where several tokens are verified in one pass ([D17](#d17)).
Measured a third time 2026-12-08 with no other q4asm process running (the runs above
shared the machine with the q4asm service): the reading program gets 91.5 GB/s, three
runs within 1%, so 31 passes a second is the bound; the kernels reach 75-81 GB/s on one
large tensor out of the caches (`q4asm bench-mv`), and a pass of the model runs at
about 70 GB/s because its 570 products are small: the times fit 5.3 microseconds per
product plus 1 MB per 80 GB/s. See [D20](#d20) for what was tried against that.

<a id="d13"></a>**D13 - Speculative decoding with the MTP block (2026-12-07).** After each
pass the MTP block (block 40) drafts the next token; the following pass verifies it
together with the real token, and a correct draft is a token that cost no pass of its own.
The output is exactly that of plain decoding (checked: greedy ids identical, and sampled
text with a fixed seed identical), because a batch computes each position with the same
arithmetic as a single pass. Choices: the draft head computes only the first 65536 rows
of the output layer (low ids are the frequent tokens; a miss costs speed only); with a
positive temperature the draft is drawn with the random number the target will use at that
position; a second draft is chained only on a run of accepted drafts and when the first
is at least 0.99 probable (since [D21](#d21): 0.90, and the second draft itself at least
0.45); a first draft below 0.55 is dropped; when the running
acceptance falls below 0.40 drafting pauses for 24 tokens. Measured: 67-87% of drafts
accepted; generation 21-26 tokens/s against 20 plain. Deeper chains were slower on prose.
The MTP cache holds, at every position, the pair (hidden state of the position before,
token), as llama.cpp's driver builds it.

<a id="d14"></a>**D14 - Fewer bits for the Q8_0 tensors: measured, not adopted
(2026-12-07).** Option `-q 6|5|4` stores them with 6, 5 or 4 bits in memory. Time per
token fell by only 4%, 9% and 16%: the other weights and the arithmetic take over. Its
effect on quality was not measured, the gain does not justify a loss, and the option is
off by default. Together with [D12](#d12): on this server the engine reaches about 20
tokens/s plain and 21-26 with speculative decoding without changing the output; the goal of 40 is out of reach for this model here without giving up quality.
Measured 2026-12-08 on the build of [D20](#d20), quality on the 2600-token text of T-PPL
(perplexity of positions 0-1000, 1000-2051, 2051-2599; share of positions with the same
most likely token as llama.cpp with batches of 8), speed as the time inside jobs of 300
greedy tokens of new text, plain and with drafts, against the lossless engine:

| Stored bits | Perplexity | Same top token | Time, plain | Time, with drafts |
|---|---|---|---|---|
| 8 (lossless) | 4.468, 2.823, 1.560 | 95.1% | 100% | 100% |
| 6 | 4.477, 2.902, 1.582 | 92.9% | 96% | 109% |
| 5 | 4.453, 3.004, 1.616 | 89.6% | 90% | 105% |
| 4 | 4.865, 3.191, 1.620 | 86.8% | 82% | 89% |

(llama.cpp's own two runs agree with each other at 95.8%.) So the option buys at most
11% with drafts, at 4 bits, for a perplexity 4 to 13% higher and a different most likely
token at one position in eight; with 6 or 5 bits generation with drafts is slower than
lossless. It stays off, and it is no way to the goal of 40 tokens/s. A defect seen in
these runs: with `-q` the section timers of the timer line are wrong (the totals of some
sections are far too large); the per-type lines and `in-jobs` are consistent.

<a id="d15"></a>**D15 - Limits of a request and what a bad one gets (2026-12-07).** A
request is at most 16 MiB and its rendered prompt at most 4 MiB of text and 98302 tokens;
beyond that the answer is 413 or 400, before the model runs. The buffers are sized so
that no request inside these limits can write past them (sizes and the reasoning: head of
`chat.s`). A body that is not one valid JSON object (checked by `js_valid` before anything
reads it) or has no `messages` array gets 400, a POST without `Content-Length` 411. The byte 0xff, which marks special tokens inside the
rendered prompt, is dropped from all request text, so text cannot forge a token. A client
that closes its connection ends its request at the next batch of the prompt or the next
token; a send that makes no progress for 30 s does the same. The server listens on
127.0.0.1 only and is not hardened beyond this: one slow client still occupies it
(30 s per read; no longer since [D190](#d190)).

<a id="d16"></a>**D16 - Raw indexer keys in a ring of 32 (2026-12-07).** The raw keys of
the pool that is still open were kept in 4 slots by position. A draft that is verified
and then rejected writes the slot of its position, which was the slot of a committed key
of the open pool, so the pooled key came out wrong beyond 2051 tokens (second review,
M1). With 32 slots a draft can only overwrite a key at least 17 positions behind the last
committed one (a batch is the token and at most 15 drafts), whose pool is complete.
T-SPEC compares the pooled keys of runs with and without drafts.

<a id="d17"></a>**D17 - Copy drafts (2026-12-07).** Much of what an agent writes is text
that is already in its context: the old lines of an edit, a file written again with one
change, a quoted tool result. When the last four tokens occurred before in the sequence
and the MTP block's draft agrees with the token that followed them there, the next 4
tokens from there are verified in one batch; while every draft of a round is accepted the
copy goes on with 9 and then 15 drafts a round. As with the MTP drafts the target's own
sample decides, so the output does not change (T-SPEC). State sets for 16 versions make a
batch of that size acceptable in part. Measured on a request to write a 430-token file
again with one name changed: 44.7 tokens/s (with [D18](#d18) and [D19](#d19)) against
about 26 on new code; text that is new is not affected. The limit is the arithmetic of the
further tokens of a batch, about 20 ms each.

<a id="d18"></a>**D18 - K-quant kernels for several activations (2026-12-07).** In a batch
the output layer and the experts shared by several tokens are multiplied with several
activations. The kernels `kern_q4k_m`, `kern_q5k_m`, `kern_q6k_m` unpack each block of 256
weights once and run the integer dot product per activation, in the order of the single
kernels, so the logits are the same bit for bit (compared on batches of 5 and 32, and
T-BATCH). A batch of 32 with the output layer takes 11% less time; prompts are processed
at 54 tokens/s instead of 49. Segments with more than 32 activations (they occur in the
MTP block) keep the single kernels.

<a id="d19"></a>**D19 - Per-token work of a batch on the worker threads (2026-12-08).** Between
the products every token needs work of its own: norms, the router's softmax and choice,
SiLU of the expert outputs, quantizing activations, the hyper-connection mix and combine.
It ran on the main thread, token after token, and took 27% of the time of a batch of 32
(per-section timers, `in jobs` line of the timer output). A body written between
`TPAR_BEGIN` and `TPAR_END` (`model.s`) now runs once per token on the worker threads
when the batch has at least 4 tokens (with 3 the hand-out costs more than it saves). The
bodies of the hyper-connection and feed-forward halves are converted; those of the two
attention halves are not. Same logits bit for bit (T-BATCH, and compared with the build
before). A batch of 32 takes 18% less time, one of 16 8%; prompts 65 tokens/s instead of
54, a file written again 44.7 tokens/s instead of 39.6. Batches of the token and one or two
MTP drafts are below the threshold, so new text gains nothing from this.

<a id="d20"></a>**D20 - Attention over a long context, and what did not help (2026-12-08).**
Profiles (`perf`, all threads) of generation after a 3900-token prompt showed 28% of the
time in the attention half of the ten attention blocks, most of it outside the products.
Changed, every result bit for bit as before (the state checksum of `gen` after 1 and
after 301 tokens of that prompt is unchanged):
- `softmax` computes its exponentials eight at a time with `vexp8`, which does for each
  value what `expf` does; the sum stays in index order.
- The attention of a token ran as 16 jobs, one per head, each reading the K and V of
  every cell it attends to. The heads are two groups of 8 that share K and V, so 8
  threads fetched the same megabyte. Now three row jobs (`attn_score_job`,
  `attn_soft_job`, `attn_v_job` in `model.s`): the scores by chunks of 128 cells, the K
  of a cell converted to f32 once for its 8 heads; the softmax per head; the weighted sum
  of V by slices of 32 dimensions, each thread first gathering its slice of every cell
  into one block. The gathering matters: in the cache the slices lie 1024 bytes apart,
  which maps them to 32 of the 512 sets of the second-level cache, and 8 passes in place
  fetched every cell 8 times.
- The indexer's choice of the 512 best pools counted in two tables of 65536 entries per
  token and block; it now takes one byte of the score per pass (four tables of 256).
- The Q8_0 kernel asks for the weights 1536 bytes ahead (`PF_D`): the hardware stream
  stops at every 4 KiB page. Worth 2-3% on a tensor out of the caches.

Measured on the 3874-token prompt and 300 greedy tokens after it (cycles of the forward
passes): the prompt 14% faster (58 to 66 tokens/s), generation 14% faster (19.8 to 22.6
tokens/s). After a short prompt generation gained 7% (24.8 to 26.5 tokens/s on the essay
prompt of the timer runs).

Tried and not adopted, each measured on the same runs:
- 2 MiB pages for the weights (`MADV_HUGEPAGE`): the reading program is not faster with
  them, and the kernel takes them from whichever node has free 2 MiB blocks, so all
  weights landed on one node and a pass took 70% longer. Binding each copying thread to
  its node did not help: the expert matrices are smaller than 2 MiB and their two halves
  belong to different nodes.
- Eight chunks a thread for the largest products, a count of finished rows per node
  instead of one shared count, no stealing between the nodes: within 0.5% of the build
  without them. The main thread waits about 10% of the time for the last thread of a
  product; the threads start within 2 microseconds of each other and end, on average,
  together, so this is the spread of the last chunk, not a late start.
- Asking for the K and V cells ahead of time (prefetch): no change; the cost was the
  cache conflict described above, not the latency of memory.

What this leaves for new text: a plain pass costs about 47 ms after a short prompt; the
bound of the memory bus for its 2.9 GB is 31 ms. A round of speculative decoding is one
pass, on average one draft position (0.6 GB of experts) and the MTP block, and yields
about 1.7 tokens; at the bound of the bus, with the arithmetic costing nothing, that is
about 41 ms, 41 tokens/s. The engine runs at about two thirds of that bound (26.5
tokens/s), the kernels alone on one large tensor at 82-88% of it. So the goal of 40 tokens/s on new text is the theoretical ceiling of this server for these weights, not a
reachable speed; beyond the few percent listed under Next in [plan.md](plan.md), more
needs fewer bytes per token, that is, other weights.

<a id="d21"></a>**D21 - Second round of small measures (2026-12-08, it was decided to go on with them).** Adopted: four chunks a thread already for products from 512 KB (two from
256 KB; before: from 8 MB and 2 MB). The wait of the main thread for the last chunk falls
by 12%, generation with drafts gains 1% (two alternating runs), plain passes are
unchanged. And products of the same input run as one job (`prod_multi` in `model.s`): the
router with the gate of the shared expert, up with gate of the shared expert, q with k
and v, the two indexer projections. That is about 100 of the 570 jobs of a pass less;
plain passes and generation with drafts gain 1.1-1.5%, after a short prompt and after a
long one, with the state checksums unchanged. Measured and not adopted:
- Fewer rows for the draft head of the MTP block (32768, 16384 instead of 65536): 2-4%
  slower on English prose, no clear change on Turkish and on code.
- 48.8% instead of half of the rows of every matrix for node 0, whose threads need 5%
  longer for the same rows: no change.
- Multiplying f32 rows where they lie instead of copying them first: 2% on the router
  product alone, nothing overall.
- The lossy option, see [D14](#d14).
- Draft thresholds, first sweep (300 greedy tokens each of an essay, of Turkish prose and
  of code, alternating runs): a second draft after a first of probability 0.90 instead of
  0.99 makes code 3% faster and Turkish 1% slower, the essay the same; a first draft from
  0.45 instead of 0.55, three drafts instead of two, or both: no gain or slower.
  Acceptance of the drafts in these runs: essay 81%, Turkish 59%, code 87%.

Third round, the four items that were asked to be tried (2026-12-08):
- Adopted, the rule for the second draft: it is made after a first draft of probability
  0.90 (before: 0.99) and kept only if its own probability is at least 0.45 (`sp_chain`,
  `sp_min2` in `gen.s`; before, a second draft was always kept). Against the old rule,
  baseline measured six times: code 4.3% faster, the essay 0.7%, Turkish unchanged
  (`gen` on raw prompts). Through the chat endpoint, the two builds alternating twice
  (`tests/bench_requests.py`): 46.2 to 46.6, 26.8 to 27.1 and 22.0 to 22.2 tokens/s,
  about 1% each. A floor of 0.60 to 0.90 costs Turkish 2%, because drafts of that
  probability are often right there; three drafts instead of two change nothing. (The
  numbers of the endpoint drift by 2-3% over a night on this server; only runs that
  alternate compare.)
- Not adopted, a kernel per segment so that tensors of different types share a job
  (router, shared expert; q, k, v, indexer; q-k-v-z with beta-alpha): correct, 80 jobs a
  pass less, but the larger bookkeeping per segment costs as much as the jobs save in
  generation (within 0.5%) and makes a long prompt 4% slower.
- Not adopted, a Q8_0 kernel for several activations: the single kernel spends 5.5
  operations per 16 weights (load, sign, absolute value, two multiply-adds); sharing the
  absolute values between activations saves none of them once the load of the stored
  values is counted, and widening to 16 bits costs 6. Not written.
- Not adopted, the divisions of the activation quantizer eight at a time: same values,
  no measurable change (the quantizer is 2.3% of the main thread's time).
- Found on the way: a `.lcomm` symbol ignores a `.balign` before it, so the words of the
  thread pool (job sequence, both claims, the count of finished rows) lie on one cache
  line, not on one each as `thread.s` reads. Putting each on its own line makes
  generation no faster and tiny products slower (a thread then fetches three lines
  instead of one), so the layout stays; but the speed of small products depends on such
  placement: one more 8-byte variable in `blas.s` made a 1 MB product 3.5 times slower.

<a id="d22"></a>**D22 - What idle threads and the layout of shared words are worth
(2026-12-08, ideas without a measurement behind them, which were asked to be tried).**
- The words of the thread pool by pairs of cache lines. The processor fetches the other
  line of a 128-byte pair along with a line it reads. With the words a job is described
  by (read by all threads) and the words the threads write (job sequence, claims, count of
  finished rows) in one pair, a product of 1 MB takes 2.5 to 3 times as long (measured at
  14 places inside a page: every place that put the two lines into one pair was slow).
  The old layout avoided that by accident. Now every word the threads write has a pair of
  its own (`thread.s`): a 1 MB product 30% faster than with the old layout, a 2 MB one
  5%, generation about 1%. (The attempt of [D21](#d21) to give each word a line of its own
  had put them into pairs with each other, which is why it gained nothing.)
- Idle threads fetch what the next product will read. The main thread works alone
  between two products for about 8% of a pass, and the last chunks of a product end
  apart; in both the memory bus is idle. A thread without work now prefetches (`worker`
  in `thread.s`): the first tensor of the next product, which `mv_run` notes per product
  of a pass and announces one product ahead, the products coming in the same order every
  pass; and the up, gate and down matrices of the experts the first token chose, which
  the feed-forward half announces as a list as soon as the choice is made. Only
  prefetches: no result depends on them (state checksums unchanged).
- Measured, four builds alternating, four runs each, cycles of 300 greedy tokens of new
  text, plain and with drafts (another job occupied one core during these runs, so the
  spread is 2-3%): build of [D21](#d21) 41154 and 30567; the pairs 40796 and 30065; with
  the idle fetches of dense products 40030 and 29324; with those of the experts too 39604
  and 29456. Together 3.8% and 3.6%.
- Not adopted: starting each thread's fetch at the chunk it is likely to take first
  instead of at an even share (the same); announcing the first products of the next pass
  when a pass ends (the same).
- A fixed share of the rows for products below 4 MB. With the pairs in place a 1 MB
  product still spent 45% of all threads' time in the loop that takes chunks from the two
  claim words. Below 4 MB (`mv_static`) every thread now takes the k-th of the t shares
  of its node with one compare-and-swap on a word of its own (`share_try` in `thread.s`);
  if the product is not done about 13 microseconds after the main thread finished its
  share, the main thread takes the shares nobody took, so a thread that the system holds
  back still does not hold the product back longer than its own share. A 1 MB product
  43% faster; against the build with the idle fetches, alternating four times: plain
  passes 1.8% faster, generation with drafts 0.7% (thresholds of 2 and 8 MB: less). A
  thread that arrives late for its job must not take a share of the job that runs by
  then; the first version did and stopped generation, which is what the check of the job
  sequence after the swap is for.
- Not adopted: one report of finished rows per thread instead of one per chunk (the
  same, also with the pairs).
- Not adopted: helper threads on the second hardware thread of every core that do
  nothing but these fetches, so that the bus would carry the next product while the
  threads compute. Generation with drafts took 52% longer, and still did when the helpers
  were told to keep off the bus while a product runs: 24 more threads that watch the
  job sequence cost more than any fetch gains.
- Idle fetches aligned with the fixed shares. Per-thread timing of the products with
  fixed shares (a build with counters, 300 greedy tokens) showed the threads of a node
  ending in the order of their index, 31 to 49 thousand cycles after the start on node 0
  and 39 to 56 thousand on node 1: every idle thread began its fetch in the first quarter
  of the tensor, so only the first threads found their share in their cache. A thread now
  asks for its own share of all segments of the next product (up to four, noted per
  product by `mv_run`), and the workers of node 0 then for a piece of the main thread's
  share, which has no time to fetch its own. After it: 40 to 43 thousand on node 0, 49 to
  51 thousand on node 1.
- An uneven split of the matrices below 4 MB: 144 of 256 rows to node 0 (`node_split`;
  `model_localize` places them so, `t_split` holds the rows per tensor). The threads of
  node 1 ended every small product about 10 thousand cycles after those of node 0: they
  fetch the activation, and write results into lines, that live on the other processor.
  With the split both nodes end at 45 to 46 thousand.
- Fixed shares in eight parts (`share_sub`, `share_run`): a thread that is done with its
  share takes parts of the other threads of its node, and the parts done are counted in a
  word of the share (the line of its owner), no longer in the one count of rows that all
  threads added to at the end of every product. A product ends on average 59.3 thousand
  cycles after its start with 4 parts, 57.5 with 8, 60.3 with 16 (62 before).
- The three together, alternating with the build before them, six runs each, cycles of
  300 greedy tokens: plain 39023 to 38950 (0.2%), with drafts 28976 to 28680 (1.0%); the
  first two alone 38887 and 28833. State checksums unchanged, `make check` passes.
- What the counters showed besides, and why little is left in this direction. Products of
  2.2 MB take 64 to 80 thousand cycles; the bus needs 66.7 thousand for 2.2 MB at 91.5
  GB/s, so the small products are at the bound as well, and a faster hand-out cannot gain
  more than the spread of their ends. The Q8_0 kernel with its multiplies replaced by
  plain loads runs a 26 MB product (`bench-mv` on `attn_qkv_gate`) at 84.7 and 84.5 GB/s,
  the real kernel at 83.0 and 84.7: the arithmetic costs nothing. Of the 11% of a pass
  in which the main thread works alone, quantizing activations is 3.3% and the norms
  2.2%; called a second time on the same data the first runs 1.8 times and the second
  about 3 times as fast, so about half of that time is the main thread fetching its own
  workspace again after a product has pushed it out of the caches. The rest: SiLU of the
  expert outputs with their quantizing 1.8%, the last step of the mixers 1%, the weighted sum of the expert
  outputs 0.8%, the router's choice and the combine steps 0.4% each. Idle threads ask
  for about 400 MB per pass, 14% of what a pass reads.
- The K kernels ask for their weights ahead, as the Q8_0 kernel does since [D20](#d20)
  (`PF_K`, 768 bytes, in `kern_q4k`, `kern_q5k`, `kern_q6k` and their versions for
  several activations): experts and output layer are 30% of a pass and had no such
  request. Alternating with the build before, six runs each: plain 38983 to 38492 (1.3%),
  with drafts 28874 to 28389 (1.7%); with 1536 bytes 38512 and 28556. One product alone
  (`bench-mv output.weight`) does not show it: its runs spread from 66 to 77 GB/s with
  either build.
- The new delta-net state of the last token of a batch is written past the caches
  (`vmovntps` in `delta_job`, then `sfence`). The state is 2 MB per linear-attention
  block; written the usual way every line is read from memory first, although nothing of
  it is used, and the next pass reads the state from memory either way. Earlier tokens
  of a batch keep ordinary writes, because the next token of the batch reads their state
  from the cache of the same thread. Alternating, six runs each: plain 38805 to 38356
  (1.2%), with drafts 28331 to 28278 (0.2%, the batches of drafts gain only on their
  last token). State checksums unchanged by both.
- Two small ones against the main thread's work alone. SiLU of the experts' gate outputs
  moved into the product that computes them, as its post-operation (`post_gate_silu`),
  so the main thread only multiplies gate and up outputs (`vec_mul`). And while the main
  thread waits for the other threads at the end of a product, it asks for the part of
  its own workspace it reads next (`MWARM`, `mw_ptr`): the products push it out of the
  caches. Together, alternating, six runs each: plain 38029 to 37725 (0.8%), with drafts
  28178 to 28014 (0.6%).
- Tried once more and dropped: the words of the pool laid out by which thread reads them
  together (0.1 to 0.2%, inside the spread).

<a id="d23"></a>**D23 - Published on GitHub (2026-12-08, on request).** The repository is `github.com/adilhtepe/q4asm`, public since the same day,
after a check of every file version in its history for things that do not belong in
public (found and removed: one path of a private notes file in the first performance
review; the commits carry the account's GitHub no-reply address). This replaces the "no remote" of [D4](#d4). At first a push needed an approval each time; the same evening it was decided not to wait for one: a step that passes
`make check` is committed and pushed. The repository is in English. Attribution of AI work reads "Claude Code"
only, without model names: the trailers of the commits made before the first push were
rewritten to say so, which changed their hashes (nothing referred to them). Added for
readers: a README and the overviews `architecture.md`, `model.md`, `hardware.md`,
`performance.md` and `testing.md` with figures drawn by `tools/figures.py`; they explain
and link, and the numbers stay owned by this file and [plan.md](plan.md). The systemd unit
became a template without the paths of the development server.

<a id="d24"></a>**D24 - What a drafted position costs, and two measures against it
(2026-12-08).** Speculative decoding pays when a position added to a pass costs much less
than a pass. Measured with `fwd -b N` on 48 tokens: a pass of one token takes 126.3 million
cycles, and every further token of the pass adds about 47, which is 37% of a pass. The
weights the extra token reads alone (its own experts, 265 MB) explain a third of that at
bus speed. By section: feed-forward 19.3, linear attention 16.2 (of which the state of the
delta rule 6 to 10 and the second activation in the Q8_0 kernel about 5), mixers 6.3; of
the 47, 11.5 are the main thread working alone.

- Helper threads (`pool_pair` in `thread.s`). The work per token between two products
  ([D19](decisions.md#d19)) ran on the main thread for batches below four tokens, because
  a job for all threads costs more than three short calls take; that was measured again
  and still holds (the row job for two and three tokens: no gain). Now the main thread
  shares these calls with threads 1 and 2, the next cores of its processor, through a
  mailbox only they read: a count of hand-outs, the routine and the number of calls in
  one line, the claim word and the count of finished calls in another, and a word per
  helper for the last hand-out it has seen. A call is claimed with one compare-and-swap
  that carries the hand-out's number, so a late helper cannot take a call of the next
  hand-out. The helpers look at the mailbox in their spin loop and between two fetches;
  if they sleep or are inside a product, the main thread makes all calls itself.
  Alternating, six runs each, cycles of 300 greedy tokens with drafts: no helper 28394,
  one 27720 (2.4%), two 27519 (3.1%).
- The delta rule once per pass (`delta_job_b` in `model.s`). The state of a
  linear-attention block is 32 heads of 128 rows of 128 values, 2 MB, in 30 blocks. Each
  token of a batch walked all of it: read the set of the token before, write its own. Now
  one job takes each row through all tokens of the batch while the row is in the
  first-level cache, and writes every version that is kept past the caches to its set.
  The arithmetic and its order are those of `delta_job`, which stays for passes of one
  token and for dumps. Tokens are taken seven at a time; their queries, keys and values
  are copied to the stack, because the same field of several workspaces falls into the
  same cache sets, and seven slots of 512 bytes with the row fill 4 KB without any of
  them lying 4 KB from the row. Batches of more than 16 tokens keep only the version at
  the end of every seven. The parts of the block before and after the rule (decay and
  write strength, the norms, the output gate) run through `tok_par`. Alternating, six
  runs each, with drafts: 27107 before, 26824 with the job, 26640 with the parts around it
  on the helpers (1.7%). A prompt of 3874 tokens: 154688, 147070 and 144060 (6.9%).
- All of this section and the two small measures at the end of [D22](#d22) in one
  series, alternating with the build before them, six runs each: with drafts 28178 to
  26625 (5.5%); plain 38029 to 37880 (plain passes take none of the new paths; the
  post-operation and the fetch of the main thread gave 0.8%, and the last build had three
  runs at 37.5 to 37.6 thousand and three at 38.1 to 38.2). The 3874-token prompt 153947 to
  144060 (6.4%), with 300 tokens after it 186396 to 176236 (5.5%). State checksums of all
  runs unchanged; `make check` passes. Through the server (`tests/bench_requests.py`,
  three runs): generation 49.6-49.9, 30.1-30.5 and 25.2-25.3 tokens/s, prompts 60-73
  (before: 48.3-48.9, 28.9-29.2 and 24.2-24.3).
- After these steps a further token of a pass costs (`fwd -b N` on 48 tokens, millions of
  cycles): in a pass of two tokens 41 (49 before), of three 42 each (62), of four 48 each
  (50), of eight 50 (53). The thresholds of the drafts ([D13](#d13)) were tried against the
  new costs, six settings on English prose, code and Turkish prose: runs with the same
  drafts spread by 2.5%, and more drafts gained 1.4% on Turkish (13 of 30 more accepted)
  and lost 1.1% on English (3 of 17); not changed.
- The Q8_0 kernel for several activations (`kern_q8r_m` in `qdot.s`). The Q8_0 tensors
  are 60% of the weights a pass reads, and the K kernels had a version for several
  activations since [D18](#d18) while a Q8_0 row job ran `kern_q8r` once per activation
  over the rows of its thread: the first run waits for memory, the others read the rows
  again from a cache and are pure arithmetic on top. `bench-mv` takes `-b N` now (N
  activations). The 26 MB product `attn_qkv_gate`, 24 threads, millions of cycles for 300
  products: one activation 280; a run per activation 293, 312, 344, 559, 1033 and 1982
  with 2, 3, 4, 8, 16 and 32; every step of 256 weights for each activation in turn
  272, 279, 303, 586, 1138 and 2812. So the arithmetic of up to three more activations
  hides behind the wait for memory, and beyond that the activations no longer stay in the
  first-level cache with the row. `mv_rows` therefore gives the first four activations
  (`Q8M_G`; 2 and 3 measured) to `kern_q8r_m` and the others a run each. Per activation
  the instructions and their order are those of `kern_q8r`. Passes of `fwd -b N`: three
  tokens 3.2% faster, four 5.7%, eight 4.3%, sixteen the same. Alternating, six runs each,
  300 greedy tokens with drafts: 26560 to 26023 (2.0%); plain 37800 and 37607 (a path
  plain passes do not take). The 3874-token prompt with 300 tokens after it: 178057 to
  176230. State checksums unchanged; `make check` passes. Through the server, three runs:
  generation 50.8-51.0, 30.1-31.4 and 25.1-25.9 tokens/s, prompts 59-73.
- What bounds the Q8_0 kernel when the weights are in a cache, measured on one thread
  with a 139 KB tensor and eight activations: 6.3 to 6.4 cycles per block of 32 weights
  and activation. Builds made for the measurement, with wrong results: without `vpmaddwd`
  4.8, without both multiplies 5.8, with the other operations moved to instructions that
  only port 5 takes 6.9. The kernel is at what the two ports for integer vector
  instructions of this processor do, the multiplier being one of them; with floats (8
  products per multiply and add) the count comes out the same. Two things built on that
  and dropped: the values of a row stored four of each of four blocks in turn, with the
  activation in the same order, so that `vpmaddubsw` and `vpmaddwd` leave one sum per
  block and the horizontal adds fall away: same results, same speed (6.36 against 6.23 to
  6.42). And tiles of rows that stay in the second-level cache, each for a group of
  activations at a time: 7.0 to 7.4 cycles per block and activation with 32 activations
  where a run per activation takes 6.2.
- The helpers for larger batches, tried after the steps above: the work per token of
  batches of up to 5, 8 or 16 tokens through `pool_pair` instead of the row job. Passes of
  four and five tokens the same within 1%, of eight and sixteen 2 to 4% slower. The
  limit stays at three tokens.

A third form of the Q8_0 kernel for several activations was measured after D26 and
dropped: the weights of a block of 32 and their absolute values held in registers, an
inner loop over the activations, the sums of the blocks collected on the stack for the
horizontal adds. It has fewer integer operations per activation than `kern_q8r_m` and is
slower: 8.6 to 9.0 cycles per block and activation on one thread with the weights in a
cache, against 6.5 to 6.7; the 26 MB product with 3 and 4 activations 266 and 311 million
cycles against 250 and 286. Same results. The count of operations on the two integer
ports does not predict this kernel; the long straight step of `kern_q8r_m` stays.

<a id="d25"></a>**D25 - Several conversations are kept (2026-12-08).** The engine was made
the default model of the agent framework on the development server and the framework was
started again. Its first hour showed what no benchmark of this project had: two of its
sessions took turns, with prompts of 38,000 to 49,000 tokens, and the server held one
sequence. Each prompt overwrote the other session's sequence from the end of what they
share (about 3,000 tokens), so every turn processed its whole prompt: 567 to 741 seconds
of prompt for 120 to 300 generated tokens. llama.cpp's server keeps several prompts in
host memory for this. The default was set back to the llama.cpp server the same hour.

Chosen: the server keeps up to four sequences besides the current one (`N_PARK`). When a
prompt would overwrite 256 tokens or more of the current sequence (`PARK_MIN`), the
sequence is copied aside first: its token ids, its committed state, the checkpoints in
use and the attention caches of its positions (K, V and pooled keys of the eleven blocks
that have them, 22 KB per token). When a prompt shares more tokens with a kept sequence
than with the current one, the kept one is copied back and is the current sequence
again; the matching of the prompt then runs as before. The oldest kept sequence gives
way. A copy of everything was chosen over switching pointers because every routine of
the model addresses the one set of caches; a sequence of 48,000 tokens is about 2.2 GB
(1.15 GB of caches, 1 GB of checkpoints), copied in a second or two, against ten minutes
of processing. The memory is address space until a sequence is kept; on the development
server it comes from the second processor socket, where there is room.

Nothing in the model changes: going back is a copy of what was there, so the tokens that
follow are those of a conversation that was never left. T-SRV checks this through the
server: a conversation of 2,476 tokens, another one of 2,575, the first again: 2,442
tokens from the cache where there were none before, prompt in 1.3 s instead of 20 s, and
the same answer as before the other conversation came.

Through the agent framework itself, two of its sessions in turn (2026-12-08, build
e3c995f, one-word answers): the first prompt of the first session, 17,118 tokens, 258 s;
the other session 7.7 s (its prompt shares 15,360 tokens with the first); the first
again 5.2 s with 17,119 of 17,393 tokens from the kept sequence; the other again 11 s.
That last one had not been kept, because the first session's prompt overwrote fewer than
the 1024 tokens `PARK_MIN` then asked for, and processed 691 tokens again. Keeping a
sequence of that size takes about 1.5 s, so the limit is 256 tokens now.

Kept sequences outlive the server (the same day). Every new build installed on the
development server would have made each session of the framework process its prompt
again, ten minutes for 40,000 tokens. With `-k <file>` the server writes its sequences,
the current one included, to that file when it gets SIGTERM or SIGINT, and reads them
into the places of the kept sequences at the next start. The signal sets a flag and
shuts the listening socket down, so that `accept` returns whether the signal came before
or during the call; a worker thread that receives it passes it to the main thread; a
request that is running ends as one whose client left. The file is written under another
name and renamed. Its head holds a version of the state's meaning (`KEEP_VER`), the sizes
of the layout and an id made of size and modification time of the model files; a file
whose head differs is not used. T-SRV: a conversation, SIGTERM (status 0, the file is
there), a new server, the same request: 2,406 of 2,439 prompt tokens from the cache and
the answer of before. A server that is killed or crashes writes nothing; the next one
starts with the file of the last orderly end, whose sequences are older but still
sequences of the same model.
Through the agent framework and the service unit (build e6498cd): a turn with a new
prompt of 17,668 tokens 277 s; `systemctl --user restart q4asm` (the file: 1.55 GB);
the next turn of the same session 11 s, 17,669 of 17,943 prompt tokens from the kept
sequence.

<a id="d26"></a>**D26 - Where a long prompt's time goes, and the work per token that was
still serial (2026-12-08).** The sessions of the agent framework have prompts of 38,000 to
49,000 tokens, ten times the longest prompt measured here before. A prompt of about
39,000 tokens through `gen` (the project's documents, 118,000 characters; build e6498cd):
1,569 thousand million cycles, 581 s, 67 tokens/s, against 73 at 3,874 tokens. By
section: feed-forward 34%, linear attention 27%, full attention 19%, mixers 12%, the
draft block and the n-gram embedding 6%. By weight format: Q8_0 42.5%, the K formats
29.5%. Both are arithmetic, not memory: a batch of 32 reads its weights once and
multiplies them 32 times, and the Q8_0 kernel is at the limit of the processor's integer
ports ([D24](#d24)). Attention costs 7.75 million cycles per token at this length and
5.5 at 3,874.

What was found serial on the main thread, token after token, in batches:

- the n-gram embedding (`ple_inject`): norms, the gate, a conv over the history and a
  copy of the history (262 KB) from one state set to the next. The history a token reads
  is now taken from the committed history and from the workspaces of the tokens before
  it in the batch, so the tokens no longer form a chain: `ple_a` and `ple_b` run through
  `tok_par`, each token writes the history of its own state set, and a batch that keeps
  only its last version writes one history at the end;
- the input of the draft block (`mtp_input`, `mtp_fill`): embedding row, two norms, the
  four activations per token of its product: `mtp_in_a`, `mtp_in_b`, `mtp_keep`;
- full attention before the indexer: norms, rope, rounding to half precision and the
  token's K and V into the cache: `attn_tok`. The indexer itself stays token after
  token (it pools keys in order).

The norm weight vectors these loops fetched per token are fetched once per block. Results
bit for bit the same (state checksums of the short and the long test prompt unchanged).
The 3,874-token prompt: 144,879 to 142,989 million cycles (1.3%), with 300 tokens after
it 176,034 to 173,880 (1.2%); generation after a short prompt unchanged (a pass of one
token takes none of these paths). One reading of the timers turned out wrong on the way
and is worth knowing: the jobs of the draft block are booked to the section "rest", not
to the section its time is in, so "section minus jobs" is not serial time there.

The indexer of full attention was still serial and grew with the context. Beyond 2,051
positions every token scored all pooled keys in a job of its own (at 39,000 tokens 5 MB of
keys per token and block, read again for each token of the batch) and then chose the 512
best pools on the main thread. Now `qsa_pool` keeps raw keys and pools token after token
as before, `qsa_prep` makes the queries ready through `tok_par`, one `score_job` scores
every pool for all tokens of the batch with the key read once, and `qsa_sel` chooses per
token through `tok_par`. The scores have a buffer per token (3 MB, allocated at start: as
static memory it moved the activation buffers and linear attention got 1% slower). Same
results. The 39,000-token prompt with 300 tokens after it: attention 299,689 to 268,997
million cycles (10%), which is 2% of the whole; at 3,874 tokens attention gains 2% and the
whole is unchanged within the spread.

<a id="d27"></a>**D27 - Drafts for the frame of a tool call (2026-12-08, chosen among what was left).** The model writes a tool call as
`<tool_call>`, `<function=NAME>`, `<parameter=KEY>`, the value, `</parameter>`, ...,
`</function>`, `</tool_call>`. Everything but the values follows from the tool list of
the request. `tool_expect` in `chat.s` writes, for the call as far as it is written, the
text that is to be expected next ("\n<function=", the rest of a name once only one tool
can be meant, the next required parameter the call does not have yet, the closing tags),
and hands its tokens to `gen_next` (`ext_ids`). If the model's next token is the first of
them, the others are the drafts of that round. They are verified like every draft, so a
call with an optional parameter, another order or another tokenization only loses a
pass; the text is that of plain decoding. The call of the T-SRV request (26 tokens):
734 and 780 ms before, 698 and 633 ms with it (35 to 39-41 tokens/s); the same call. The
gain is small because the copy drafts and the draft head already found most of the frame
(17 of 19 drafts accepted before, 18 of 20 and 19 of 20 with it).

<a id="d28"></a>**D28 - A second connection while a request runs (2026-12-08, on request).** The server computed one request and looked at no other connection until it
was done: a health check timed out during a long prompt, and a question of one line
waited ten minutes behind a prompt of 40,000 tokens. The model still holds one sequence
at a time, so two requests are not computed together (that would need a state per
sequence in every block; see the notes on vLLM when they exist). What changed is the
order and what waits:

- Between the batches of a prompt and between generated tokens the server asks the
  listening socket whether a connection waits (`side_door` in `http.s`, a `poll` without
  waiting). If so the request is read at once; it has one second to arrive. A GET, and a
  request that is refused, is answered then and there. A chat request goes to a queue of
  eight; with a full queue connections stay with the system's own queue.
- A prompt that has been processed for ten seconds (`QUANTUM`) while a request waits
  stops at the next batch and lets it go first (`feed_check`). It is run again
  afterwards and finds what it had processed among the kept sequences
  ([D25](#d25)), so it loses the copy, not the work. A request gives way once; the one
  that went first gives way after its own ten seconds, so a short request passes a long
  prompt and two long ones do not keep interrupting each other. Generation is not
  interrupted.

T-SRV: during a prompt of 6,476 tokens `/health` answers in 0.16 s; a one-line request
sent three seconds into it is answered after the quantum, the long one afterwards with
the answer it gives alone.

<a id="d29"></a>**D29 - `stop` and `tool_choice` (2026-12-08, on request).** Two fields of the chat API that clients send and the server ignored.

- `stop`: a string or an array of strings; the first four that are not empty and shorter
  than 256 bytes are used (`req_stop` in `chat.s`). The answer ends before the first
  place where one of them appears in the content, with `finish_reason` `stop`. A stop
  string can be spread over several tokens, so the last bytes of the content (one less
  than the longest stop string) are held back until the next token shows that no stop
  string begins in them (`stop_hold`, `stop_find`); streamed and not streamed give the
  same text. Stop strings are looked for in the content only, not in a tool call or in
  the thinking part.
- `tool_choice`: `"auto"` is what the server did. With `"none"` the tools are not shown
  to the model and the token that opens a tool call cannot be sampled (`ban_id` in
  `sample`; leaving the tools out was not enough, the model still opened a call from the
  history of the conversation). With `"required"` the answer begins as a tool call: the
  opening token is added to the prompt, and with a named function
  (`{"type":"function","function":{"name":...}}`) the line that names it as well
  (`force_tool`), so the model only writes the arguments.

Neither changes a request that does not send the field: the state checksums of the test
suites are the same. Still not implemented: `response_format`, `n`, `logprobs`, image
parts.

T-SRV: a stop string ends the answer before it, streamed and not streamed with the same
text; `none` gives no call where `auto` gives one; `required` and a named function give
a call to it.

<a id="d30"></a>**D30 - The kept conversations after a crash (2026-12-09, on request).** The file of `-k` ([D25](#d25)) was written only when the server was told to
end. After a kill, a crash or a power cut it was the file of the last orderly stop, or
none, and every conversation processed its prompt again (277 s for the 17,700 tokens of
an OpenClaw session).

`-K <seconds>`: when no connection came for that long after a chat request, the server
writes the file as it does at its end, and goes on. The rules:

- Only an idle server writes, and only when a request ran since the last writing; health
  checks do not count.
- The current conversation is copied to a place of its own (`park_fill`, the place after
  the four kept ones) and written as the newest; the kept ones stay where they are, so
  writing changes nothing the model sees. The file can therefore hold five
  conversations; reading puts the newest in the place of the oldest.
- A writing of an idle server gives way: it writes 64 MiB at a time and asks before each
  piece whether a connection waits (`keep_poll`). If so, or if SIGTERM came, it drops
  the part written and the older file stays; it tries again after the next request.
- The file takes its name only when it is complete (`rename`), so a kill during the
  writing leaves the older file. It is not synced: after a power cut the system decides
  how much of the last writing exists.

Cost: the file is written whole every time, 2 to 4 GB with conversations of a few
thousand to 48,000 tokens. With a small value of `-K` an agent that asks every minute
writes that every minute; the unit of the development machine uses 600 s.

T-SRV: the server runs with `-K 5`; after a conversation it is left alone until the
file is there, killed with SIGKILL and started again: the conversation comes back with
2,406 of 2,439 tokens from the cache and gives the same answer. Then the same with
SIGTERM.

<a id="d31"></a>**D31 - Bytes of the model that are not UTF-8 (2026-12-09).** A request
for a Python script, at temperature 0, gave an answer that no JSON reader accepted: the
model wrote a comment line of box-drawing characters as token 21910 (a space and the
first two bytes of `─`) followed by token 54907 (eight whole `─`), where the third byte
(token 222) should have come first. The server copied the bytes into the JSON string.

It is the model, not the engine: `tests/ref.cpp` gives the same most likely token on the
same ids, in one batch and token by token, and the llama.cpp server of the reference
build generates the same two tokens for the same request (54907 with probability 0.94,
222 with 0.04), with f32 and with f16 key and value caches. (The production server, with
its own speculative decoding and a cached prefix, continued with 222 here; that is
another computation of the state, not the plain decoding q4asm is measured against.)

What changed is the writing of JSON strings (`js_esc`): a byte that is not part of a
well-formed UTF-8 character is written as U+FFFD, which is what llama.cpp's server does
when it serialises such a string. An unfinished character at the end of a stream chunk
is still held back until the next token; it is replaced only
when the next bytes show that it will not be completed.

T-SRV: that request, streamed and not, is valid UTF-8 and the same text.

<a id="d32"></a>**D32 - What vLLM does, and copy drafts from earlier answers
(2026-12-09, on request: read vLLM, try what it has).** vLLM
(`vllm-project/vllm`, read on that day) was gone through for what could make this engine
faster or more capable under its rule that the text stays that of plain decoding.

| vLLM | Here |
|---|---|
| Continuous batching: the tokens of several requests in one step, a request joins and leaves between steps | Built for two requests: [D34](#d34) (the model) and [D35](#d35) (the server). |
| Suffix decoding: drafts from the longest match in the request's own text and in a list of earlier responses | The first half are the copy drafts ([D17](#d17)). The second half was built, below. |
| Adaptive number of drafts from measured acceptance and the cost of a step | The copy drafts already grow 4, 9, 15 while they are accepted, the drafts of the MTP block have thresholds that were measured ([D24](#d24)) and a pause when few are accepted. Not changed. |
| Verification of drafts by rejection sampling (same distribution, another sample) | Not taken: q4asm accepts a draft only when it is the token its own sampler picks with the random number of that position, so the text is the same, not only its distribution. |
| Structured output: a grammar masks the logits; a draft that the grammar forbids is cut before the pass | A JSON object as the answer, [D33](#d33); no schemas. |
| Prefix caching by hashed blocks, key/value offload to files | Covered by the checkpoints, the kept conversations and their file ([D25](#d25), [D30](#d30)). |
| Chunked prefill only when another request waits | The same rule as the quantum of [D28](#d28). |

**Built: the corpus.** Every generated token also goes to one list of 2^20 tokens (4 MB,
then from the start again) with a table from four tokens to the place after their last
occurrence (`corp_add`, `corp_find` in `gen.s`). When the sequence itself has no place to
copy from, the list is asked; the condition is the one of the copy drafts (the draft of
the MTP block must be the token that followed there), and so are the lengths. A draft is
verified like every other, so the text does not change; T-SPEC and the checksums of the
suites are the same.

One server, the same task in different conversations, 400 tokens each at temperature 0,
before and after:

| Request | before | with the corpus |
|---|---|---|
| a script, first conversation | 31.3 tokens/s | 31.1 |
| the same task, another system prompt (another conversation, another text) | 30.5 | 37.8 |
| the first request again | 32.1 | 56.1 |
| Turkish prose, nothing in common | 22.1 | 24.9 |
| the task with two words changed | 31.5 | 38.2 |

The texts are the same in both columns. The gain is where an agent does again what it
did: a task repeated in a new session, an answer asked for again, code like code it
wrote before. Text unlike anything generated before is not slower (the two runs of the
Turkish text differ by the noise of the machine). The list is not written to the file of
`-k`: a server that starts has none. On a server for several users the list would let
one learn from timing what another was answered; this one serves a single user.

<a id="d33"></a>**D33 - `response_format`: the answer is a JSON object (2026-12-09, on request).** With `{"type": "json_object"}` the sampler only gives tokens that
continue one JSON object, and the answer ends when the object is closed.

- A reader of JSON (`jc_step` in `gen.s`: a table of 21 states, the open containers as
  bits, at most 32 deep) follows the tokens. Every token `sample` gives is the next
  token of the answer, also when it verifies a draft, so the reader's state is always
  that of the text so far and drafts need no special case: a draft the constraint
  forbids is simply not the sampled token.
- A token is allowed when the reader accepts all its bytes from the current state. The
  sampler asks only about tokens it would take: in the search for the largest logits a
  token is tried when it would enter the list, so a choice tries some dozens of tokens,
  not the vocabulary (vLLM and llama.cpp compute a mask over the vocabulary instead).
  The constraint is applied before top-k, top-p and min-p, as a mask would be.
- Special tokens are never part of the object; the two that end an answer are allowed
  when the object is complete, and then nothing else is. The model cannot open a tool
  call. White space between the parts is limited to 32 bytes in a row, and there is
  none before the object.
- `{"type": "json_schema", ...}` gives the same: an object, the schema is not enforced (it is since [D161](#d161)).
  As with other servers the request should say that JSON is wanted and which keys;
  without that the model fills the object with what it thinks a JSON answer is. An
  answer cut by `max_tokens` is an unfinished object.

Requests without the field are not touched (`jc_on` is 0, the sampler runs as before;
the checksums of the suites are the same). Generation with the constraint: 24 to 28
tokens/s against 31 (the constraint costs little; fewer drafts are right).

T-SRV: an object at temperatures 0, 1 and 1.5; streamed the same text; with tools an
object and no call.

<a id="d34"></a>**D34 - Two sequences in one pass: the model (2026-12-09, on request; M9 of [plan.md](plan.md), steps 1 and 2).** A pass can carry the tokens of two
sequences. Each is computed exactly as alone: the ids and the checksum of the state are
those of a pass per sequence, and the ids are those of `gen` (test T-TWO).

- What a sequence has in the model lies in one block (`mcx` in `model.s`): its seventeen
  state sets, the caches by position of the eleven attention blocks, its position, its
  two last tokens, the hidden states for the MTP block. A second block (`mcx1`) holds a
  second sequence; `model_swap` exchanges the two, so every routine that works on "the"
  sequence works on either.
- A pass has a layout (`lay_seg`): per token the set it reads, the set it writes, its
  position, the bounds of its sequence in the batch, and its sequence. Where the code
  said "set t and t + 1", "`n_past` + t" or "the cache of the block", it asks the
  layout. The chain of the delta rule ([D24](#d24)) starts again where the second
  sequence begins, the history of the n-gram embedding and the predecessors of a token
  are those of its own sequence, attention reads the caches of its own sequence, and the
  scores of the indexer are taken against its own pooled keys.
- `fwd_batch2` runs up to 16 tokens of each. Afterwards each sequence has its part of
  the batch (its logits, its states), and is committed as after a pass of its own.

Measured with `gen2` and `gen2s` (the same two texts; one token of each a pass, or a
pass for each in turn), 120 tokens each, plain decoding: 240 tokens in 7.5 s together
against 11.5 s in turn, 1.5 times the throughput; each of the two gets 16 tokens/s
where taking turns gives 10.5 and being alone 21.

One sequence alone runs as before (the cycles of a pass are the same within the noise of
the machine). Getting there showed that the kernels' loops owe 0.8% to where they lie on
the 64-byte lines: `model.s` grew, the code of `qdot.s` moved 18 bytes, and a pass cost
0.8% more until the start of that file was fixed (`.balign 64`, `.skip 36`).

The server uses it since [D35](#d35).

<a id="d35"></a>**D35 - Two requests at a time (2026-12-09, on request; M9,
steps 3 and 4).** The server runs two requests at once and computes their tokens in one
pass when both generate. Each gets the text it gets alone.

The server is one thread of control whose requests keep everything in static memory. To
have two, all of that exists twice (`fiber.s`):

- Two fibers, each with a stack. What a request has (its connection and buffers in
  `http.s` and `chat.s`, its sequence, checkpoints, sampler settings and draft state in
  `gen.s`) is declared in two sections, `fbss` and `fdata`, whose bounds the linker
  gives; the statics of the fiber that runs are in their place, those of the other in a
  copy, and `fb_switch` exchanges them (0.9 MB), the sequences in the model
  ([D34](#d34)) and the stacks.
- A fiber gives way at one place, `fwd_run`, where it needs a pass. If the other fiber
  waits for a pass too and both have at most 16 tokens (generation, with drafts), one
  pass carries both (`fwd_batch2`). A prompt batch is not merged: prompt and generation
  take turns, a batch of 32 prompt tokens, then eight passes of the generation. A fiber
  whose pass was run for it goes on before anything else is computed, because its
  logits lie in the workspaces.
- Fiber 0 is the loop of `serve`; fiber 1 takes a request from the queue when the first
  fiber meets one at `fwd_run`. A third request waits in the queue. What fiber 1 served
  goes to the kept conversations at the end of the request ([D25](#d25)), so a later
  request finds it whichever fiber takes it.
- The ten-second quantum of [D28](#d28) is gone: a short request no longer waits for a
  prompt, it runs beside it.

Measured on a fresh server each time, two requests of 300 tokens (an English and a
Turkish essay, temperature 0, drafts on):

| | first | second | both done after |
|---|---|---|---|
| one after the other | 27.2 tokens/s | 25.2 | 24.2 s |
| at the same time | 16.2 to 17.3 | 15.4 to 16.6 | 19.7 to 21.1 s |

That is 15 to 23% more tokens per second in all, and the second request starts at once
instead of after the first. It is less than the 1.5 of plain decoding ([D34](#d34))
because each request's drafts are further tokens of the shared pass and the passes of
the MTP block are still made per request. One request alone runs as before (27.2 and
25.2 tokens/s with the build before and with this one). A one-line request sent three
seconds into a prompt of 6,476 tokens is answered after 6 s (13 s and more with the
quantum).

T-SRV: two requests at a time, one streamed, give the texts they give alone; three at a
time; a client that leaves in the middle does not disturb the other request. The log
line of a request counts the passes that carried two requests.

<a id="d36"></a>**D36 - Where a pass spends its time outside the products, and three things
that did not help (2026-12-09).** A plain pass for one token, measured with timers on
every row job (a build made for it): 118.5 million cycles, of which 103 inside the 556
row jobs of a pass (10 of these waiting for the last thread of a job) and 15.8 (13%)
with the main thread working alone between two jobs. The products themselves run at
about the speed of the memory bus; the time above its limit (85.6 million cycles for
2.9 GB) is these gaps and the waits. The largest gaps, per pass:

| Before | Per gap | Per pass |
|---|---|---|
| the first product of a stream mix (`hc_mix`), 80 a pass | 24.9 us | 2.0 ms |
| the down product of the experts, 40 | 17.7 us | 0.7 ms |
| the shared expert, 40 | 15.1 us | 0.6 ms |
| the up and gate products of the experts, 40 | 12.3 us | 0.5 ms |
| the three products of linear attention, 30 each | 8.7 to 9.8 us | 0.8 ms |

Of the 24.9 us before a stream mix, the norm of the four streams takes 10.7 (4.3 when
its data is already in the cache: its weights come from memory every pass) and what
comes before it (the combine of the previous sub-block) 7.2.

Tried and dropped, every result the same as before:

- Fetching further ahead. While the main thread works alone the bus is idle, so the idle
  threads were given the next one, three or seven small products after the next one to
  fetch as well: 24.8 to 25.9 thousand million cycles for 200 tokens, the same as without
  (24.9 to 25.9).
- Huge pages for the copy of the weights (`madvise(MADV_HUGEPAGE)`; the machine has
  transparent huge pages on request): 20% slower. The kernel placed 21.3 of the 22.7 GB
  on the second socket, where it found free huge pages, and half the threads then read
  the other socket's memory. Without them first touch puts each half where it is read.
- Prompt batches of 64 tokens instead of 32. A prompt of about 2,900 tokens in batches
  of 8, 16 and 32: 193, 139 and 119 thousand million cycles (same state checksum). The
  step from 16 to 32 came mostly from linear attention, whose batches above 16 keep no
  state versions; 32 to 64 would bring the experts' shared reads only, an estimated 3% from
  the same timers. Done afterwards, as decided, [D38](#d38): 3.8%.

So the speed of a pass is not where it can be won cheaply any more: the gaps are many
small serial pieces, each a percent or less of a pass.


<a id="d37"></a>**D37 - Tool calls under the grammar of the tool list (2026-12-09).** The
difference to llama.cpp that [D11](#d11) left: its server samples tool calls under a
grammar it builds from the tool list (`common/parsers/qwen3-coder.cpp`), q4asm sampled
freely and read what the model wrote. Now the same rules hold here, as a reader of the
tokens that the sampler asks (`tg_feed` in `gen.s`, the table of the tools from
`tg_build` in `chat.s`), as it asks the reader of JSON for `response_format`
([D33](#d33)):

- before the first call the answer is free text; a call is
  `<tool_call>` `\n<function=`NAME`>\n` then the parameters, then `</function>\n`
  `</tool_call>`, with NAME one of the tools;
- a parameter is `<parameter=`P`>\n` VALUE `\n</parameter>\n`: first the required
  parameters of the tool, each once, in any order, then any of the optional ones; the
  function can be closed only when every required one is there;
- VALUE is any text when the parameter's schema allows a string; else one JSON value of
  a type the schema allows (`type`, else the types of `enum` or `const`, as in D11);
- after a call only white space, and a further call unless the request sends
  `"parallel_tool_calls": false`.

Where llama.cpp checks a value against the whole schema (enum values, nested
properties, integer against number), this checks the type of the value and that it is
JSON. `tool_choice` `"required"` and a named function still open the call in the prompt
([D29](#d29)); the grammar then starts inside it. llama.cpp lets the model write text
first and forbids the end of the answer without a call; with a named function the model
then chatted for 120 tokens without calling it, which is not what a client that names a
function wants.

What it changes, against the build before, nine requests at temperature 0 and 0.7: the
same calls where they were well formed. A boolean parameter that the model wrote as
`False` was sent as the string `"False"` and is now `false` or `true`, whichever the model
puts first among the values the type allows (in one of two requests `true`: a grammar
picks the most likely allowed token, not the meaning the model had in mind; llama.cpp
does the same). With `parallel_tool_calls` false the model makes one call where it made
two. llama.cpp's own server on these requests omitted the optional boolean altogether;
the prompt it renders is the same byte for byte, so that difference is in the numbers
(its probability of ending the function there was 0.68, q4asm's choice the other 0.32).

Requests without tools are not touched, and in the free text before a call the sampler
asks the reader only about the tokens that change something (the end, `<tool_call>`,
`</tool_call>`). T-SRV: a function the tool list does not have, a parameter the user
waives, and `parallel_tool_calls` false.

<a id="d38"></a>**D38 - Prompt batches of 64, and the norms of the stream mixer (2026-12-09,
chosen from the list of small gains after D36).** Two changes, every result
bit for bit the same (state checksums of all suites; T-BATCH now also compares a batch of
48 tokens with batches of 1, 5 and 16):

- A prompt is processed 64 tokens a batch instead of 32 (`TMAX` in `model.s`). An expert
  that several tokens of a batch chose is unpacked once for all of them, and a batch has
  its fixed costs (the output layer for the last token, the gaps between the jobs) half
  as often. What had to grow with it: the activation slots of the products (the experts
  number them token * 8 + rank, 512 for 64 tokens), the workspaces (64 of them, 90 MB),
  and the hidden states the draft block keeps per token, which now have memory of their
  own instead of lying in the block of a sequence (so `model_swap` of [D34](#d34) copies
  a few hundred bytes). The K kernels for several activations take at most 32; a segment
  with more is now done 32 at a time instead of one activation at a time. While the
  other fiber has a request ([D35](#d35)) prompts keep batches of 32, so that its tokens
  do not wait twice as long.
- The stream mixer (`hc_mix`) normalizes four streams before its first product; that
  was the longest gap between two jobs of a pass ([D36](#d36): 24.9 us, 10.7 of it the
  norm, whose weights came from memory). The main thread now fetches the next mixer's
  norm weights after its part of the product before it (a second region beside
  `mw_ptr`, `NWARM`), and the four sums of squares run side by side (`rms_norm4`), each
  with the arithmetic of `rms_norm`.

Measured, old and new build alternating, three runs each: a prompt of about 2,900 tokens
(`gen 1`) 118.8 to 119.3 thousand million cycles before, 114.2 to 115.0 after (3.8%
less); 200 tokens of plain decoding 24.9 to 25.5 before, 24.6 to 25.4 after, the mixer
section 10% shorter in every run (1.4% of a pass). Through the server, fresh server each
time, the build before and this one: prompts of 980, 45 and 44 tokens 13.4, 0.90 and
0.63 s before, 12.8, 0.85 and 0.59 s after (72.9 to 76.8 tokens/s on the long one);
generation 55.2 to 56.0 tokens/s on the rewrite, 31.0 to 31.2 on new code, 25.2 to 25.3
on Turkish.

<a id="d39"></a>**D39 - The draft block from a separate file (2026-12-09, approved: try Qwen's updated draft block as a file of its own, without touching the model file).**
Qwen published a new draft block (`nextn`, block 40) for Qwen4-35B-A3B on 2026-12-07; the
model file in use carries the block of before. `-M <file>` loads a second GGUF file after
the model and, for every tensor of the model whose name begins with `blk.40.`, takes type
and data of the tensor of the same name in that file, which must have the same shape;
the rest of the file (its own embeddings and output layer, its metadata) is dropped. No
other block reads block 40, so the text stays that of plain decoding: the token ids of
three prompts were the same with the old block, the new block in Q5_K and in Q8_0, and
without drafts, and T-SPEC now also runs every prompt with the block of `MTP` (`local.mk`)
and 3 drafts a round. The checksum of `gen` covers the block's own keys and so differs
from that of another block; the identity of a file of kept conversations (`-k`) includes
the file of `-M`.

Measured with Unsloth's files of that block (`MTP/mtp-Qwen4-35B-A3B-Q5_K.gguf`, the same
formats as the old block, and the Q8_0 one). Old block and new Q5_K block in turn, three
times each, cycles of the passes of `gen` on raw text: 8.0% fewer on a Python function,
5.5% on a described function, 2.1% on Turkish prose; drafts accepted 125 of 130 against
114 of 128 on the first. The Q8_0 file reads 1.6 times the bytes of block 40 per draft and
was not faster than Q5_K (0.99 to 1.015). Through the server, a fresh server each time,
alternating, three sets of two rounds: new code 29.8, 31.6 and 31.4 tokens/s before,
31.8, 31.8 and 32.0 after; Turkish 23.5, 25.3 and 25.2 before, 25.1, 25.4 and 25.4 after;
the rewrite 56.5 to 56.8 both. In a chat the new block's drafts are accepted about as
often as the old one's (new code 132 of 195 against 131 of 199, Turkish 66 of 120 against
70 of 113): most of its gain is on raw continuation, and in the server it is 0.6 to 1.9%
in the two later sets. With the new block, more drafts were tried again (`-s 3`; a second
draft from 0.80 or 0.70 instead of 0.90; a further draft down to 0.30 instead of 0.45):
`-s 3` gave 32.5 on new code but 24.7 on Turkish, the others less on both, so the rule
stays. The development server runs with the Q5_K file since this day.

<a id="d40"></a>**D40 - The draft head as a matrix of its own, half on each socket (2026-12-10,
from the list of at least twenty tries).** The draft head scores the first 65,536
rows of the output layer ([D13](#d13)). It read them in place, and the output layer's first
half (124,160 rows) is in the memory of socket 0 ([D9](#d9)): both sockets' threads read
the draft head's rows from socket 0, so a draft step ran at one socket's memory bandwidth,
and socket 1's threads read across the link. `mtp_head_init` (end of `model_init`) now
copies those rows into a tensor of their own (`mtp.head`, 110 MB, appended to the tensor
table); `model_localize` places its first half on socket 0 and its second half on socket
1, as for any matrix, and the gathered rows are given back once copied. The rows, their
order and the arithmetic are those of before, so the drafts are bit for bit the same
(130 drafts and 125 accepted on a Python function, as before). The rows are listed in
`mtp_ids` (row -> token id), which the draft and a draft sampled at a temperature go
through; for now it is the identity.

Measured with the draft block of `-M` (the service's): the draft step on a Python
function (`gen 200`) 1,799 million cycles before, 1,322 after; the passes of the run 2.9%
fewer cycles. Through the server, a fresh server each time, three rounds old and new in
turn: new code 31.6, 31.8 and 31.8 tokens/s before, 32.5, 32.6 and 32.7 after; Turkish
25.4, 25.5 and 25.5 before, 25.8, 26.0 and 26.1 after; the rewrite 55.0 to 56.4 both
(it is mostly copy drafts). Plain decoding (six rounds, medians 24,774 and 24,774 million
cycles) and a prompt of about 2,900 tokens (three rounds, 0.15% fewer cycles) did not
change. With the model file's own draft block the draft step is as much shorter (1,848 to
1,400 million cycles), but the run as a whole was not faster (15,144 to 15,271 in two
runs each); that block is not in use, and the difference stays unexplained.

<a id="d41"></a>**D41 - The draft head on the tokens of a list, Turkish among them (2026-12-10,
from the list of at least twenty tries; the idea came from FR-Spec, Zhao et al.
2025, "Accelerating Large-Vocabulary Language Models via Frequency-Ranked Speculative
Sampling", which a second research session pointed out).** The draft
head scores 65,536 of the 248,320 tokens, so far the first 65,536 ids. They hold nearly
all tokens of English and code (a 198-token Python answer: 3 above them), but about 40%
of the tokens of Turkish prose lie above them, up to the end of the vocabulary: on those
the draft head cannot propose anything, and the probability it gives its draft is
normalised over tokens that are not where the text is. With `-F <file>` the head's rows
are the ids in that file, in order, and then the lowest ids not in it ([D40](#d40) made
the head a matrix of its own, so the rows can be any; `mtp_ids` maps a row back to its
token). The rows cost what they cost before, and a draft is still checked by the pass that
follows, so the text is that of plain decoding: token ids and state checksum the same on
every T-SPEC prompt, which T-SPEC now also runs with the list.

`data/draft-ids.txt` holds the 8,426 different tokens of 172,670 tokens of text, the most
frequent first: the answers of the server at temperature 0 to the 28 prompts of
`data/draft-prompts.json` (14 Turkish, 6 English, 8 code; none of them a prompt of the
measurements below), and ten articles of the Turkish Wikipedia (Mustafa Kemal Atatürk,
İstanbul, Türk mutfağı, Bilgisayar, Fotosentez, Futbol, Osmanlı İmparatorluğu, Kapadokya,
Türk edebiyatı, Ekonomi; 523,424 characters). 3,120 of the 8,426 lie above id 65,535; the
ids from about 62,400 up to 65,535 that the texts do not use dropped out. `tools/draft_ids.py`
makes such a list from any texts.

Measured with the draft block of `-M`, the service's. `gen 150` on the Turkish prompt of
`tests/bench_requests.py` (raw text): 27 of 58 drafts accepted without the list, 61 of 82
with it, 18% fewer cycles. Through the server, a fresh server each time, three rounds in
turn: Turkish 25.9, 26.0 and 26.0 tokens/s before, 28.2, 28.3 and 28.4 after; new code
32.4 to 32.6 before, 32.3 to 32.5 after; the rewrite 56.2 before, 56.0 to 56.2 after.
Without `-F` the build is as fast as before (plain decoding six rounds 0.06% apart).

The Turkish prompt of the measurement is not among the prompts of the list, but to see
whether the list fits Turkish rather than these texts, it was tried on text none of its
sources is close to. A Turkish sample of 211 tokens that the research session took from
elsewhere: 126 of its tokens lie in the head's rows without the list, 209 with it (83 of
its 85 ids above 65,535 are in the list). Two new prompts, raw `gen 150`, second of two
runs: an essay on tea in the Black Sea region, drafts accepted 57 of 101 without the
list and 65 of 100 with it, 5.3% fewer cycles; a letter of complaint to a mayor, 36 of 73
and 54 of 82, 10.8% fewer cycles.

<a id="d42"></a>**D42 - A third draft while first drafts are mostly right (2026-12-10, from the list of at least twenty tries; the counters of the research session).** The rule of
[D13](#d13) made at most two drafts a round, the second only after a first draft at least
0.90 probable. It was tuned on the old draft block, whose later drafts were right far less
often than its first. The research session counted, with every gate off and the block of
`-M` (the updated one), how often a draft was right given that the one before it was:
0.87, 0.85 and 0.76 for drafts 1, 2 and 3 on new code in a chat, 0.47, 0.34 and 0.33 on
Turkish; with the old block 0.93, 0.61 and 0.34, and 0.51, 0.23 and 0.06. So a third draft
pays where the block is reliable and does not where it is not. The rule now makes up to
three (`sp_depth` 3, the default of `-s`); the third with the same gates as the second and
only while `sp_ema`, the running share of rounds whose first draft was right, is at least
0.80 (`sp_hi`). Dropping to one draft a round below a share of 0.70 was tried with it and
added less than 0.7%, so it was left out.

Through the server, a fresh server each time, `-M` and `-F` as the service runs: three
rounds of the same code with the old values and with these, new code 32.4 to 32.6 tokens/s
against 32.9 to 33.0, Turkish 28.1 to 28.4 against 28.7, the rewrite 55.6 to 56.1 against
55.7 to 55.9. In a second run of three rounds, against the build before (medians): new code
32.5 and 33.0, Turkish 28.4 and 28.6, the rewrite 56.1 and 56.1, and a request close to an
earlier answer (copies from what the server generated before) 37.3 and 37.4. With it, on
new code, the research session counted 21 third drafts and 17 of them right.

Copies were tried with it and not adopted (same runs, medians against this rule). Copies
from the list of earlier answers (`corp_find`) are made only on the request close to an
earlier answer, and there 77% of copied drafts are right; on new code the copies are of the
sequence itself and 44% are right. Starting such a copy with 2 drafts instead of 4: 36.1
instead of 37.4 on the close request. Only after a first draft of at least 0.90: 36.0.
Every copy, of the sequence too, from 2 drafts: new code 34.6 instead of 33.0, but the
rewrite 54.9 instead of 56.1 and the close request 33.9. Every copy only after a first
draft of at least 0.90: 32.9, 55.7 and 35.7. In later runs: a copy from 2 drafts while
fewer than 60% of the copied drafts were right lately (a running share like `sp_ema`)
changed nothing, because the rewrite before new code keeps that share high; a copy of the
sequence from 4 drafts only when the place it copies from matches the last 6 tokens or
more (`ng_find` checks 4), else from 2: new code 33.3 against 32.8, the close request 36.0
against 37.2; from 10 tokens: 34.3 and 35.1, the rewrite 54.8 against 55.7. Every rule that
gains on new code loses about as much on the close request, whose copies of its own text
are right more often (45 of 73 against 37 of 85 on new code).

The list of [D41](#d41) puts the frequent tokens first, so fewer rows for the head were
tried again with it (32,768 and 16,384 rows instead of 65,536, three rounds, an English
essay added): 32,768 rows lost 1.8% on new code and 2.9% on the close request, 16,384 rows
12% and 23%. The list holds the tokens of its texts, but code uses many more: of a
198-token Python answer that none of its texts was close to, 197 tokens are in 65,536
rows, 193 in 32,768 and 185 in 16,384, and a token the head cannot propose breaks a chain
of three drafts.

<a id="d43"></a>**D43 - The delta rule of a batch in quarters of heads (2026-12-10, from the request to close the gaps of a pass).** The batch job of the delta rule
(`delta_job_b`, [D24](#d24)) had one unit per head: 16 heads for the 12 threads of a
socket, so four threads walked two heads, eight walked one, and the job lasted as long as
two heads. Row j of a head reads only row j of the state and the head's query, key, value,
decay and beta, so the rows can be split without changing a bit. A unit is now a quarter
of a head, 32 rows: 64 units for 12 threads. Each part copies the head's queries, keys and
values of its tokens again (four times the copies, about 1.5 KB per token and head) and
writes only its rows' outputs. The state checksums are equal in every run, and
`make check` passes.

Three rounds, the order of the builds turned by one each round, millions of cycles
(medians): drafted code with `-M -F` 2.3% fewer, drafts of the file's own block 1.3%,
Turkish with drafts 0.9% and 1.6% (`-M -F`), a 3,000-token prompt 1.2%. Plain decoding
does not run the job (-1.4% in this run, +0.1% in another). Through the server, a fresh
server each time, `-M -F` as the service runs, three rounds in turn: new code 32.8 to
33.4 tokens/s, Turkish 28.4 to 28.9, the rewrite 55.4 to 57.1, a request close to an
earlier answer 36.9 to 37.9, English prose 27.4 to 27.6; every round of the new build
above every round of the old.

Built first without it, the change moved the code after the job by 113 bytes, and plain
decoding, which never runs the job, was 0.7% slower. Fifteen bytes of padding after the
job keep the code after it where it was modulo 128 bytes; with them plain decoding is as
before. Layout alone moves a workload by up to about 1% on this machine (E24 in the
experiment log); a change smaller than that is not believed from one layout.

The same split of the single-token job (`delta_job`, plain decoding) into halves,
quarters and eighths changed nothing (0.0 to -0.1%): that job reads and writes 4 MB of
state per block in about 95 microseconds (44 GB/s), and more units do not shorten it.

Tried with it and not adopted: fixed shares ([D21](#d21)) without the traffic of their own
bookkeeping. A job with nothing to do took 7 microseconds: the threads saw it after 0.4,
but the main thread polled each share's done word on the line its owner's
compare-and-swap writes, and each thread looked at the 11 other shares of its socket
right after its own. With done words on lines of their own, one update per share, the
main thread reading all of them at once, and threads helping others only after 30, 200
or 2,000 idle rounds: plain decoding 0 to 1.3% faster, drafted code 1.4 to 1.8% slower;
with the main thread also helping its socket, at once or after 5,000 cycles, both slower
(1.2 to 2.8%). In a batch's product a thread often finishes late, and helping at once is
what balances it; the cost of the empty job hides inside real ones.

<a id="d44"></a>**D44 - The feed-forward half's own work beside its products (2026-12-10, from the request to close the gaps of a pass).** Between the products of the
feed-forward half the main thread worked alone twice: silu(gate) times up of the 8 chosen
experts (8 x 512 values) before their down product, and the weighted sum of their outputs
(8 x 2048) before the output of the half. Neither is read by the shared expert's
products, so these now come between: the shared expert's up and gate are computed before
the experts' down (into fields of their own, `seu` and `seg`, since `eu` and `eg` are
still being read), and its down product comes before the output. For a single token the
main thread does the work right after it has handed out the product, before its own share
of the rows, which the other threads take from it if it is late (`side_fn` in `pool_rows`,
`side_set` in `model.s`). For larger batches the work stays where the order requires it,
after the product, through `tok_par`. Every value is computed with the same operations in
the same order; the state checksums are equal in every run, and `make check` passes.

Two runs, the order of the builds turned by one each round, millions of cycles (medians of
the seven rounds together): plain decoding 2.3% fewer (25,389 to 24,804; faster in 7 of 7
rounds), Turkish with drafts 0.6% fewer, a 3,000-token prompt 0.3%, the others within
0.5% (drafted code +0.2%, Turkish with `-M -F` +0.4%). Alone, the first run of three
rounds missed the rule on file-block drafts (+0.8%) and the second of four met it; pooled,
the rule holds. Through the server, `-M -F`, three rounds in turn: new code 33.2 to 33.3
tokens/s (medians), Turkish 28.9 to 29.0, the rewrite 57.3 both, a request close to an
earlier answer 37.5 to 37.9, English 27.6 to 27.7. Doing the work for up to three tokens
the same way (SIDE_MAX 3) was not better than for one (on the base before D43: plain
decoding 1.9% against 1.7%, prompts 0.5% slower against unchanged): for two or three
tokens the helper cores of `pool_pair` already share that work.

Tried with it and not adopted, each with equal checksums:
- the weighted sum and the output of the half as a post-op of the shared expert's down
  product, on the threads that compute its rows (E32), three rounds: file-block drafts
  1.9% slower (2.4% with the change of D44), Turkish with `-M -F` 1.2% faster (3.1%),
  the rest within 0.3%;
- the combine of the mixer, R += bo 2 sigmoid(inj) for the four streams, as a post-op of
  the product that writes bo (E33; attention halves alone, and all three halves with
  E32), four rounds: prompts 0.7 to 1.0% slower, drafted code 0.2 to 0.7% slower, plain
  decoding no faster than with the change of D44 alone. In a batch the products are arithmetic, the post-op runs once per token
  and part, and what is added to a product lengthens it; between products the same work
  is a short job of its own.

<a id="d45"></a>**D45 - No second branch of drafts (2026-12-10, measured before building).** A
round verifies one chain of drafts; when its first draft is wrong the pass yields one
token. A tree would verify the draft head's second candidate for the same position as
well, as a sibling that reads the state after the token and not the first draft. Before
building it (attention with a mask, a state set per branch, cache entries at a position
held twice, a commit that follows the branch), a probe build counted, on five texts of
400 tokens (code, Turkish, English, `-M -F`, 2,000 tokens, about 835 rounds):

| Round | p2, the second candidate's probability | Rounds | Second right | First right |
|---|---|---|---|---|
| first MTP draft wrong | below 0.2 | 81 | 31 | |
| | 0.2 to 0.4 | 19 | 14 | |
| first draft below `sp_min`, so no drafts | below 0.3 | 115 | 19 | 30 |
| | 0.3 and more | 22 | 8 | 12 |

A position added to a pass costs about a third of a pass here, since each token reads its
own eight experts ([D24](#d24)). The second candidate would have to be added in every
drafted round to catch the 45 rounds of the first row pair; gated by p2 it catches 14 or
fewer and is still paid for in every round whose first draft is right. The best case is
the last row: both candidates as drafts when the first is flat and the second at least
0.3, 20 hits in 22 rounds for 44 added positions, about 5 passes of 835 saved, 0.6%,
below the 0.7% a change must show, for the largest change to the forward pass yet. Not
built. With a dense model, or with drafts that read no weights of their own, the account
would be different.

<a id="d46"></a>**D46 - The prefetch distances and kind stay (2026-12-10).** Products run at
77 to 82 GB/s by weight format in plain decoding (f32 77, Q4_K 79, Q5_K 77, Q6_K 82, the
rearranged Q8_0 82; bf16 69, about 1.5% of a pass), against 91.5 GB/s for a program that
only reads. The kernels ask for their weights ahead (`PF_D` 1536 bytes for Q8_0, `PF_K`
768 for the K formats, [D20](#d20), [D22](#d22)). Two rounds in rotated order, plain
decoding, drafted code with `-M -F` and a 3,000-token prompt: `PF_D` 1024 or 2304,
`PF_K` 512 or 1152, and `prefetchnta` in place of `prefetcht0` all stay within 0.5% of the
build as it is on the first two (the prompt's spread was larger: one slow run of the
build as it is). The distance is not what separates a product from the bus: a product of
2 MB pays its start and end (about 5 microseconds) on 22 of reading, and a large one runs
at 84.7 GB/s even with its multiplies replaced by plain loads (`bench-mv`). What remains
is the hand-out and end of the jobs ([D43](#d43), [D44](#d44)).

<a id="d47"></a>**D47 - The beta/alpha product keeps its own job (2026-12-10).** A pass hands
out about 545 jobs, and each costs a few microseconds to start and end ([D46](#d46)).
The one pair of products left that read the same input, have one weight format and one
row length and do not wait for each other is the qkv/gate product of a linear-attention
block (26.7 MB) and its beta/alpha product (64 rows, 139 KB). Both went into one job
(`prod_multi` with the post-op of qkv/gate, which leaves the beta/alpha rows alone): 30
jobs fewer per pass, 73,568 to 67,298 product calls in 200 tokens, the same output. Three
rounds in rotated order: plain decoding 1.1% slower, drafted code 0.3% slower, the prompt
0.2% slower, Turkish 2.0% faster, the rest within 0.9%. The cycles of the linear blocks did not
change (8,906 and 8,871 million before, 8,880 and 8,891 after), and the time the threads
wait for each other rose from about 1,975 to 2,285 million: the small product had run on
fixed shares at the cost of an empty job, and at the end of a large product handed out by
chunks it lengthens the tail by about as much. Put first, it was no better. Fewer jobs
pay only where the job removed costs more than the tail it adds; no other pair qualifies
(q, k and v, and the two indexer products, already share a job; the rest wait for each
other or differ in format).

<a id="d48"></a>**D48 - Prompt batches of 128 (2026-12-10, chosen: long prompts).**
A prompt went 64 tokens a batch ([D38](#d38)). The expectation was that the experts read
their weights for about two tokens each in such a batch and would gain most from a larger
one. The count says otherwise: the tokens of a prompt choose alike, and in a batch of 128
about a third of a block's 256 experts are chosen, by about 11 tokens each. Their kernels
then run at about 230 GB/s of weights times activations, bound by the integer units, and a
larger batch reads a third fewer bytes (Q4_K 140 to 90 GB, Q5_K 166 to 108 GB on a prompt
of about 2,900 tokens) in about the same time. What a batch of 128 saves is the fixed cost
of a batch, half as often: the output layer for its last token (799 to 470 million cycles
on that prompt), the gaps between the jobs.

What had to grow: `TMAX` (128), the activation slots (1088), the segments and pairs a
product may have (`MAX_SEG` 1280, `MAX_PAIR` 2560: a batch's expert job has up to 2048
pairs), the workspaces (128 of them, about 90 MB more). Every result is the same bit for
bit; T-BATCH now also compares 100 tokens in one batch. While the other fiber has a
request, prompts keep batches of 32.

Measured in rotated order: the 2,900-token prompt 1.8%, 1.3% and 1.2% faster in three runs
of three rounds, with 100 tokens after it 1.8%; plain decoding, Turkish, drafted code
within 0.3%; generation with copy drafts 1.4%, 0.6% and 0.4% slower in the three runs (0.4%
on the median of all nine rounds; the same build with 64 and 5 MB of padding in place of
the larger slots was 0.4% slower too, so it is where the memory lies, not the batch).
Through the server, a prompt of 17,327 tokens (`tests/bench_long.py 8197 60000`, two
rounds alternating): 238 and 243 s (72.7 and 71.4 tokens/s) against 246 s (70.4) for the
build before, whose other round ran into load (299 s).

Two things learnt on the way. Where the activation slots lie in memory moves a pass by
several percent: the same slots placed last, after all other static data, made the prompt
8% and copy drafts 3% slower, and on huge pages of their own 2% and 3.5% slower, with
plain decoding 5% slower. They stay where they were. And the experts of a prompt are not
where its time could be won by reading less: all its products are bound by arithmetic.

<a id="d49"></a>**D49 - Checkpoints spread over the whole sequence (2026-12-10, chosen: long prompts).** The server's own timings (durations and token counts, no
content) of the agent framework's sessions on 2026-12-08: new sessions of 40,000 to 48,000
tokens took 600 to 740 s each, and found 0 or 3,072 tokens in the cache. A prompt that
shares only a part of a sequence goes back to a state checkpoint inside the common part;
one is taken every 256 tokens of a prompt and one at its end, and of the 16 kept the
oldest gave way. After a prompt of 48,000 tokens the checkpoints covered only its last
4,000, so a new session could not go back into the system prompt and tools it shares with
the session before.

Now `ck_victim` chooses which checkpoint gives way: the four most recent stay (the end of
the last prompt is where the next request most likely continues, or parts when the
template drops the reasoning of the last answer); of the others, the one whose loss
leaves the smallest gap between its neighbours. The twelve spread over the sequence. In a
simulation of the rule, after a prompt of 48,165 tokens a new session that shares the
first 11,600 goes back to position 9,984 instead of 0; after five more turns of 3,600
tokens, still to 9,984. T-SRV has the case: after a conversation of 7,100 tokens, a new
one with its system prompt (about 2,100 tokens) took 2,048 from the cache, where the build
before took none (with the first version of the case, 2.4 s instead of 28.3 s). Results
are the same bit for bit: going back to a checkpoint was already the path of every
request that parts from the sequence. The log line now also says how many tokens the
prompt shared with the sequence (`(2048 cached of 2140 shared)`), so the framework's
sessions show how much there is to gain without anything of their content.

Whether the framework's sessions begin alike (a system prompt with the date or a session
id near its start would not) is not known yet; the log line will tell. The code after
`chat.s` keeps its place modulo 256 bytes (100 bytes of padding at the end of that file):
a shift of the code had moved speeds by about 1% before ([D43](#d43)).

<a id="d50"></a>**D50 - A pinned checkpoint where new conversations part (2026-12-10, after a look at the log line of [D49](#d49)).** On the afternoon of 2026-12-10 four new
sessions of the agent framework shared 16,346, 16,409, 16,361 and 16,367 tokens with the
session before (its system prompt and tools; the few tokens after them differ, as a date
or an id would), but went back to positions 9,984, 9,984, 9,984 and 13,568: the sessions
had grown to 40,000-60,000 tokens, and of the twelve checkpoints spread over them none was
left near the end of what the next session shares. 2,800 to 6,400 tokens were processed
again at the start of each, 40 to 160 s.

Now a prompt that parts from the sequence after more than 1,024 shared tokens and before
its own end is fed up to 128 tokens before the parting point; there a checkpoint is taken
and pinned (`ck_pin` in `gen.s`, a bit of its age), then the rest. `ck_victim` passes over
a pinned checkpoint and does not count it among the most recent. One pin per sequence: a
pin at most 1,024 tokens before the new one stays, as it serves both; else it is let go,
and the pinned bit is not read as an age when the file of kept conversations is read
again. The 128 tokens are there because the next session may part a few tokens earlier:
in a simulation of the four sessions' sizes (parting points spread over 64 tokens,
sessions growing to 40,000-60,000 tokens, 40 runs of five new sessions), pinning at the
parting point itself left 1,795 tokens to process again on average, where it is not
reached half of the time; 128 tokens before it, 546; without a pin, 2,159. The first new
session after a start has no pin yet.

T-SRV has the case: a conversation of 8,413 tokens, a second with the same system prompt
and a line of its own that grows to 14,427 tokens, and a third: it takes 2,707 of its
2,870 tokens from the cache, 128 before where the second parted, where the build before
took 2,560. With sessions that grow only to 19,000 tokens (four turns), the checkpoints
near the parting point had stayed anyway; the pin took 63 tokens more from the cache
(116.1 and 117.1 s for the first turns of three new sessions instead of 118.9 and 118.4
s, two rounds). Results are the same bit for bit: a prompt fed in two parts gives the
same state as in one (T-BATCH compares such splits byte by byte), and going back to a checkpoint was already the
path of such a prompt. The server now saves every request with `-L`
([usage](usage.md)), so the framework's prompts show where they part.

<a id="d51"></a>**D51 - A further draft only after one at least 0.95 probable (2026-12-10, under "try everything").** The draft head chains a second and a third draft only after
a draft of at least `sp_chain`, which was 0.90 since [D21](#d21). The values of the draft
rule were tried again with the updated block and the list of `-F`, through the server
(new code, a rewrite, a request close to an earlier answer, Turkish, English), two rounds:
a third draft from 75% or 85% of right first drafts instead of 80%; a chain from 0.85 or
0.95; a first draft from 0.50 or 0.60 instead of 0.55. Then three rounds in turning order
after a run to warm up: with 0.95, Turkish 29.1 tokens/s in each round (28.2 with 0.90),
the close request 38.1 (37.6), new code 33.1 (33.0), English 27.9 (28.0), the rewrite 56.9
(56.8). A third draft from 85%: Turkish +1.8%, the rewrite -0.5%; both together: the
rewrite -1.9%. 0.95 alone was adopted. Only a value in `.data` changes; what is generated
does not, as every draft is checked by the model.

<a id="d52"></a>**D52 - The ends of the last six prompts among the checkpoints (2026-12-10,
from the requests the server saved with `-L`).** The agent framework's 36 requests of the
evening of 2026-12-10 had one that repeated a conversation of 64,816 tokens up to 61,943
and went on from there: it went back to a checkpoint at 54,908 and processed 9,772 tokens
(307 s), 7,035 of them shared. The journal of the day has seven such requests that share
more than 20,000 tokens and found less, 13,184 tokens in all. The point where it parted
was just after the end of a prompt five turns back; of the sixteen checkpoints the four
most recent stayed ([D49](#d49)), and those are the end of the last prompt and the
checkpoints taken every 256 tokens while it was fed.

Now the checkpoint at the end of a prompt is marked (`ck_end`, a second bit of its age),
and `ck_victim` keeps the most recent checkpoint and the ends of the six most recent
prompts; the others spread as before, and a pinned one ([D50](#d50)) stays. A checkpoint
taken again in its place keeps its pin. The rules were replayed on the saved prompts (a
model of the sequences, the kept conversations and the checkpoints that gives the
cached counts the journal gave: 9,984 for the new session, 55,808 for the request above
against 54,908): 71,803 tokens to process instead of 76,073, the request above from
61,870. Keeping the four most recent as well: 70,011 here, but in a simulation of growing
sessions with pinned new sessions (40 runs) 776 tokens again at a new session's start
instead of 546; keeping one and six ends: 540 there, and with a branch in 3 or 10% of the
turns 104 or 182 tokens again per branch instead of 1,760 or 1,806. Sixteen checkpoints
are 63 MB each; 24 would have cost 3.5 GB more for less (69,336 tokens).

T-SRV has the case: a conversation of seven turns (9,088 tokens), then a request that
repeats it up to the third answer and asks something else: 3,906 of its 3,932 tokens
from the cache (the end of the third prompt), where the build before took 3,584. Results
are the same bit for bit: only which checkpoint stays changes.

The same requests show where new sessions part: a session's system prompt holds a line
that the other has not, at token 12,232; after it 3,016 tokens are again the same. What
comes after such a line cannot come from the cache. The new session of the evening took
533 s for 45,463 tokens, 9,984 of them from the cache.

<a id="d53"></a>**D53 - The checkpoint a parting request went back to is pinned (2026-12-11, continuing).** The journal of 2026-12-10 had the framework's prompts at 50,000 to
70,000 tokens of context processed at 39 to 46 tokens a second, against 77 below 10,000.
Measured on a server of its own, with ~1,750 tokens appended to a context in the cache,
prompt speed hardly depends on the context: 69 and 74 tokens/s after 2,000 tokens, 68.5
after 17,000, 66 after 59,000 (the base itself from 17,000 to 59,000 at 65.8). The
journal's lower figures came from two requests at a time (prompt batches of 32 while
another request runs) and from the other server on the machine; the attention of a token
is bounded by its 2,048 selected cells, and the indexer's scores and choice grow with the
context but stay small.

The same runs showed a request that changes the end of the one before (its last message
edited) twice. The first went back to 59,136 of 59,164 shared tokens; the checkpoint there
was already within the 128 tokens of [D50](#d50), so nothing was taken or pinned, and it
gave way to the checkpoints of the new end. The second, sharing 59,167, went back to
55,040: 4,127 tokens again, 93 s. Now, when the cache goes back to a checkpoint inside
those 128 tokens, that checkpoint is pinned. The second request then goes back to 59,136
too, 27 s. T-SRV has the case (a prompt of 6,672 tokens whose end is changed twice; at that
size the checkpoint stayed under the rule before as well, so the case guards the path, and
the run above shows the gain). Results are the same bit for bit.

<a id="d54"></a>**D54 - The lookup tables without the disk; the state placed at start (2026-12-11,
the goal: go on until nothing is left to try).** A profile of a prompt showed 3,000
of 111,000 million cycles in the n-gram section outside every job, though the work of
that section is small. A token reads 16 rows of 66 bytes from `per_layer_token_embd`
(10.6 GB, the second split file) and a row of `token_embd`, chosen by a hash of the last
three tokens, from the mapped file. For text nobody ran before the rows are not in the
page cache, and it does not keep them: 2.2 of 10.7 GB of that file were in it after
days. The file lies on ZFS with compressed records of 128 KB: 16 uncached rows one after
the other took 11 to 15 ms (`pread`, and as much through the mapping), the same rows
again 0.07 ms. 200 tokens of plain decoding had 2,200 to 3,000 major faults and 4,100 to
4,500 million cycles outside the timed sections, 8 ms a token; the first benchmark run
of a text was 14% slower than its repeats. Every earlier measurement here repeated its
texts and did not see it; the framework's text is always new.

Three changes, results the same bit for bit (state checksums; T-BATCH now compares the
logits with `-P` too):

- `ple_gather` asks for the pages of its 16 rows first (`madvise(WILLNEED)`), then reads
  them; the embedding row and the gather of every token of a batch run through `tok_par`
  on the worker threads (`embed_tok`). Uncached, 16 rows took 6 ms instead of 15 in a
  test, and the cycles outside the sections fell by half.
- `-P` copies both tables into private memory at start (`tab_local`, a row job over
  pieces of 1 MB; 10.5 GB, start-up 15 to 35 s instead of 5). Each piece's pages of the
  file are given back at once (`MADV_PAGEOUT`; pages another process maps stay): read
  through the mapping, they had filled 8.5 GB of one node, and what was allocated later
  landed on the other.
- A pass of 16 tokens runs once at the end of `model_localize` and is forgotten
  (`model_reset`): state sets, workspaces and caches are first written by the threads
  that use them. Without it, with the tables taking their memory first, linear attention
  ran 9 to 25% slower in drafted decoding (its state on the wrong node), and the first
  build with `-P` lost 4% there; with it, linear attention is 2.5% faster than before,
  with or without `-P`.

Measured against the build before (f6416b5), order turning each round. Text that is new
in every run (random words; a prompt of ~2,700 tokens, 200 tokens of plain decoding),
three rounds, medians, million cycles: prompt 97,445, with the first change 82,476
(-15%), with `-P` 80,020 (-18%); plain decoding 26,500, with `-P` 25,696 (-3.0%). The
usual workloads with the table out of the page cache, four rounds: drafted code -4.4%
and -4.3% (`-P`), plain decoding -1.7% and -2.0%, the prompt -4.8% and -4.7%. Through
the server with `-M -F`, three rounds of five requests on a fresh server each: with
`-P` English 28.1, 28.1, 28.0 tokens/s, new code 33.4, 33.3, 33.3, the rewrite 57.3,
57.6, 57.2, the close request 38.2, 38.2, 38.3, Turkish 29.3 three times; the build
before 20.7, 27.4, 57.0, 34.0 and 21.2 on first contact and 26.9, 32.1, 56.9, 37.7 and
28.3 once its rows were cached; the new build without `-P` 27.5, 33.0, 56.9, 38.0 and
29.2 (medians).

`-P` costs 10.5 GB of memory that the page cache cannot take back, so it is an option;
the unit of the development server uses it. Not built: reading the rows of the next
token while the pass still runs (they are known only when it is sampled), and a table
on a dataset with small uncompressed records (needs the administrator; `-P` makes it
unnecessary).

Also measured on the way and dropped (E43): the absolute values of a Q8_0 step computed
once for the activations of `kern_q8r_m` gave nothing (prompt -0.07%, drafted code
+1.5%); that kernel is bound by its two multiplies per 16 values.

<a id="d55"></a>**D55 - Float rows once for all their activations (2026-12-11, the goal: until nothing is left to try).** `kern_float`, the kernel of the tensors without one of
their own (f32, f16, bf16: the hyper-connection mixers and the routers), unpacks a row
onto the stack and takes its dot product with one activation. In a batch the product
runner called it for every activation, so a row of 8,192 values was unpacked 128 times
in a prompt batch; the quantized types have had kernels for several activations since
[D18](#d18). In the profile of a prompt the float types took 7,511 of 111,472 million
cycles. `kern_float_m` unpacks the row once and multiplies it with up to 32 activations,
with `dot_f32` as before, so every result is the same bit for bit (state checksums).

Measured against [D54](#d54)'s build, both with `-P`, four rounds, order turning: a prompt
of 2,700 tokens 108,554 million cycles against 110,794 (-2.0%; every run of the new build
below every run of the old), drafted code -0.5%, plain decoding -0.1%. A first run of
three rounds had plain decoding 0.8 to 1.4% slower in two rounds; two layouts measured
again over four rounds gave +0.1% and +0.2% (the kernel is not on that path; the code
after `mv_begin` and after the new kernel is padded to move by 512 bytes in all).

Not adopted on top: an f32 row multiplied where it lies instead of copied to the stack
first (prompt -2.0%, drafted code -0.8%, plain decoding -0.1%, against -2.0%, -0.5% and
-0.1% without it: the copy of a row that is in the first-level cache costs nothing that
can be told apart here).

<a id="d56"></a>**D56 - The 512 best pools in two passes over the scores (2026-12-11, the goal: until no improvement is left).** Measured for the first time where the agent framework
works: three of its requests, saved with `-L`, with contexts of 64,816, 65,048 and 71,764
tokens. Their state was computed once and kept in a file (`-k`); a test server reads the
file and generates the next 200 tokens of each (the framework stops after 51, 190 and 83),
so a build is measured in a minute, on timings alone (`tools/replay.py`). Plain decoding there costs 137
million cycles a token against 124 in a short context; full attention is 28 of them.

Of those 28, the choice of the 512 best-scoring pools (`qsa_sel`) took 3.6: a radix
select with one byte a pass, each of its four passes and the listing pass reading all
16,000 to 18,000 scores of each of the ten blocks, on one thread when the pass has a single
token. Now one pass counts all scores by 11 bits of their pattern (bits 30 to 20; scores
are not negative), the scores of the bucket that holds the 512th are gathered (a few
hundred), the remaining 20 bits are found among those alone, and the listing pass skips
four scores at a time while none reaches the threshold. The same pools are listed in the
same order: the state after a prompt of 17,000 tokens and 60 new tokens is the same bit
for bit with and without drafts, and the three requests give the same tokens.

Three rounds, order turning, against [D55](#d55)'s build: plain decoding 43,822 million
cycles for the 324 tokens against 44,450 (-1.4%; every run of the new build, 43,533 to
43,857, below every run of the old, 44,310 to 44,584), with drafts 22,548 against 22,765
(-1.0%; 22,531 to 22,593 against 22,616 to 23,025). The choice is now 1.6 million cycles
a token. A prompt of 17,000 tokens with 60 new tokens from the command line: 598,150
million cycles against 615,019 (one run each). The standard workloads, three rounds:
drafted code -0.6%, a prompt of 2,700 tokens -0.3%, 100 tokens after it -0.4%, plain
decoding in a short context +0.1%.

Not adopted, measured in the same way: the pooled keys spread over the two sockets page
by page (`mbind`, interleaved) with each socket's threads scoring the pools of its own
pages, a prefetch of the next page of keys, and both together. The score job reads 88 MB
a token there (the keys of all pools of ten blocks) and takes 6 million cycles; single
runs with both changes had shown 3.8, but over three rounds the job took 1,390 to 1,982
million cycles for the 324 tokens with them and 1,987 to 2,056 without, the totals
differed by -0.9% with step timers in the build and +0.3% without, and prefetch alone or
spreading alone gave -0.3% and +0.5%: inside what the runs differ by among themselves on
a bus shared with another server.

<a id="d57"></a>**D57 - The draft head follows the conversation (2026-12-11, the goal: until no
improvement is left).** The draft head computes 65,536 rows of the output layer
([D40](#d40)): the tokens of a list, then the lowest ids ([D41](#d41)). A token without a
row is never drafted, and every such token ends a chain of drafts. Counted on the requests
of the agent framework saved with `-L` (38 pairs of a request and the next one of its
conversation; counts only): of the 4,813 tokens the model wrote between them the head
held 92.6%. The tokens it lacked are names, identifiers and words of the conversation
itself: a prompt there holds 366 to 566 distinct tokens without a row, and with those
the head would have held 99.7%.

So the last 2,048 rows of the head (`MTP_DYN`) are given, in turn, to the tokens of each
prompt the server receives that the head does not hold (`mtp_follow`, called where the
prompt is matched against the sequence): the row is copied from the output layer as the
products read it, the token that had the row leaves the head, and a bitmap says what the
head holds. The rows given up are the highest of the fill ids. A second conversation
brings its own few hundred tokens and finds the rows of the first still there. Nothing
but the drafts changes: a draft is kept only when the model's own pass gives the same
token, as before. The server's tests run with it (T-SRV); the comparison with plain
decoding (T-SPEC) runs on the command line, which calls it since [D58](#d58)'s commit.

Measured with [D56](#d56)'s method, the three requests in contexts of 64,816 to 71,764
tokens, four rounds, order turning: with drafts 22,027 million cycles for the 324 tokens
against 22,614 (-2.6%; every run of the new build, 21,920 to 22,097, below every run of
the old, 22,544 to 22,686), 8.92 s against 9.15 s; plain decoding 43,894 against 43,830
(two rounds: unchanged, it has no drafts). The server's five standard requests, whose
short prompts bring almost no token the head lacks, three rounds: 28.1, 33.3, 57.8, 38.4
and 29.3 tokens per second against 28.1, 33.3, 57.9, 38.5 and 29.4.

For comparison, a longer list instead (not adopted; a list made from the server's own conversations is also not something to put into the repository): the list with every
token of the saved answers added gave -2.7% in the same test, but made only from the other
conversations than the one tested it gave -1.2% on the request with 190 new tokens and
nothing on the two short ones. What an answer needs is in its own conversation.

<a id="d58"></a>**D58 - A conversation switch copied on all threads (2026-12-11, the goal: until no
improvement is left).** The agent framework works in several conversations at once: of
its 41 requests of an evening, 17 continued another conversation than the request before
(the journal's "went back to a kept sequence"). Each such request keeps the current
sequence and brings the other back ([D25](#d25)): the caches indexed by position (1.56 GB
at 65,000 tokens) and the checkpoints in use (up to 16 of 63 MB), copied out for one
conversation and in for the other with `rep movsq` on the main thread, about 5 GB.

`par_copy` does a copy of 4 MB or more as a row job in pieces of 1 MB on all threads;
`ctx_save`, `ctx_load` and the checkpoint copies of `park_save` and `park_load` use it.
The bytes are the same.

Measured with [D56](#d56)'s method, where every one of the three requests comes back to
a kept conversation of 64,816 to 71,764 tokens (the first into an empty server, the
others while another conversation of that size is kept), three rounds, order turning:
the time until the prompt is processed (48, 24 and 84 new tokens) is 1,069, 756 and
1,617 ms against 3,373, 2,043 and 2,918 ms; generation is unchanged (21,953 million
cycles against 22,061). The 756 ms hold the batch of 24 tokens as well, so the switch
itself is below half a second, where it was a second and a half.
The standard workloads from the command line, three rounds: drafted code +0.4%, plain
decoding +0.1%, a prompt of 2,700 tokens -0.2%.

With this commit `gen` on the command line gives its prompt to `mtp_follow`
([D57](#d57)), so that T-SPEC compares drafts of a head that has taken up rows with plain
decoding.

<a id="d59"></a>**D59 - Float rows in groups (2026-12-11, the goal: until no improvement is
left).** Three quarters of the time the agent framework waits is the processing of new
prompt tokens (the journal of an evening: 1,979 s for 88,981 tokens, 527 s of generation),
so the prompt was looked at once more, by weight type. The float matrices (the router of
the experts, f32, 256 rows of 2,048; the indexer's projections, bf16, 128 and 512 rows)
took 5,440 of 109,951 million cycles of a 2,700-token prompt, 1,400 cycles for a dot
product of 2,048 values that needs 400. A product below 4 MB is given out in fixed shares
of eight parts each, one or two rows a part for these matrices; `kern_float_m`
([D55](#d55)) unpacked its row and went through the activations of the batch for it, and
128 activations of 2,048 values are 1 MB, far more than the second-level cache holds.

Now a product with a float kernel and at least 16 activations a segment (a prompt batch)
is given out as one chunk a thread, whole (about 11 rows of the router). The kernel
unpacks up to 128 KB of rows, half of the second-level cache, and multiplies every
activation with all rows of the group while the activation lies in the first-level cache,
two rows at a time (`dot2_f32`): the two sums wait for their own additions only, so the
multiplier works every cycle. Every product is computed with the operations of
`dot_f32` in its order; the state after the prompt is the same bit for bit.

By type, that prompt: f32 2,733 to 1,862 million cycles, bf16 2,714 to 2,308. Three
rounds, order turning, against [D58](#d58)'s build: the prompt 107,153 million cycles
against 108,555 (-1.3%; 106,900 to 107,936 against 108,485 to 108,592), drafted code
-0.3%, the prompt with 100 tokens after it -0.6%, plain decoding in a short context
0.0%. A first form that gave every product with several activations out in chunks, the
two to four of a round of drafts too, made the prompt 0.9% faster and drafted code 0.8%
slower; hence the limit of 16.

Tried on top and left out: asking for the next activation ahead (no change), and
treating denormal numbers as zero as a test (no change, the same state: there are none).
`bench-mv -b 128` shows these products slower with the new kernel (1.50 against 1.30
million cycles for the router): its activations lie side by side, those of a prompt lie
in the workspaces of their tokens. The prompt decides.

<a id="d60"></a>**D60 - Smaller chunks at the end of a job (2026-12-11, the goal: until no
improvement is left).** The main thread waits 6% of a prompt for the last thread of a row
job (6,139 of 107,269 million cycles on the 2,700-token prompt), and every other thread
waits its share. For a single token that wait costs nothing: the products run at the speed
of the memory bus, and when a thread is done the others get its part of the bus (eight
chunks a thread instead of four changed nothing, see above). A prompt batch is different:
its products are bound by arithmetic ([D48](#d48)), and a chunk is long there (48 rows of
a Q8_0 matrix with 128 activations are 0.75 ms), so a thread that has finished its last
chunk is lost for up to that long.

For a row job with 16 or more activations a segment the chunks are now guided
(`dyn_worker`; the job says so in the upper half of the chunk size): a thread takes a
32nd of the rows that are left on its node, at most the chunk of before and at least a
quarter of it. The first chunks are as they were; the last ones are a quarter as long,
and the threads end closer together. Smaller last chunks cost more than they give: every
chunk takes the activations of the batch through the caches again.

One run each on that prompt, the state always the same: the rule as adopted 105,846 and
106,091 million cycles against 107,269 and 107,289, the wait 4,140; a 16th and at least an
eighth 105,717; a 32nd and at least an eighth 106,926; a 64th and at least an eighth
108,125; a 32nd and at least a 16th 107,249; a 16th and at least a quarter 106,448. Three
rounds, order turning, against [D59](#d59)'s build: the prompt 106,239 against 107,451
(-1.1%; 105,778 to 106,325 against 107,204 to 107,451), with 100 tokens after it -1.2%,
drafted code and plain decoding 0.0%.

<a id="d61"></a>**D61 - Small matrices of a batch in one piece a thread (2026-12-11, the goal: until no improvement is left).** [D59](#d59) gave the float matrices of a prompt batch out
as one chunk a thread, because a part of a fixed share was one or two rows and each part
went through all activations of the batch. The same holds for every matrix below 4 MB
(`mv_static`): the keys and values of attention, the shared expert, the stream mixers'
down and up matrices, 1 to 2 MB of Q8_0 each. A share of 21 rows of 2 KB comes in eight
parts of two or three rows; a part is 90 thousand cycles of arithmetic with 128
activations, and for it the 128 quantized activations, 300 KB, come through the caches
once more.

The rule of [D59](#d59) now reads without the kernel: a product with 16 or more
activations a segment is given out as one chunk a thread (not more rows than stay in
the second-level cache, as before), with the guided end of [D60](#d60). A round of
drafts, two to sixteen activations, keeps the fixed shares: its activations fit the
caches, and its small products gain from the parts ([D59](#d59)'s first form).

One run each on the 2,700-token prompt, in alternation: 104,222 and 103,950 million
cycles against 106,098 and 105,716; the Q8_0 products 53,023 and 52,849 against 54,828
and 54,702. Three rounds, order turning, against [D60](#d60)'s build: the prompt 104,324
against 106,802 (-2.3%; 103,953 to 104,513 against 106,003 to 107,061), with 100 tokens
after it -1.6%, drafted code -0.2%, plain decoding 0.0%; the state the same. With D59 and
D60 a prompt is 3.9% faster than this morning (108,555). Through the server, the prompt
of 17,327 tokens of [D48](#d48) (`tests/bench_long.py 8197 60000`, one run): 218.1 s,
79.4 tokens per second, where it was 238 to 243 s.

Tried on top and left out: the guided end for every chunked job of a batch of 16 tokens
or more, the experts' job too (which has about 11 activations a segment and so falls
outside the rule): 106,045 and 103,233 against 104,181 and 105,226 in alternation,
nothing that shows.

<a id="d62"></a>**D62 - The draft block's caches without its attention (2026-12-11, the goal: try everything that may gain speed).** After every pass `mtp_fill` writes the keys and values
of the pass's tokens into the attention cache of the draft block (block 40), so that later
drafts attend to them. It did so by running the block's whole attention half
(`full_attn`): the products for q, k and v, the indexer's key and query, the scores of the
pools, the choice of the cells, the scores of the cells, the softmax, the sum of the
values and the output product. Only what fills the caches is needed there: k, v, the
indexer key, the norms and rotation of `attn_tok` and the pooling of `qsa_pool`. The
attention itself is computed when a draft is made (`mtp_draft`), on the draft's own
input; the output of `mtp_fill`'s attention was read by nobody.

`full_attn` now ends after the caches are written when `mtp_fill` calls it (`at_fill`).
Per pass that is 26 MB of weights less to read (the q and output matrices) and, in a long
context, a round of scores over all pools less. The drafts are the same (144 made and 137
accepted on the code prompt, 1,122 of 1,559 on the framework's requests) and so is the
state.

The timers of a pass do not contain `mtp_fill`, so the cycle counts of the standard
workloads show nothing (three rounds: within 0.4%); the time of generation does. The
three requests of [D56](#d56) in contexts of 64,816 to 71,764 tokens: plain decoding,
four rounds, 16,480 ms for the 324 tokens against 16,808 (-2.0%; every run of the new
build, 16,352 to 16,527, below every run of the old, 16,736 to 16,894); with the
sampling the framework gets (temperature 1.0, top_k 20, top_p 0.95; four seeds, 1,510
tokens), three rounds, 46,936 ms against 47,802 (-1.8%).

Learnt for the measuring: 13% of the time of generation lies outside the passes (the
draft block's steps, the sampler, `mtp_fill`), and the cycle counter of the passes is
blind to it. For anything there the measure is the server's own time of generation.

<a id="d63"></a>**D63 - The sampler asks the tool grammar about few tokens, and scans eight logits at a
time (2026-12-11, the same goal).** With the timers of a pass blind to everything outside
it ([D62](#d62)), a build with timers around the steps of `gen_next` showed where the
other 13% of the framework's generation went: `sample` took 6.7% of it. The framework
sends its tool list with every request, so every token is sampled under the reader of
the tool grammar ([D37](#d37)). In free text the reader allows nearly every token and
the list of k = 20 candidates fills at once; from then on a token is put to the reader
only when its logit is above the smallest candidate. Inside a tool call (after
`<function=`, between parameters, where a tag must close) fewer than 20 tokens are
allowed at all: the list never fills, and all 248,320 tokens of the vocabulary were put
to the reader, each with a copy of the reader's state and a walk through the token's
bytes: about 20 million cycles for one token, a seventh of a pass.

Two changes in `sample_from`, neither of which changes which token is taken:

- **The first byte first.** Before a token is sampled inside a tool call, `tg_first`
  asks the reader about each of the 256 byte values in the state it is in, and keeps the
  answers as a set of 256 bits. A token whose first byte the reader refuses cannot be
  allowed, and is dropped by one lookup in a table of the first byte of every token
  (`tok_fb`, built at the first use) and one bit test; only the others go to the reader
  as before. The special tokens (the closing tag of a call) are not filtered.
- **Eight logits at a time.** The scan compared the logits one by one with the largest
  so far (temperature 0) or with the smallest of the k candidates. It now compares eight
  with one `vcmpps` and goes on while none is above; a group with one that is goes the
  old way, in the old order. Alone this gained nothing measurable on the framework's
  requests (47,911 ms against 47,773) and about 0.6% without tools.

The three requests of [D56](#d56) with the sampling the framework gets (temperature 1.0,
top_k 20, top_p 0.95; four seeds, 12 requests, 1,510 tokens), three rounds, both changes
of today together: 44,357 ms against 47,722 (-7.1%; runs 44,206 to 44,605 against 47,552
to 47,824), which is 34.0 tokens a second where it was 31.6. The filter alone, two
rounds on a build without [D62](#d62): -5.4%. At temperature 0 with the tools: 8,738 ms
for the 324 tokens against 8,904 (-1.9%, 37.1 tokens a second). The same tokens, the
same drafts (1,122 of 1,559 accepted) and the same answers in every run: content, names
and arguments of the tool calls and the reason of the end, compared by a hash. The
standard workloads do not sample under a grammar and did not move (drafted code +0.1%,
plain decoding 0.0%, 100 tokens after a prompt +0.1%, three rounds; a prompt of 2,700 tokens 0.0%, six rounds).

For the test the engine has a switch, `-G`, with which the sampler takes none of these
short cuts. T-SRV sends seven requests (tool calls with `auto` and `required` at
temperatures 1.0 and 1.3, tools at temperature 0, plain text at 1.0, 0.7 with top_k 60,
and 0) to the server as it is and to one started with `-G`, and the answers must be the
same.

<a id="d64"></a>**D64 - The tool of a call is looked up once (2026-12-11, the same goal).** With
timers around the steps of the server's loop over the tokens, the generation of the
framework's requests after [D63](#d63) divided like this: the passes 93.4%, the draft
steps 3.1%, `tool_expect` 1.2%, the sampler 1.2%, `mtp_fill` 0.8%. `tool_expect`
([D27](#d27)) writes, before every token of a tool call, the text the tool list fixes
next; for that it needs the tool whose name the call carries. It found it anew for every
token: `js_get` for `"tools"` from the start of the request document, past the messages
of the conversation (several hundred kilobytes in a long one), and then through the
tools to the one with the name.

The first tool of the request and the tool named before a given `>` of the call are now
kept while the call is written (`ex_t0`, `ex_tk`, `ex_tt`, per request, cleared where a
call begins). The expected text, and so the drafts, are the same: 1,122 of 1,559
accepted, as before.

The requests of [D56](#d56) with the framework's sampling, three rounds: 43,979 ms for
the 1,510 tokens against 44,525 (-1.2%; runs 43,941 to 44,046 against 44,306 to 44,734),
the same answers.

<a id="d65"></a>**D65 - The first bytes of sixteen tokens at a time (2026-12-11, the same goal).** What
was left of the sampler after [D63](#d63): where fewer tokens may come than the sampler
wants candidates (after `<function=`, where a tag must close), the list of candidates
never fills, so the logits cannot rule a token out and every token of the vocabulary
came to the test of its first byte, one by one: about a million cycles for such a token.
The test now takes sixteen tokens at a time: their first bytes from `tok_fb`, the bit of
each in the set of [D63](#d63) by two `vpshufb` (the byte of the set by the upper five
bits, the bit in it by the lower three), and one `vptest`; a group in which no byte is in
the set is passed over, any other goes the old way from its first token. At temperature
0 the first byte is asked before the reader as well.

Three rounds with the framework's sampling: 43,505 ms against 43,899 (-0.9%; runs
43,440 to 43,583 against 43,847 to 43,975); at temperature 0 with the tools, two rounds,
8,543 ms for the 324 tokens against 8,609 (-0.8%). The same answers and drafts. With
[D64](#d64), against the build of [D63](#d63): 34.7 tokens a second with the framework's
sampling where it was 34.0, and 37.9 at temperature 0 where it was 37.1.

The standard workloads sample under no grammar and call no tool; with both changes,
against [D63](#d63): plain decoding -0.1% and 100 tokens after a prompt +0.1% (six
rounds), drafted code -0.3% and a prompt of 2,700 tokens +0.3% (three rounds).

<a id="d66"></a>**D66 - The pool scores of a long prompt (2026-12-11, the same goal).** Yesterday's
requests of the framework spent 5,296 s in prompts and 2,862 s in generation, at a mean
context of 51,000 tokens, so a long prompt in a long context became a measure of its own:
5,000 characters of this repository's text as a new message at the end of each of the
three conversations of [D56](#d56), 4,330 tokens at 65,000 to 72,000 (`tools/replay.py
prompt`; `sample` is the measure of [D63](#d63), now in the tool as well). There the
weights take three quarters of the time as everywhere, and attention 23%; in attention
the largest single piece was not the attention itself but the indexer: `score_job`, the
score of every pool for every token of the batch ([D26](#d26)), 11,455 of 153,700 million
cycles (7.4%), more than the scores of the cells a token attends to (5,000) and the sum
of their values (6,950).

Two reasons. For every pool the job went through all 128 tokens of the batch, and their
indexer queries (2 KB each) lie in the tokens' workspaces, which are a multiple of 8 KB
apart: on the same lines of the first- and second-level caches, so the 256 KB of queries
came from the third level again for every pool. And the four heads of a score were
computed one after the other, each with two sums: the additions of a head waited for each
other (three cycles a step) while the multiplier, the port that binds, stood idle two
cycles of three.

Now `full_attn` copies the queries of the batch side by side (after the score buffers),
the job goes through its pools once for every 8 tokens (16 KB of queries, which stay in
the first-level cache with the 32 KB of keys of a call passing through), and the four
heads are computed together, with the same two sums each and the same order of every
addition. The state is the same (checksum of a prompt of 8,100 tokens, the suite).
The job: 11,455 to 6,074 million cycles with the groups alone, 3,964 with the heads
together (groups of 4: 3,938; of 16, before the heads: 6,977).

Three rounds, order turning: the long prompts 56,880 ms against 59,563 (-4.5%; 56,815 to
56,927 against 58,814 to 59,729), 76.1 tokens a second where it was 72.7; attention
28,576 against 35,896 million cycles. Generation in those contexts scores the pools for
one to four tokens a pass and gains little: with the framework's sampling, four rounds,
43,292 ms for the 1,510 tokens against 43,533 (-0.6%; 42,979 to 43,507 against 43,352 to
43,574), the same answers; plain decoding there 16,218 ms against 16,286. The standard
workloads (contexts of at most 2,800 tokens, where the indexer has few pools to score):
drafted code 0.0%, plain decoding -0.2%, 100 tokens after a prompt -0.3%, the prompt
-0.2%. Through the server, the prompt of 17,327 tokens of [D48](#d48), one run each: 213.6 s
(81.1 tokens a second) against 219.8 s (78.8).

<a id="d67"></a>**D67 - The sum of the values, converted once and two heads a pass (2026-12-12, the same
goal).** After [D66](#d66) the largest piece of attention on a long context that is not a
product with weights was the weighted sum of the values (`attn_v_job`): for a token, 2,051
cells of the cache, 8 heads that share one V, a slice of 32 dimensions a row of the job.
It gathered the half floats of the slice and then went over the cells once for each head,
converting them inside the sum: 4 conversions, 4 products and 4 additions a cell.

A timer inside the jobs and a small program with the kernels alone on one core (weights
in the first-level cache) gave the reading. This processor loads 32 bytes a cycle: a
256-bit load takes both halves of its two load ports, so a sum with one operand in memory
a product is bound by its loads as soon as anything else is loaded with it, not by the
multiplier; and a conversion from half floats costs about a cycle too. The kernels alone:
9.2 cycles for a cell and head of the sum as it was, 5.7 with the slice converted once
to floats and the heads from there, 4.5 with two heads a pass (the two share the loads
of the values: 5 loads for 8 products where 5 served 4), where the multiplier alone
would allow 4.

So the job now converts the slices of 64 cells at a time into floats on its stack and
adds them up for two heads together, the sums of the 8 heads kept beside them between
the chunks of cells. Every head still adds its cells in order, each product as it was:
the state is the same (a prompt of 8,100 tokens, the suite).

Three rounds, order turning, the long prompts of [D66](#d66): 55,814 ms against 56,997
(-2.1%; 55,415 to 56,552 against 56,191 to 57,301), attention 25,875 against 28,482
million cycles; with the conversion alone it was 55,990 (attention 26,385).

Generation in those contexts, three rounds: with the framework's sampling 42,804 ms for the 1,510 tokens
against 43,116 (-0.7%; 42,729 to 42,858 against 42,941 to 43,280), the same answers;
plain decoding there 16,215 ms against 16,347 (-0.8%); with drafts at temperature 0, two
rounds, 8,442 ms against 8,552 (-1.3%), 38.4 tokens a second where it was 37.9. The
standard workloads, whose contexts of at most 2,800 tokens take the same sum over every
cell: the prompt -1.1%, 100 tokens after a prompt -1.5%, plain decoding -0.2%, drafted
code +0.05%. Through the server, the prompt of 17,327 tokens, two runs each: 210.1 and
214.5 s against 214.2 and 223.3.

Tried with the same reading and left out. The delta rule of a batch
(`delta_job_b`, 2.7% of a long prompt and 5.7% of generation) reads a row twice for a
token, once for its product with k and once to update it; taking the next token's
product inside the update (64 loads a row and token instead of 80) changed nothing in
three rounds, prompts 55,927 ms against 55,841 and generation 42,696 against 42,770:
that job waits for its rows from memory and for its stores. Float rows of a batch four
at a time instead of two (10 loads for 8 products instead of 12): the kernel 3.3% faster
by its own timer, 0.1% of a prompt. The scores of the cells (`attn_score_job`) are at
their bound, 320 loads for the 256 products of a cell and group; converting its keys
inside the first pass would save 5% of it by the kernel alone, 0.15% of a prompt, and
was not built. The integer kernels of the weights load 16 bytes at a time and are bound
by the multiplier ([D24](#d24)).

<a id="d68"></a>**D68 - The values of four Q8_0 blocks interleaved (2026-12-12, the same goal).** Half the
time of a prompt is the Q8_0 product (`kern_q8r`), and [D24](#d24) had taken it to be
at the multiplier's bound. A small program with the step of the kernel alone on one
core, its 256 weights and the activation in the first-level cache, says otherwise. The
operations of a step, each given inputs that are ready (32 integer multiplies, 32 sign
and absolute operations, the adds, 48 loads, the float part), run in 35 cycles, which
is the multiplier's bound of 34. The step as it is, each operation waiting for the one
before, takes 51. Without what follows its last multiply it takes 41; with the six
`vphaddd` that form the sums of the 8 blocks 48; with the conversion, scale and float
add after them 51 to 56. Three more dependent float adds at its end (9 cycles of
waiting, no other cost) make it 4.5 to 8.6 cycles longer. So the step is bound by how
long its end waits on its last multiply: my reading is that the operations waiting
there fill the processor's window (54 waiting operations) and hold back the loads of
the next step. Other orders of the same instructions (the multiplies of a block
placed up to three blocks after its loads, the adds later) changed nothing.

What shortens the end: the sums of the blocks without horizontal adds. The private
copy of a Q8_0 row now holds the values of every four blocks interleaved, four values
of each in turn, and the quantized activation of such a product comes in the same
order (`act_q8r`). A vector of 16 values then holds four of each block, and
`vpmaddubsw` and `vpmaddwd` leave one sum per block in its four places: the sums of
8 blocks are six plain adds (6 operations and 3 cycles where the horizontal adds were
18 and 9). The pairs a multiply adds are the same pairs of a block and all sums are
integers, so every result is the same bit for bit (state checksums of 20 plain tokens,
60 drafted tokens and a prompt of 8,100 tokens; the suite). The step alone: 46.8 to
47.5 cycles against 51.0 to 52.2, four alignments each.

[D24](#d24) had tried this order and found the same speed (6.36 against 6.23 to 6.42
cycles a block and activation, one thread, eight activations on a tensor in the
second-level cache). Repeated with the builds before and after this change (one
thread, the 139 KB tensors of `ssm_beta_alpha`, `bench-mv`, three runs each in
alternation) the same measurement gives 6.5 to 6.9 cycles before and 6.1 to 6.4 after
with 8 activations, 6.7 to 7.0 and 6.5 to 6.6 with 32. Runs of one build lie up to 5%
apart there (the server is shared), about as far as the two builds. Why it showed
nothing in D24 I cannot tell; the kernel's surroundings have changed since. Prompts
with all threads, in rounds that alternate, decide.

A build with only the adds replaced (wrong results, for its timing) ran the prompt of
2,700 tokens 1.6% faster. The change itself, rounds in alternation with the order
turned every round. The standard workloads, three rounds: the prompt 100,202 / 100,426
/ 99,961 million cycles against 103,369 / 102,414 / 104,214 (-3.1%), 100 tokens after
it -1.9%, drafted code -0.7%, plain decoding -0.3%; the states the same. The change
moves the code that follows by 256 bytes, so a control ran beside both: the build
before with its code moved by the same 256 bytes and its kernel unchanged. Three
rounds, medians: the prompt 105,209 before, 105,389 the control (+0.2%), 102,513 the
change (-2.6%); 100 tokens after it 117,745, 117,627 (-0.1%), 114,916 (-2.4%). Where
the code lies is not what gained.

A new message of 4,330 tokens at the end of three conversations of 65,000 to 72,000
tokens, three rounds: 54,461 / 54,484 / 54,522 ms against 55,501 / 55,914 / 55,812
(-2.2%, 79.5 tokens a second); all products together 118.9 thousand million cycles
against 122.7. Generation in those contexts: with the framework's sampling 42,182 /
42,194 / 42,202 ms against 42,456 / 42,570 / 42,750 (-0.9%), the answers the same; at
temperature 0 without drafts 16,078 against 16,070 on average (nothing); with drafts,
six rounds, medians 8,384 against 8,464 (-0.9%, 38.6 tokens a second). A prompt of
17,327 tokens through the server, a run each: 209.7 s against 217.0 (82.6 tokens a
second). `make check` passes. An independent review of the change found no defect.

What is left of the step: 47 cycles where the multiplier allows 34. The float part of
the sums put off to the end of the row took the step alone to 44.7; not built yet.


<a id="d69"></a>**D69 - A Q8_0 kernel for rows that are in a cache (2026-12-12, the same goal).** In a batch
of a prompt a thread reads the rows of a chunk from memory once, with four activations
(`kern_q8r_m`), and multiplies them with each of the other 124 from the second-level
cache, a pass each ([D24](#d24), [D59](#d59) to [D61](#d61)). Those passes ran the
kernel that is made for reading from memory. The program with the step alone
([D68](#d68)), medians of twelve runs: the four prefetches of a step cost 2 cycles
where nothing has to be fetched (47.1 cycles a step with them, 44.9 to 46.1 without);
and with the float part of a step (the conversion of its eight sums, the multiply by
the scales, the add to the sum of the row) placed after the fourth block of the next
step, where no later instruction waits behind it, the step takes 44.0 (45.3 with the
prefetches). After the first, third or fifth block makes no difference; put off to the
end of the row it gains nothing (45.2).

`kern_q8r_c` is the kernel without the prefetches and with the float part one step
late. Before the first step of a row that part adds 0 times 0, after the last step it
runs once more; the sums and their order are those of `kern_q8r`, so the results are
the same bit for bit (state checksums as in D68; the suite). `mv_rows` takes it for
the passes of a Q8_0 segment after the first when the rows of the call are 131,072
bytes or fewer together (a chunk has at most 98,304); longer parts, which the first
pass does not leave in a cache, and products of one activation keep `kern_q8r`.

Rounds in alternation, the order turned every round, against the build of D68. The
standard workloads, three rounds: the prompt of 2,700 tokens 97,262 / 98,111 / 96,361
million cycles against 101,265 / 100,958 / 99,870 (-3.7%), 100 tokens after it -2.6%,
plain decoding the same (24,552 against 24,550). Drafted code read +1.0% in those
three rounds, one run of 15,101 among them; five more rounds, with a control beside
them that has the new code and never takes it: 12,842 the change, 12,871 before, 12,877
the control (medians), and with the model's own draft block 14,949, 14,928, 14,968.
Nothing moved there.

A new message of 4,333 tokens at the end of three conversations of 65,000 to 72,000
tokens, three rounds: 53,552 / 52,670 / 53,204 ms against 54,478 / 54,667 / 59,708
(the last of those was disturbed: three times the waiting of the others; medians
-2.7%, 81.4 tokens a second); all products together 115.1 thousand million cycles
against 119.3. Generation in those contexts: with the framework's sampling, five
rounds, 41,926 ms against 42,249 (medians, -0.8%; one run of the change at 43,651), the
answers the same; at temperature 0 without drafts 15,937 against 16,278 (medians of
three); with drafts, four rounds, 8,285 against 8,320 (39.1 tokens a second). A prompt
of 17,327 tokens through the server, a run each: 198.7 s against 207.3 (87.2 tokens a
second). `make check` passes. An independent review of the change found no defect.

The numbers of the program with the step alone are about two cycles lower here than
in D68; the runs of one series compare, not those of two (the core's clock follows
what else the server runs).

<a id="d70"></a>**D70 - The weights of two K sub-blocks interleaved (2026-12-12, the same goal).** The
experts are Q4_K, Q5_K and Q6_K, and in a prompt each block of their weights is
multiplied with about 11 activations (`kern_q4k_m` and its like). A program with that
step alone (one activation against the unpacked block, everything in the first-level
cache) gives 34.9 cycles for the 29 multiplies of a Q4_K or Q5_K pair, and 31.2
without the three multiplies of the min term: this step is bound by the multiplier.
What [D68](#d68) did for Q8_0 fits here too. A block has 8 sub-blocks of 32 weights,
each with a scale (Q6_K: 16 of 16); `vpmaddubsw` sums pairs of products into words,
and every sub-block had a `vpmaddwd` of its own to multiply its words by its scale.
Stored so that the words of a vector hold weights of two sub-blocks in turn, the
vectors of both add up as words (they stay below 2^15: 8 times 31 times 127 for Q5_K,
4 times 63 times 127 for Q6_K) and one `vpmaddwd` multiplies the even words by the
one scale and the odd words by the other: 25 multiplies a pair where there were 29,
and 29 where Q6_K had 37.

The private copy of a K tensor whose rows are whole blocks now holds that order
(`k_perm` in `model_localize`; the block is a valid block of its format with its
weights permuted, so the kernels unpack it as before), the quantized activation comes
in the same order (`act_q8kp`), and all six K kernels sum this way. Word m of a
vector still holds weights 4m to 4m+3 of its 16, so each of the four integer sums of
a block is the same number and every result is the same bit for bit (the three state
checksums of D68; the suite). The private forms have type numbers of their own
(`GT_Q4KP`, `GT_Q5KP`, `GT_Q6KP`), so that nothing reads them as blocks of the file.

The kernels for several activations also compute the float part of a pair (its sums to
floats, times the scale, to the accumulator) in the middle of the next pair, as
[D69](#d69) does for the Q8_0 step: in the program 31.7 cycles a pair against 32.8
with the fewer multiplies alone and 34.9 before. In the engine the fewer multiplies
gave the prompt of 2,700 tokens 1.9% and the late float part another 0.65% (three
rounds, the three builds in turn: 96,981, 95,150 and 94,530 million cycles).

Left as they were: a K tensor whose rows are not whole blocks (none in these models)
keeps its file form and the float kernel, and so does one that is not copied
(`test-linear`, the check of an early milestone, now multiplies K tensors with the
float kernel). A file with a tensor of one of the three type numbers, which are types
of ggml the engine does not read, ends `model_localize` with a message.

Rounds in alternation, the order turned every round, against the build of D69. The
standard workloads, three rounds: the prompt -2.5% (94,530 against 96,981), 100 tokens
after it -1.8%, drafted code -1.9% (12,654 against 12,902), plain decoding the same
(24,554 against 24,577); the states the same. A new message of 4,299 tokens at the end
of three conversations of 65,000 to 72,000 tokens, three rounds: 51,145 / 51,559 /
51,456 ms against 52,262 / 52,991 / 52,891 (-2.5%, 83.7 tokens a second); the
feed-forward half 48.9 thousand million cycles against 52.2. Generation in those
contexts: with the framework's sampling 40,992 / 41,161 / 41,274 ms against 41,723 /
42,657 / 41,843 (medians -1.6%), the answers the same; at temperature 0 without
drafts 16,199 against 16,207 (medians of three); with drafts, four rounds, 8,147
against 8,266 (-1.4%, 39.8 tokens a second). A prompt of 17,327 tokens through the
server, a run each: 193.5 s against 199.9 (89.5 tokens a second). Start-up is not
longer by anything that shows (6.2 s against 6.6 for 20 tokens from the page cache).
`make check` passes. An independent review of the change found no defect in the
kernels, the permutation or the bounds; it modelled `k_perm`, `act_q8kp` and the sums
of the six kernels in Python for 3,000 blocks a format.

<a id="d71"></a>**D71 - Fewer instructions around the products of the K kernels (2026-12-12, the same
goal).** With the weights of a half loaded once into a register instead of twice as
an operand (one load fewer, one instruction more), the Q8_0 step alone takes 56
cycles where it took 47, and with the float part late 46 to 48 against 44.7: these
steps are bound by the number of their instructions, about 2.2 to 2.4 a cycle, more
than by any port ([D68](#d68) to [D70](#d70) each took instructions away or moved
them). So the instructions of a pair of the K kernels that are not products were
counted and cut, in the program with the pair alone 29.5 cycles against 32.0:

- the min term of Q4_K and Q5_K multiplies the mins with the sums of the activation
  per 32 values; `act_q8k` leaves sums per 16, and every pair added them up with a
  `vphaddw`. `act_q8kp` now stores the sums per 32 (the same `vphaddw`, once an
  activation), and the single kernels read them too;
- the two scales of a pair (d and dmin of the block times the scale of the
  activation) were two scalar multiplies with a shuffle each; now the activation's
  scale is broadcast by its load and multiplied with d and dmin kept four times each;
- the offset term of Q6_K (-32 times the sum of scale times activation sum) had a
  shift and a subtraction after its two multiplies; the head of a block now stores
  -32 times the scales;
- where a block's part of an activation lies is computed once a block, not for every
  pair.

Every product and sum is the same number as before (the float multiplies have their
two operands exchanged), so the results are the same bit for bit.

Rounds in alternation, the order turned every round, against the build of D70. The
standard workloads, three rounds: the prompt 93,692 million cycles against 94,957
(-1.3%), 100 tokens after it -1.6%, drafted code and plain decoding -0.25% each; the
states the same. A new message of 4,299 tokens at the end of three conversations of
65,000 to 72,000 tokens, three rounds: 51,015 / 51,032 / 51,418 ms against 51,435 /
51,316 / 52,084 (-0.9%, 84.0 tokens a second); the feed-forward half 47.7 thousand
million cycles against 49.1. Generation in those contexts: with the framework's
sampling 40,923 ms against 40,919 (medians of three), the answers the same; at
temperature 0 without drafts 16,007 against 16,236; with drafts, four rounds, 8,074
against 8,110 (40.1 tokens a second). A prompt of 17,327 tokens through the server:
194.0 s (the run of the build before beside it was disturbed, 207.5 s; it had taken
193.5 in D70's run, so nothing shows there). `make check` passes.

<a id="d72"></a>**D72 - Two activations a pass over rows in the cache (2026-12-12, the same goal).** The
step of `kern_q8r_c` follows the number of its instructions ([D71](#d71)), and a fifth
of them work on the weights alone: the absolute value of every 16 weights, which does
not depend on the activation. `kern_q8r_c2` multiplies the rows of a call with two
activations in one pass: the absolute values are taken once for both, and the sums of
four blocks are kept running for each activation in a register (the registers do not
hold a tree of pairs for two). A step has 95 instructions for an activation where it
had 106. In the program with the step alone:
38.8 cycles a step and activation against 42.0 (40.2 with the float parts at the end
of the step and not late). The rows also go from the second-level cache to the first
half as often.

`mv_rows` takes the passes of a Q8_0 segment after the first two activations at a
time, and `kern_q8r_c` for one that is left over. For each activation the sums of a
block, the float operations and their order are those of `kern_q8r`, so the results
are the same bit for bit (the three state checksums; the suite). [D24](#d24) had
found groups of activations over tiles of rows slower than a pass each; what differs
here is that the pass each was already over rows in the cache, and that two
activations share only what is the same for both.

A build that keeps the pass each for rows longer than 4,096 weights (two activations
of 8,192 values and a row of 8,704 bytes are 25 KB of the 32 KB of the first-level
cache) was not better: two rounds, prompt 88,549 million cycles against 88,117 for
two a pass everywhere, 93,603 before.

Rounds in alternation, the order turned every round, against the build of D71. The
standard workloads, two rounds (the third was cut off): the prompt 87,979 / 88,254
million cycles against 93,562 / 93,643 (-5.9%), 100 tokens after it -4.9%, drafted
code and plain decoding the same (12,573 against 12,572; 24,483 against 24,536); the
states the same. A new message of 4,299 tokens at the end of three conversations of
65,000 to 72,000 tokens, three rounds: 48,785 / 48,962 / 48,303 ms against 50,580 /
50,873 / 51,011 (-4.2%, 88.3 tokens a second); all products together 103.0 thousand
million cycles against 109.5. Generation in those contexts: with the framework's
sampling 40,568 / 40,976 / 40,661 ms against 40,700 / 41,266 / 41,186 (medians
-1.3%), the answers the same; with drafts at temperature 0, four rounds, 8,027
against 8,066 (40.4 tokens a second); without drafts the first three rounds read
+2.0% by their medians, each build with runs near 15,920 and near 16,250, and six
more rounds gave 16,172 against 16,173 (all nine: 16,176 against 16,138, +0.2%):
no difference. A prompt of 17,327 tokens through the server, a run each: 180.8 s
against 194.3 (95.8 tokens a second). `make check` passes. An independent review
found no defect; it compared the float operations of `kern_q8r`, `kern_q8r_c` and of
both activations of `kern_q8r_c2` as expressions taken from the disassembly.

<a id="d73"></a>**D73 - The absolute values once for all activations of the first pass (2026-12-12, the same
goal).** `kern_q8r_m`, the kernel that multiplies a step of a Q8_0 row with up to four
activations while it is read from memory ([D24](#d24)), ran the instructions of
`kern_q8r` for each activation in turn, the absolute values of the weights among them.
It is the kernel of a token with its drafts, so its arithmetic is what a drafted token
costs beyond the read of the weights. In the program with the step alone (with the
prefetches, everything in the first-level cache): 45.7 cycles a step and activation
with four activations, 45.0 with three, 46.3 with two. `kern_q8r_w` takes the absolute
values of 16 weights once for all activations and keeps the sums of four blocks
running for each, as [D72](#d72) does for two: 38.1, 38.7 and 40.6 cycles. The sums of
an activation, its float operations and their order are those of `kern_q8r`, so the
results are the same bit for bit.

Rounds in alternation, the order turned every round, against the build of D72. The
standard workloads, four rounds: drafted code 12,237 million cycles against 12,568
(-2.6%), with the model's own draft block 14,428 against 14,660 (-1.6%), plain decoding
-0.3%, the prompt of 2,700 tokens the same (87,838 against 87,885), 100 tokens after
it -0.6%; the states the same. Generation at the end of three conversations of 65,000
to 72,000 tokens: with the framework's sampling, four rounds, 39,449 ms against
40,585 (medians, -2.8%; 38.3 tokens a second), the answers the same; with drafts at
temperature 0, six rounds, 7,801 against 8,008 (-2.6%, 41.5 tokens a second); without
drafts, six rounds, 16,070 against 16,164. The new messages of those conversations
(4,303 tokens): the first three rounds read +1.3%, and four more with both builds
-0.2%; the runs of either build lie near 47,600 or near 48,300 ms, and all seven give
48,234 against 48,026 on average, 48,187 against 48,261 by the median: no difference
(a prompt has four of its 128 activations in this kernel). A prompt of 17,327 tokens
through the server, a run each: 180.0 s against 181.5.

An independent review found no defect and two things left over, which the adopted
build does not have: a stored pointer that nothing read, and a frame for 32
accumulators where four are used; and the kernel now refuses to assemble for more
than four activations. That build against the one measured above, three rounds:
drafted code 12,253 and 12,207 (12,694 before), the prompt 87,922 and 87,723 (87,966
before); long prompts, four rounds, 48,364 and 48,023 ms (48,132 before); the states
the same; `make check` passes.

<a id="d74"></a>**D74 - Two activations a step in the K kernels (2026-12-12, the same goal).** The kernels
of the experts unpack a block of weights once and then multiplied it with each
activation of the segment alone; every activation loaded the 16 unpacked vectors again.
With two activations a step a vector is loaded once and multiplied with both
([D72](#d72) for the K formats): 22 instructions for 64 weights and two activations
where there were 26. The float parts of the two (the min term off the accumulator,
the sums to floats, times the scale, to the accumulator) are computed in the middle of
the next step ([D69](#d69)); the min term had been taken at the start of an
activation's work and now waits there as well, since the registers do not hold what
two activations carry from one step to the next besides. An activation that is left
over when their number is odd is done alone, its float part at once. In the program
with the pair alone: 26.9 cycles a pair against 29.1 (28.1 without the
late float parts); the multiplier alone would allow 25.

For each activation the integer sums of a block, the float operations and their order
are what they were, so the results are the same bit for bit.

Rounds in alternation, the order turned every round, against the build of D73. The
standard workloads, three rounds: the prompt of 2,700 tokens 85,414 million cycles
against 88,008 (-2.9%), 100 tokens after it -2.2%, drafted code -0.3%, plain decoding
the same; the states the same. A new message of 4,303 tokens at the end of three
conversations of 65,000 to 72,000 tokens, six rounds: 46,836 ms against 47,964 on
average, 46,881 against 48,059 by the median (-2.4%, 91.9 tokens a second); the
feed-forward half 43.8 thousand million cycles against 46.8. Generation in those
contexts: with the framework's sampling, four rounds, 39,655 ms against 39,834
(medians; one run of the build before at 51,600), the answers the same; with drafts at
temperature 0, six rounds, 7,798 against 7,892 (-1.2%); without drafts 16,158 against
16,169. A prompt of 17,327 tokens through the server: 178.5 s (97.0 tokens a second);
the run of the build before beside it was disturbed (199.3 s; it had taken 180.0 in
D73's run). `make check` passes. An independent review found no defect.

<a id="d75"></a>**D75 - Four activations a pass over cached Q8_0 rows (2026-12-12, the same goal).** Of a
prompt of 2,700 tokens 48% of the cycles are in the Q8_0 products, nearly all of them
in the passes over rows that are in the cache, which took two activations each
([D72](#d72)). With four the absolute values of 16 weights are taken once for four
activations, as in the kernel of the first pass ([D73](#d73)); the values of an
activation are addressed by the step, so no pointer is advanced for each; its scales are
reached through a register of their own, and its accumulator is an operand of the
addition: 357 instructions a step for four activations where two took 189. The float
part stays at the end of the step: with four activations the sums of the first are
ready long before the step ends, and computing it one step late ([D69](#d69)) gained
nothing in the program with the step alone (37.5 cycles a step and activation with it
at the end, 38.2 late, 38.7 for two activations a pass, 41.8 for one). Two or three
activations that are left over take the kernel for two and the kernel for one as
before.

The sums of an activation, its float operations and their order are those of the
other Q8_0 kernels, so the results are the same bit for bit. One operation has its
operands the other way round: the product is added to the accumulator as its first
operand, since only the second can be read from memory. A sum of floats does not depend
on that order, except when both are NaN: then the NaN that is kept may differ in sign
or payload. A row whose sum is NaN is lost either way, and none occurs in the
model's runs: the states are the same.

Rounds in alternation, the order turned every round, against the build of D74. The
standard workloads, three rounds: the prompt of 2,700 tokens 85,430 million cycles
against 86,427 (-1.2%), 100 tokens after it -0.9%, drafted code and plain decoding
-0.2%; the states the same. A new message of 4,303 tokens at the end of three
conversations of 65,000 to 72,000 tokens, six rounds: 47,096 ms against 47,488 on
average, 47,099 against 47,597 by the median (-0.8% and -1.0%). Generation in those
contexts, which does not run this kernel: with the framework's sampling, four rounds,
40,545 ms against 40,485 (medians), the answers the same; with drafts at temperature
0, six rounds, 7,846 against 7,827; without drafts 16,319 against 16,339. A prompt of
17,327 tokens through the server, a run each: 174.2 s against 185.9 (99.5 tokens a
second; 178.5 s in D74's own run). `make check` passes. An independent review found
no defect; it pointed out the order of the addition above and a comment that still
described the passes two at a time, now corrected.

<a id="d76"></a>**D76 - The kernel of the first pass addresses its activations by the step (2026-12-13, the same goal).**
The Q8_0 kernel for up to four activations while the rows are read ([D73](#d73)), the
kernel of every drafted pass, advanced a pointer to the values of each activation every
step and loaded the pointer to each activation's scales from its record every step. As
in the kernel for cached rows ([D75](#d75)), the values are now addressed by the step
(one register for all activations, times 8), and the scale pointers stay in registers;
the result pointers wait on the frame. A step with four activations has 365
instructions where it had 373, with two 195 where it had 199. The addition to the
accumulators keeps its order, so the results are the same bit for bit.

Rounds in alternation, the order turned every round, against the build of D75. The
standard workloads, three rounds: drafted code 12,373 million cycles against 12,591
(-1.7%), with the model's own draft block 14,724 against 14,712, the prompt of 2,700
tokens -0.3%, plain decoding -0.3%; the states the same. At the end of three
conversations of 65,000 to 72,000 tokens: generation with drafts at temperature 0, six
rounds, 7,832 ms against 7,892 (medians, -0.8%); with the framework's sampling, four
rounds, 39,944 against 39,962, the answers the same; without drafts 16,405 against
16,431; the new messages of 4,303 tokens, six rounds, 46,892 ms against 47,181 on
average (-0.6%). A prompt of 17,327 tokens through the server: 177.7 s (the run of
the build before beside it, the first after a start, was disturbed: 197.3 s). `make
check` passes. An independent review found no defect.

<a id="d77"></a>**D77 - A token with its drafts keeps one version of the delta-rule state; the accepted one is computed when the drafts are judged (2026-12-13, the same goal).**
The pass of a token and its drafts wrote every position's version of the delta-rule
state of the 30 linear blocks (2 MB a block and version, past the caches), so that any
number of accepted drafts found its state ready. With about 3.3 positions a pass in
drafted code that is near 200 MB written a pass, most of it thrown away. Now a batch of
one sequence with at most 16 tokens writes only the last version, as prompts did
already, and saves the inputs of each token's update (v, k, the decay and beta; 15 MiB
for all blocks). When `fwd_commit` is told that fewer tokens than the batch held were
accepted, a row job (`delta_fix`) computes, for every linear block, the version after
the accepted tokens from the first token's set into the set where the old code would
have put it, with the same instructions in the same order as the pass. When all drafts
are accepted nothing more is done. The versions are therefore the same bit for bit,
and nothing that reads them (checkpoints, conversation copies, the next pass) changes.
The warm-up pass at the start still writes every version, so each set is placed on its
socket by first touch as before.

Rounds in alternation, the order turned every round, against the build of D76. The
standard workloads, three rounds: drafted code 11,843 million cycles against 12,148
(-2.5%), with the model's own draft block 14,094 against 14,427 (-2.3%), drafted
Turkish 17,570 against 17,967 (-2.2%), plain decoding 24,525 against 24,564, the prompt
of 2,700 tokens 84,183 against 84,153; the states the same, Turkish with rejected drafts
included. At the end of three conversations of 65,000 to 72,000 tokens (the server was
disturbed in part of these rounds, so the times are bimodal): generation with drafts at
temperature 0, six rounds, 7,921 ms against 8,060 on average (round by round 2.3% less
in the median); with the framework's sampling, four rounds, 39,308 against 40,649
(medians), the answers the same; without drafts 16,362 against 16,395; the new messages
of 4,295 tokens, six rounds, unchanged within the disturbance (round by round 1.2% less
in the median). A prompt of 17,327 tokens through the server: 173.3 s, 178.2 s for the
build before beside it. `make check` passes. An independent review found no defect that
changes a result; it found that the warm-up pass no longer touched every set first and
that `fwd_commit(0)` would have run the job, both fixed before these measurements.

<a id="d78"></a>**D78 - The draft head is stored with 4 bits a weight when the output layer is Q6_K (2026-12-13, the same goal).**
A draft step computes 65,536 rows of the output layer ([D40](#d40), [D41](#d41)). This
model stores that layer as Q6_K, so every step read 110 MB: in drafted code about 520
of the 974 million cycles the draft steps took. The rows only choose which tokens are proposed: every draft is
then checked by a pass that computes the position with the output layer as it is, and
under sampling the draft is drawn with the generator the checked token uses, so the text
cannot depend on them. `mtp_head_init` now decodes each gathered Q6_K row and stores it
again, in place, in the lossy form that `-q` already had (`GT_N4`: the f16 scales of the
row's blocks of 32, then the weights in 4 bits, the scale max |x| / 7), and switches the
head to that type: 76 MB a draft step, read by `kern_n4`. A row that follows the
conversation ([D57](#d57)) is decoded from the output layer as `model_localize` keeps it
(`GT_Q6KP`, the weights of every two sub-blocks woven) by `q6kp_f32`, which gives the
same values as decoding the file's row, bit for bit: a check build compared the two for
every one of the 248,320 rows. The output layer itself, and so the text, is untouched;
`model_localize` copies a head already in an N form as it is.

Rounds in alternation, the order turned every round, against the build of D77, timing
the whole of generation (every call of `gen_next`, draft steps included). The standard
workloads, three rounds: drafted code 12,616 million cycles against 12,763 (-1.2%), with
the model's own draft block 14,831 against 15,130 (-2.0%), drafted Turkish 18,212
against 18,156 (+0.3%), with 137, 114 and 83 drafts accepted against 137, 113 and 85;
plain decoding 24,417 against 24,456 and the prompt of 2,700 tokens 84,279 against 84,241
(passes only). The first measurement of this change summed the timers of the drafted
rounds only and missed the rounds a first draft below `sp_min` turns into a plain pass;
with fewer drafts proposed (119 against 121 on Turkish) more rounds went untimed, and it
reported -2.6%, -2.2% and -4.4%. The gain on Turkish was that error: the coarser rows
cost it two accepted drafts, which take what the cheaper steps save. The numbers above
replace those of the first version of this entry. The states
the same. At the end of three conversations of 65,000 to 72,000 tokens, with the first
build of this change (rows that follow the conversation decoded from the file; the
drafts the same as the final build's): the new messages of 4,295 tokens, six rounds,
119,512 million cycles against 120,064 (medians); generation with drafts at temperature
0, six rounds, 7,425 ms against 7,451; with the framework's sampling, four rounds, 64.2
million cycles a token against 63.9 (medians, within the spread of the rounds; two more
rounds with the final build 63.7 against 63.6), the answers the same, 1,121 of 1,564
drafts accepted against 1,122 of 1,559; without drafts 43,430 against 43,335. A prompt
of 17,327 tokens through the server: 173.1 s, 173.7 s for the build before beside it.
`make check` passes. An independent review of the first build found the new variables
placed in the code section (the first write would have faulted; moved to `tabvars`
before any measurement) and that rows decoded from the file could wait on the disk for
a prompt whose pages had left the page cache, about 1 ms a row; the final build decodes
them from the copy in memory instead.

<a id="d79"></a>**D79 - What was tried after D78 and not adopted (2026-12-13, the same goal).**
Each was measured against the build of D78 in rounds in turn, the drafts' side over every
call of `gen_next` and through the server's real workloads (the three benchmark requests;
200 new tokens at the end of three conversations of 65,000 to 72,000 tokens at temperature
0 and with the framework's sampling). The states were the same in every build, the answers
under sampling too.

- *The draft block's attention over the last 1,024 or 2,048 cells*, without the indexer's
  query and scores. At a prompt of about 15,000 tokens the draft steps took 892 and 971
  million cycles instead of 987, and generation was within the spread; at the end of the
  long conversations generation with drafts at temperature 0 took 10,488 ms against
  10,195 (+3%), with sampling 52.2 million cycles a token against 51.9 (+0.7%), with 1,402
  of 1,647 drafts accepted against 1,408 of 1,677. The first measurement of this summed
  only the timers of drafted rounds and is void.
- *A first draft only from 0.70 probability* (`sp_min`, 0.55): the standard workloads,
  four rounds, drafted code -1.0%, Turkish -0.8%, the model's own block +0.1%; the
  benchmark requests the same (38.5 and 30.7 tokens/s), the long conversations +0.4% at
  temperature 0 and unchanged with sampling. 0.85 was slower on every workload.
- *Copies from any of the last eight places* of the four tokens whose next token is the
  draft head's (a chain of earlier places by index, walked by `ng_find`): temperature 0
  9,980 ms against 10,052 (-0.6%), sampling 52.2 against 51.4 million cycles a token
  (+1.6%), 1,408 of 1,718 drafts accepted against 1,408 of 1,677.
- *A new copy only one draft longer than the last copy round accepted*, at most four:
  temperature 0 10,541 ms against 10,079 (+4.6%), sampling 53.8 against 51.5 (+4.6%),
  1,383 drafts accepted against 1,408.
- *Copies only after six matching tokens*: drafted code -0.8% (within D78's spread),
  Turkish -0.7%; the long conversations and the benchmark requests unchanged.
- *The draft step's search for the most likely token as a vector search* (`vmaxps`, then
  the first equal place): 22 million cycles less of about 12,600 in drafted code, 6 of
  18,200 on Turkish.
- *The scales of Q8_0 rows between their values* (16 bytes of scales before every 256 of
  values instead of all scales at the start of the row), in a test program that streams
  rows with the kernel's step from node-local memory on 24 threads: 91.1 to 92.3 GB/s
  against 91.4 to 92.2, the bus limit either way. Not built into the engine.
- *The hyper-connection products* were timed on a prompt of 8,100 tokens: the down
  product took 14,532 of 258,476 million cycles, 1.43 million a call for 2.26 MB, faster
  per byte than the Q8_0 products as a whole (1.58 against 1.26 MB per million cycles).
  Nothing to win there without changing the order of the sums.
- *The delta rule of a prompt in chunks (the WY form).* It computes the same mathematics
  in another order, so the results would differ in their rounding. The batch delta rule
  takes 3,375 of 86,013 million cycles of a prompt of 2,700 tokens and 17,909 of 465,307
  of one of about 15,000 (3.9 and 3.8%); generation does not use it, and a token with its
  drafts has to keep the order of a single token. Even three times as fast it would save
  about 2.6% of a prompt. With these numbers it was decided not to build it.

<a id="d80"></a>**D80 - The model file is checked as it is read (2026-12-13).** A report of GGUF
files on Hugging Face that carried malware led to a reading of the loader as if the file
were hostile. Three faults could write past memory that was asked for, with bytes from the
file: the strings of the vocabulary and the merges went into a byte pool of 64 MB without a
check of its end; the number of tokens or merges, times 16, could overflow into a small
table; and more than 2^20 of them made the open-addressing tables loop for ever. Lengths,
counts and offsets were used to move through the file without a look at its end (COR-001 of
the review of 2026-12-07), a tensor's data was not compared with the end of the file,
`general.alignment` of 0 divided by zero, and of the tensors of the blocks only their
presence was checked, not their shape. The engine runs no template of the file, so there
was no path to running code of the file's choosing; but where other accounts of a machine
can write the model files, any of them could put such a file in their place. Now:
- `gguf_load` stops with a message when a length, count or offset reaches past the end of
  the file (sums that would wrap included), when `general.alignment` is not a u32 power of
  two, when a tensor's type is not one a file may hold (0, 1, 8, 12, 13, 14, 20 and 30;
  the engine's own forms 15 to 17 and 31 to 34 are refused), and when a tensor's data is
  not whole blocks in a row, does not start aligned or ends past the file.
- `tok_init` refuses more than 2^19 tokens or merges (the tables stay at most half full)
  and stops before a string would pass the end of the byte pool.
- `model_init` compares the dimensions of every tensor it takes with a table of the shapes
  it is built for (`gn_dims`, `sfx_dims`; the vocabulary is free and checked as before) and
  wants a piece of text for every id of the output layer when a tokenizer is loaded.

The checks run once, while loading; no product, output or state changes, and the code
after each change sits a multiple of 256 bytes from where it was measured (pads in
`gguf.s`, `model.s` and `tok.s`; the `.balign` the shape table first had made the linker
move `model.o` by 5 bytes and was dropped). A new test, T-GGUF (`make check-gguf`,
`tests/gguf_check.py`), writes 29 small files (one sparse, 11.5 GB on paper) with one fault
each, and expects the message and exit status 1, never a signal. The build before fails 27
of them: three segmentation faults, a division by zero, a file of 2^19 + 1 equal merges it
was still reading after two minutes, and files it took without a word (among them 65 MB of
token strings, written past the end of the 64 MB pool without a fault). What is left: a file
made to collide in the hash tables can still make the loading slow; it cannot make the
program write outside the memory it asked for.

<a id="d81"></a>**D81 - The thresholds of the drafts can follow how often drafts are right: `-s auto` (2026-12-14).**
The draft head's drafts are taken or left by fixed values ([D42](#d42), [D51](#d51)): a
first draft from 0.55 probability, a further one from 0.45 after one of at least 0.95, at
most three a round, a third only while 80% of the rounds' first drafts were right. D51 and
[D79](#d79) found that other fixed values gain on one text what they lose on another. A
second working session of the same day proposed to let the values follow the text, a
fourth draft, and a faster merge loop for the tokenizer. Its work was read line by line,
built again in this repository under the layout rule, and measured again here. Adopted:

- **`-s auto`.** Before every round the values are taken from one of three sets
  (`policy_auto` in `gen.s`), chosen by the running share of rounds whose first draft was
  right (`sp_ema`):

  | Share of right first drafts | First draft from | Further draft from | after one of at least | Third and later from a share of | After a round not all accepted: after one of at least | Most drafts |
  |---|---|---|---|---|---|---|
  | below 0.70 | 0.65 | 0.58 | 0.90 | 0.62 | 0.95 | 4 |
  | 0.70 to 0.84 | 0.50 | 0.50 | 0.78 | 0.55 | 0.82 | 8 |
  | 0.84 and more | 0.54 | 0.50 | 0.72 | 0.55 | 0.74 | 8 |

  Where drafts are mostly right the engine drafts from a lower probability and deeper;
  where they are not, a draft must be more probable than the default asks. The share
  starts at 0.8 with every generation, so that a request does not inherit the set of the
  one before. The tokens that are committed go to `mtp_follow` as a prompt's do
  ([D57](#d57)): the head then holds the rows of what the answer itself wrote.
- **`-s 4`.** Fixed values: up to four drafts (the first from 0.72, a further one from 0.68
  after one of at least 0.90, the third and fourth from a share of 0.65), and a new copy
  that starts with two drafts (2, 5, 11, 15 a round) instead of four.
- **A further draft after a round that was not all accepted** (`sp_retry`), when the draft
  before it is probable enough. The default stays "none" (D42); `-s 4` sets 0.95, the sets
  of `-s auto` as in the table.
- **The tokenizer.** For a piece of 32 symbols or more the lowest rank is found eight
  pairs at a time, the merge pass copies eight symbols at a time where none of their
  pairs has that rank, and the pass that ranks the pairs again skips seven pairs where
  eight symbols did not change. Shorter pieces take the path they took.

The default stays `-s 3`: both are options. Not taken from the proposal: a longer list of
head rows for Turkish (not measured here, and slower on code by its own numbers); a
kernel for the draft head that takes four rows a step (1%, inside the spread of its own
measurement); and the new copy of two drafts under `-s auto`. With it the long
conversations at temperature 0 took 7,889 to 7,915 ms against 7,538 with the default
(4.6% slower), with four 7,494 (0.6% faster): the finding of D79 again, a short copy
takes the place of a longer one that would have been right.

Speculative decoding still changes no token. T-SPEC runs every prompt with `-s 4` and
`-s auto` too, also with `-F`: token ids and the state after the answer as without drafts.
The sampled replays gave the same answers with every option, and `make check` passes.

Layout. The proposal's build had moved the kernels by 384 and 423 bytes and `.rodata` by
184 to 216. In this build every function that runs during a request sits a multiple of
256 bytes from where it was measured, and `.rodata`, `.data` and `.bss` have not moved:
pads in `gen.s`, `main.s` and `tok.s`, and the table of the sets and `sp_four` in `.text`
behind the sampler. Five functions of `main.s` that run once at start moved by 807 bytes.
The new build with the default options against the build before (the standard workloads,
three rounds, medians in million cycles): the prompt 86,330 against 86,497, 100 tokens
after it 98,935 against 99,285, drafted code 11,971 against 12,032, plain decoding 24,910
against 25,032; a new message at the end of the long conversations 47,081 ms against
47,364 (means of three rounds); a prompt of 17,325 tokens through the server 179.1 s
against 179.0 (96.8 tokens/s; another session's tests ran beside both). The same sets in
the proposal's own build took 37,530 ms on the sampled long replay below (median of six
rounds the same morning, the default beside it 38,527), in this build 36,353 with the
same drafts (1,191 accepted of 1,639).

Measured (2026-12-14, 24 threads, `-M -F -P` as the service runs, the new build with the
default and with `-s auto` in turn, the order turning). The five requests: a fresh server
each start, three starts, the server's own timers (all tokens of an answer over the time
from the end of the prompt), medians; another session's tests held one or two cores
during these starts, so the speeds are a little below a quiet server's:

| | default | `-s auto` | |
|---|---|---|---|
| A 430-token file written again (400 tokens) | 5,606 ms, 71.4 tokens/s | 5,542 ms, 72.2 | -1.1% |
| New code (220 tokens) | 5,968 ms, 36.9 | 5,481 ms, 40.1 | -8.2% |
| Turkish prose (220) | 7,463 ms, 29.5 | 7,292 ms, 30.2 | -2.3% |
| A request close to an earlier answer (220) | 5,148 ms, 42.7 | 5,032 ms, 43.7 | -2.3% |
| English prose (220) | 7,382 ms, 29.8 | 7,433 ms, 29.6 | +0.7% (means +0.6%) |
| The same five asked again | 72 to 77 tokens/s | 73 to 78 | -1.4% to +0.3% |
| Three conversations of 65,000 to 72,000 tokens, the framework's sampling, 1,510 tokens (four rounds) | 38,348 ms, 39.4 | 36,353 ms, 41.5 | -5.2% |
| The same at temperature 0, 324 tokens (three rounds) | 7,522 ms, 43.1 | 7,414 ms, 43.7 | -1.4% |
| Three conversations of 33, 222 and 1,309 tokens, sampling, 1,619 tokens (three rounds) | 41,346 ms | 41,040 ms | -0.7% |

One of the three default runs of new code took 7,412 ms beside 5,939 and 5,968; the
English runs were 7,391, 7,382 and 7,380 against 7,433, 7,389 and 7,473. `-s 4`,
measured in the proposal's build against the default: new code 5,463 and 5,522 ms against
5,765 and 5,889, Turkish 7,224 and 7,310 against 7,288 and 7,329, the short conversations
2.5% faster, the long ones not (38,464 ms against 38,360): an option for short contexts.

By the rule of this work, no other workload worse by more than 0.5%, the English request
stands against `-s auto` as the option of the service, and the conversations of the
service, 5.2% faster, stand for it. It was decided the same day to run the service with
`-s auto`: its conversations are what the service is for, and the loss is 0.6% on one
request of five. The default of the engine stays `-s 3`, and a set that loses nothing
on English prose is still to be looked for.

The numbers of the five requests in earlier decisions came from the client
(`tests/bench_requests.py`): the tokens after the first over the time after the first
token. That leaves the first round of an answer out, and with `-s auto` the first round
carries more drafts (the first token reaches the client 20 to 65 ms later, the server's
prompt times being the same). In one start measured both ways the client gave 72.8, 37.5
and 30.2 tokens/s for the default where the server's timers gave 72.2, 37.3 and 30.0, and
73.6, 40.6 and 30.7 for `-s auto` where they gave 71.7, 40.4 and 30.4: by the client the
file written again was 1.1% faster with `-s auto`, by the server 0.8% slower. The
script's header now says so; tables from here on use the server's timers.

The tokenizer gives the same ids from both builds on 13 texts; T-TOK has four more long
pieces (32 texts). The whole program, start to exit, medians of five: 100,000 characters
of the project's documents 70.7 ms against 70.3; 16,000 letters without a space 81.0
against 141.7; 65,000 such letters 189.8 against 643.0; 6,000 CJK characters 75.8 against
108.0.

Two things beside it. The replay tool chose "the three shortest ends of a conversation" in
the directory the service saves to, and 1,336 requests later those were three short
prompts, not the long conversations its state file held: `prep` now writes the names it
chose to a list file and the other modes read them from it. And 48 threads were tried
again, on a prompt of 2,700 tokens: 123,265 million cycles against 87,081 (three rounds,
41% slower; 13% on a batch of 32 earlier, [plan.md](plan.md)).

<a id="d82"></a>**D82 - The context holds 131,072 tokens (2026-12-14).** The limit was 98,304, the
value the llama.cpp server of the machine ran with when the engine was begun. The
framework compacts a conversation at 84% of the window it is told, so the longest prompt
of the service so far was 82,582 tokens and none was refused; a wider window lets a
conversation run longer before it is compacted. It was decided to raise it to 131,072.

What the limit sizes: the address space of the attention caches (K and V of the eleven
full-attention blocks, 1 KB a position each, and their pooled keys; memory is used as a
conversation grows, about 22 KB a token, 2.9 GB for one that fills the window), the
scores of the pools for a batch (33.5 MB), the table of committed ids, and the places of
kept conversations. Nothing in the arithmetic depends on it: where the code was read for
this change (the caches, the selection of the pools, the kept conversations) positions
and pools are 32-bit numbers, and 131,072 positions need the 17 bits that 98,304 needed.
The one constant is `MAX_CTX` in `defs.inc`; the code keeps its size (the immediates
were 32 bits wide before), `.bss` grows by 32 pages, and no function moves.

The file of kept conversations ([D25](#d25)) carried the limit and the size of the caches
at that limit in its header, and a build refused a file whose header differed from its
own, though the file holds every conversation by its own length and depends on neither.
With the new limit the service would have read nothing at its start and processed its
long conversations again, twelve minutes for one of 70,000 tokens. The two header fields
now always hold the numbers they held (`KEEP_CTX`, `KEEP_CTXB`), so every build reads the
file of every build; a build with the old limit refuses a conversation longer than its
limit, as it did.

T-SRV sent a prompt of 120,000 tokens as "longer than the context"; it sends 140,000 now.
A new test, T-CTX (`make check-ctx`, `tests/ctx_check.py`), goes behind the old limit: the
project's documents with a code word in the first lines and another behind position
98,304, and the question for both. Measured on this build with the service's options
(`-M -F -P`): 111,252 prompt tokens in 1,189 s (93.5 tokens/s over the whole
prompt), the answer names both words at 32.9 tokens/s; the server, ended and started
again with `-s 0`, takes 111,104 tokens from the file (3.8 GB) and gives the same
answer token for token, at 19.7 tokens/s; a prompt of about 160,000 tokens gets status
400 and the server goes on. The test takes about 25 minutes and is not part of
`make check`.

Against the build before (D81), the standard workloads, three rounds, medians in million
cycles: the prompt 86,017 against 86,076, 100 tokens after it 98,660 against 98,889,
drafted code 11,877 against 11,995, plain decoding 24,872 against 24,976, the states the
same. The sampled replay of the long conversations, read from a state file that a build
with the old limit wrote, gives the same twelve answers with both builds. `make check`
passes.

Clients that are told the window must be told the new one (`contextWindow` in the
framework's provider entry, [usage.md](usage.md)), and a server that stands in for this
one must take prompts as long.

<a id="d83"></a>**D83 - The model reasons when a request asks for it (2026-12-14).** The model's
template names a reasoning effort in the system line (`xhigh`, `high`, `low` or `off`) and
opens every answer with `<think>`; with `off` it closes the tag at once. The server wrote
the `off` form for every request, as the llama.cpp server of the machine runs with
reasoning off, and left the two tags out of what the model wrote. It was decided to offer
reasoning to a request that asks for it and to leave every other request as it was.

- **The request.** `reasoning_effort` with one of the template's four names (`medium`
  counts as `high`, `minimal` as `low`, `none` as `off`, the names other servers'
  clients send; anything else counts as not said), and `enable_thinking`: `false` is off,
  `true` is `high` unless an effort other than `off` is named. Both are read at the top
  level of the request and then in `chat_template_kwargs`, which so has the last word.
  Where the template raises an error for settings that contradict each other, the server
  takes the later one. A request that says nothing gets no reasoning: that is not the
  template's default (`high`), but it is what every client of this server got so far, and
  the prompts of the conversations the service keeps stay the same.
- **No reasoning where the first token is decided.** A forced tool call (`tool_choice`
  `required` or a named function) is written into the prompt, and a JSON answer
  (`response_format`) is read by the JSON reader from its first token; such a request
  gets the `off` prompt whatever it asks for.
- **The answer.** What the model writes up to `</think>` is the reasoning. It comes back
  as `reasoning_content` of the message, in a stream as deltas of that name before the
  first content, without the tags. White space before the reasoning, at its end and
  before the content is left out, as the template trims both texts when it renders the
  answer in a later prompt; the stream holds white space at the end of the reasoning back
  until text follows it, so that it gives what the answer in one document gives. An
  answer that ends inside its reasoning (`max_tokens`) has reasoning and an empty
  content. `max_tokens` and the usage count the tokens of the reasoning; stop strings are
  looked for in the content only. A tool call that begins inside the reasoning ends it:
  the reader of tool calls ([D37](#d37)) has taken the tag as the start of a call by
  then, and the call would be lost otherwise.
- **The prompt of a later turn.** An assistant message with `reasoning_content` (or
  `reasoning`) was rendered as the template does before this change; `preserve_thinking`
  is not read, the template's default (the reasoning of every turn stays) applies.

In the code (`chat.s`): `req_think` reads the effort into `th_eff`; `sys_line` and
`gen_tail` write the two places of the prompt that depend on it; `tk_pre`, the first
thing `take_token` calls, keeps the reasoning out of the content (it lies before the
content in the same buffer, `ct_split` parts them, and `flush_content` writes the key
that `fl_lit` names); `rb_tail` adds it to the answer in one document. Every patch in the
existing code has the length of what it replaced, the new routines and their text lie at
the end of `chat.s`'s code, and the four new variables take 24 spare bytes of the
per-request block: the code of the files behind `chat.s` moves by 1,024 bytes, `.rodata`,
`.data` and `.bss` by 4,096, nothing else.

A review by a second reader of the first version found two defects, both corrected before
the tests that are reported here: a tool call that began inside the reasoning lost the
call (the grammar took it as a call, the answer as reasoning), and a stream with a stop
string in the request held the last bytes of the reasoning back and then dropped them.

Tests. T-CHAT renders 33 requests against the model's own template (13 before): the 20
new ones name the effort in every way above, with tools, with an earlier answer that
carries reasoning, and under a forced tool call and a JSON answer. T-SRV has ten new cases
with the model: the reasoning beside the content (`17 × 23 = 391.` and `**391**` for
"What is 17 times 23?" at the effort `low`), the same two texts from a stream with the
reasoning first, the same with a stop string in the request, an answer cut inside its
reasoning, no reasoning without the asking and with `enable_thinking` false, the next
turn with the reasoning sent back, reasoning and then a tool call, and a tool call of a
request that asks for reasoning and gets none from the model. `make check` passes.

Measured with the service's options. That question takes 18 tokens at `low` and 96 at
`high` or `xhigh`, 12 without reasoning. The prompt cache on the next turn, after an
answer of 163 to 335 tokens: when the client sends the reasoning back with the answer,
205 of 230 prompt tokens came from the cache at `low` and 377 of 402 at `high`, the 25 new
ones were processed, as without reasoning (210 of 236); when it does not, 42 of 217 and 42
of 223 came from the cache and the content of the answer before was processed again (175
and 181 tokens), because the prompt then holds an answer the model did not write. Against
the build before (D82), the standard workloads, three rounds, medians in million cycles:
the prompt 85,772 against 86,470, 100 tokens after it 98,673 against 98,721, drafted code
11,928 against 11,940, plain decoding 24,812 against 24,789, the states the same; the
sampled replay of the long conversations 37,725, 37,824 and 37,706 ms against 37,840,
37,973 and 37,950, the same twelve answers.

Not done: an option of the server that turns reasoning on for requests that say nothing,
`preserve_thinking`, and a count of the reasoning's tokens in the usage.

<a id="d84"></a>**D84 - Drafts by what they are expected to gain: `-s gain` (2026-12-16).** With
`-s auto` ([D81](#d81)) a draft joins a round when the probability the draft head gives it passes
a threshold, taken from one of three sets. Records of an instrumented build that computes eight
drafts at every position showed two things the thresholds do not use. The head is too sure of
itself, and by how much depends on the depth: of first drafts it gives 0.95 to 0.98, 83% are
right; of fourth and deeper drafts it gives 0.995 or more, 95%. And what a draft costs is known:
a pass costs 124 million cycles without drafts, 150 with one, 177 with two, 256 with four, 414
with eight and 706 with fifteen on a short context, and a draft step 6.2.

With `-s gain` the probability is not compared with a threshold. The share of such drafts that
are right is read from a table by the draft's depth and probability (`gn_cal`, four rows of
thirteen), multiplied along the chain (a draft is only used when those before it were right), and
the draft joins the round while that share is worth what its position adds to the pass
(`gn_tau`). The next draft step is computed only while its draft can still be expected to join
(`gn_sig`); a round has up to eight drafts; drafting never pauses. Where the text follows an
earlier place, a draft that is also the token of that place counts as 0.97 sure and the round
goes to fifteen, so a copy starts as rounds that the draft head checks. Rounds of fifteen without
draft steps begin once the copy has held for 16 tokens, and only while such rounds were mostly
accepted whole lately (`gn_d`, kept for each of the two requests a server works on): one that
ends inside a round costs about three times what a whole one saves. When the same run of four
tokens stands at several places, the copy goes on from the place it followed and not from the
latest (`gn_find`). Text the server generated before (`-k`) is copied as the other options copy
it. The option is a branch of `gen_next` (`gn_hook`); the code of the other options did not move,
and the state checksum of a run is now taken 16 positions behind the last token instead of 8,
behind what a last round of fifteen accepted drafts leaves in the sequence.

The text is the same. T-SPEC runs `-s gain` on its five prompts against plain decoding, with the
draft block of `-M` and with the rows of `-F`, asks that drafts were accepted and that the option
drafts differently from `-s auto`, and has a new prompt in which a routine comes again while a
later one holds the same runs of four tokens. `make check` passes (323 checks, 1 h 43 min beside
other sessions' work). Two requests at once: 0 of 16 answers differ from plain decoding. In every
timed run below each prompt has one answer in all variants and starts. An independent review
found no path that changes a token, corrupts the state, reads out of bounds or loops.

Measured 2026-12-15 to 16 with the service's options (`-M -F -P`), a fresh server each start,
three starts in turn, medians, `-s auto` of the build before against `-s gain`; two or three
processes of other sessions were busy on the machine the whole night, so both columns are a
little lower than on a quiet machine. Sixteen requests, the server's own timers: new code 41.95
against 44.51 tokens a second (+6.1%), English prose 29.42 against 30.44 (+3.4%), Turkish prose
28.50 against 28.54, the file written again 72.03 against 72.74, a Turkish text written again
72.83 against 72.91, an English text written again 72.26 against 71.32 (-1.3%; +2.6% in the chain
before), the same requests asked again 73.10 against 73.85. Eight fixed prompts of 220 tokens,
timed at the client over the stream: code 37.52 against 40.92 (+9.1%), Turkish 29.32 against
31.16 (+6.3%). Eight new prompts of 512 tokens: 44.28 and 34.47 with `-s gain`; of `-s auto` one
round is clean, 41.40 and 33.29. A synthetic context of 102,000 characters of this repository's
files with four questions: 43.31 against 46.65 on the three that ask for code (a JSON answer
48.4 against 53.3, a script 37.5 against 42.8, a routine copied out of the context 45.60 against
45.20, -0.9%) and a Turkish summary 30.8 against 31.9. Default options of this build
against the build before, the standard workloads in cycles: 0.990 to 1.007, the same checksums;
the same comparison for `-s auto` was cut short by other sessions' load: the 14 runs that are
there agree within 0.3%. The binary is 224,168 bytes (223,456).

Where it is behind: two copy-heavy single prompts, by about 1%. The English text written again
changed sign between two chains, with a scatter of 2 tokens a second between starts. The copied
routine was behind in three chains. Its round records put the loss into the first 60 tokens:
before a place is found the rule drafts one or two tokens a round where `-s auto` drafts eight,
because on text this predictable the calibrated share is too low; over the last 100 tokens `-s
gain` is ahead, and by the cost table the rounds of both cost the same. Two changes were replayed
on the records with eight drafts and not built: a depth that follows runs of whole rounds costs
0.2 to 8% on new text and moves the copied routine between -2.4% and +7% without order, and a
copy that starts after 4, 8, 12 or 24 held tokens instead of 16 is never better.

A default must be 0.7% better on its target and may leave nothing else 0.5% worse
(the rule this speed work goes by); single prompts have counted before, so that is not clearly passed. It was
decided to commit `-s gain` as an option and to leave the service on `-s auto` until the
copy-heavy requests are measured as a class (a workload of 20 synthetic requests is prepared).
The campaign's targets, 45 tokens a second on code and 40 on Turkish over HTTP, are not reached:
40.9 and 31.2 on the eight fixed prompts, which leaves 2.2 and 7.1 ms a token to find. The tables
were set from records of this model with `-M` and `-F` on the server the engine was written for,
as those of `-s auto` were.

The class was measured on 2026-12-17: 20 synthetic copy requests of 220 tokens (plain texts in
English and Turkish written again, and routines and passages copied out of a context of 31,800
tokens, some with a change asked for), a fresh server each start, three rounds in turn with the
order rotated, a run thrown away as soon as more than four processes of other sessions were busy,
medians of the server's timers, the build before with `-s auto` against this one with `-s gain`:
62.49 against 63.28 tokens a second over all (+1.3%; by pairs of rounds +1.1%, +0.5% and +3.7%,
the last pair 46 minutes apart), English texts 72.49 and 72.50, Turkish texts 72.28 and 71.88
(-0.6%), passages out of the long context 57.22 and 58.29 (+1.9%), code out of it 54.63 and 55.70
(+2.0%), the file written again 70.46 and 72.24 (+2.5%). One answer per prompt. By prompt the
spread is wider than by class: four prompts are 3.4 to 4.6% behind and nine are 1.2 to 12.8%
ahead, each of them in all three rounds; one is 1.8% behind in two of the three, six are within 1%.

Round records say where that comes from. A table of the median cycles of a round by its drafts,
fitted on the records, follows the timed differences of the 20 prompts with r = 0.92. Three
things move a prompt. The start of a copy: `-s gain` runs three checked rounds, each ended where
the draft head disagrees with the place although the copy is right (about one draft in ten),
before the first round without draft steps, where `-s auto` goes through rounds of 4 and 9; that
is about 1.5% of a request of 220 tokens, and again after each place the copy leaves. Edits: where
the text copied has a change every few tokens, the rounds of 4 and 9 of `-s auto` break (11 of 28
in the prompt that is 12.8% ahead) and the checked rounds run through the change. And where a
break falls: a round of fifteen costs the same whether one draft of it is accepted or fourteen,
so one break moves a prompt by up to 6% either way with every rule (14, 6 and 1 of 15 accepted
at the same break under three rules).

Three changes to the start were built and their rounds recorded on the 20 prompts and on the
sixteen requests above, million cycles a token by the table against `-s gain`: a place copied as
the other options copy it while `gn_d` is at most 64, -0.4% on the copies and +1.2% on new code
(two copy rounds break there), single prompts to +4.6%; the same at 32, -0.5% and +0.6%, single
prompts to +4.0%; checked rounds left after 8 tokens with a round of 9, -0.4% and +4.4% (two
rounds of 9 and 11 with no draft accepted), single prompts to +5.4%. None passes the rule, and what each gains on copies it
takes from new code, the workload the option was made for. The rule stays as it is: on copies it
is level with `-s auto` as a class, and the single prompts behind are the price of the checked
start and the place of a break.

A request asked again is copied from what the server generated before, and no test reached that:
`gen` has no earlier answer to copy from. T-AGAIN (`make check-again`, part of `make check`) asks
two requests twice of a server with each of `-s 0`, `-s 3`, `-s auto` and `-s gain`: the two answers
must be the same and those of `-s 0`, and the second time at least half of the 120 tokens must be
accepted drafts. Run three times: 108 to 117 of 120 with every draft option, the answers the same.

On 2026-12-17 it was decided to run the service with `-s gain` as it is: new code and prose are
what it gains on, copies are level with `-s auto` as a class, and the single copy requests that
are behind were taken as its price. Before the installation the tree was built anew (byte for
byte the binary of the measurements above) and the whole of `make check` run: 331 passed, none
failed. Asked of the installed service, five of the 20 copy requests and two of the eight fixed
prompts gave the answers of the measurements. To go back, the unit takes `-s auto` again.

<a id="d85"></a>**D85 - A draft block can bring its table for `-s gain`; a block trained for Turkish and code (2026-12-18).**
The table of `-s gain` ([D84](#d84)) says how often a draft of a given depth and probability is
right. It was set from records of one draft block, and it is a property of that block: another
block is sure of itself in another way, and with the wrong table the rule drafts too much or too
little. A block trained on this machine showed it. After the training its probabilities were close to
the shares that are right, so the engine's table, made for a block that is too sure of itself,
held most of its drafts back and nothing was gained.

The file of `-M` can now carry the table: the key `q4asm.gain.cal`, an array of 52 numbers of
type float32, four rows of thirteen as `gn_cal` in `src/gen.s` (depth 1, 2, 3, and 4 or deeper; the
thirteen classes of probability of `gn_edge`). `mtp_merge` looks for the key when it has taken the block,
among the metadata of that file only (a key of that name in the main files is not read), points
`gn_calp` at the numbers in the mapped file and says so on the error output (`the draft
block's file brings the table of -s gain`). A key of another type or another count is left aside
and the engine's table stays. `gn_hook` reads the table through that pointer, one load more a
draft. Nothing that is measured moved: every routine but the three of `src/main.s` behind
`load_files` is at its address (the padding there took the 157 bytes), and so is every
constant and variable, the pointer and the message being in two sections of their own behind
the others (`calvars`, `calstr`). The text does not depend on the table: a draft is only kept
when the model itself chose that token.

The block. It was allowed on 2026-12-17 to train the draft block; the model's own weights, its
embeddings and its output layer are not touched, and no file of the model is written. 1,404
synthetic requests (Turkish prose, code, English prose, Turkish about code; none of them a prompt
of the measurements or close to one, and no conversation of the service) were answered by the
model at temperature 0 on a copy of the engine that writes out the tokens and the residual of the
last block: 586,000 positions. Block 40 was written in PyTorch (its drafts agree with the engine's
on 94 to 100% of positions) and trained on the CPU against the token the model chose after the
next one, for the first draft and for those chained behind it: first 407 sequences with the
expert matrices fixed, then one pass over 1,309 sequences with all 857 million parameters at a
learning rate of 2e-5 (a third of that for the expert matrices), 654 steps in 4 h 46 min. 95
sequences were kept apart. On their 35,658 positions the first draft is right in:

| | the block as downloaded | after 407 sequences | after the full pass |
|---|---|---|---|
| Turkish prose (19,198 positions) | 63.8% | 68.0% | 69.8% |
| code (9,481) | 90.6% | 90.9% | 91.3% |
| Turkish about code (5,247) | 85.4% | 87.4% | 88.3% |
| English prose (1,732) | 65.6% | 66.7% | 67.4% |
| three drafts in a row right, Turkish prose | 18.4% | 22.7% | 24.9% |
| three drafts in a row right, code | 66.2% | 67.6% | 68.5% |

The block's table was counted on the same 95 sequences (117,574 drafts), and the block written as
a GGUF file of 915 MB with the trained matrices as Q8_0 and the table as the key above. The
weights are not part of this repository.

Measured 2026-12-18, 05:25 to 08:23, with the service's options (`-s gain -M -F -P`), a fresh
server each start, three rounds in turn with the order rotated, medians, timed at the client over
the stream; at most four processes of other sessions were busy, so both columns are a little
lower than on a quiet machine. The build and block of the service against this build with the
trained block and its table, tokens a second:

| requests | the service's | trained block | |
|---|---|---|---|
| eight fixed prompts of 220 tokens: code | 40.02 | 42.73 | +6.8% |
| the same: Turkish | 30.81 | 33.40 | +8.4% |
| ten Turkish prompts | 31.46 | 34.02 | +8.1% |
| eight new prompts of 512 tokens: code | 45.07 | 44.49 | -1.3% |
| the same: Turkish | 35.16 | 35.90 | +2.1% |
| sixteen requests: code | 44.32 | 45.40 | +2.4% |
| the same: English prose | 34.06 | 34.47 | +1.2% |
| the same: Turkish prose | 32.58 | 34.93 | +7.2% |
| sixteen requests with copies, all | 54.35 | 55.20 | +1.6% |
| the 20 copy requests of [D84](#d84), all | 63.05 | 63.23 | +0.3% |
| a context of 102,000 characters: code | 46.60 | 47.75 | +2.5% |
| the same: a Turkish summary | 32.02 | 34.42 | +7.5% |

Each prompt has one answer in both variants and all starts. More drafts are accepted on every set
(1,081 against 992 on the eight fixed prompts, 1,160 against 1,035 on the Turkish ones).

That table was measured with the first build of the change, in which the constants were 64
bytes and the variables 8 bytes further than in the service's build. With the build described
above, where they are at their addresses, two of the sets were measured again the same way
(12:13 to 12:45, at most four foreign processes busy), with the same drafts and the same
answers:

| requests | the service's | trained block | |
|---|---|---|---|
| eight fixed prompts of 220 tokens: code | 41.21 | 43.33 | +5.1% |
| the same: Turkish | 31.50 | 33.72 | +7.1% |
| eight new prompts of 512 tokens: code | 44.98 | 45.54 | +1.2% |
| the same: Turkish | 32.55 | 36.30 | |

One round of the service's build was disturbed on the new prompts (19.6 on Turkish); its two
others are 35.5 and 32.5 there, the three of the trained block 36.7, 36.3 and 35.7, so no
percentage is given for that line.

Where it is behind. On the eight new prompts the code was 1.3% behind by the median in the
first chain; one of the three rounds of the trained block was disturbed there (39.3), the two
others are +0.5% and -1.8%. In the repeat it is 1.2% ahead (45.8, 44.2 and 45.0 against 45.5,
46.1 and 43.3). The two chains say no change for the code of that set.
Single prompts that are copies move either way, as with every change of the drafts
([D84](#d84)): the file written again -1.7%, a Turkish text written again -0.7%, an English text
written again +5.5%; one English prompt among the copies -2.6%, where the four English prompts of
the sixteen requests are +1.2% together. By whole sets nothing is more than 0.3% behind.

The campaign's targets, 45 tokens a second on code and 40 on Turkish, are not reached with it:
42.7 and 33.4 on the eight fixed prompts, 43.3 and 33.7 in the repeat. A second pass over the same data is not expected to
close that: from the 407 sequences to the full pass the first draft on Turkish rose by 1.8
points.

Checks. With the change `make check` passes whole with the downloaded block (341 lines, none
failed), and T-SPEC and T-AGAIN pass again with the trained block as the file of `-M` (100 lines,
none failed). T-SPEC has three new cases ([testing.md](testing.md)): with a table of zeros in the
file the engine drafts less (166 drafts against 529 over the prompts) and the tokens stay the
same; a table of 51 numbers and one of 52 integers are left aside, and the drafts are then
those of the engine's table (48 of 55 accepted in both). A key of that name in the main files
has no test: it would need a copy of the model. An independent review of the first build found
no defect and asked for what the build above does: the key read from the file of `-M` only, the
constants and variables at their addresses, the copies of the test removed on every exit. The
trained block is a file outside the repository, as every weight is.

<a id="d86"></a>**D86 - A draft head in two stages, kernels for passes with drafts, other first thresholds (2026-12-20).**
Two pieces of work, the second from a second working session, adopted together.

**The draft head.** Its best row is nearly always among the frequent tokens, yet every draft step
computed all rows. The first 16,384 rows are now a matrix of their own (`mtp.head1`, 19 MB, half on each
socket); its last 2,048 rows follow the prompt, the token a round starts with and the drafts the
whole head named. A draft step computes these first. If the best has a probability from 0.2 to 0.9 among
them, the head's other rows are computed as well (the 14,336 fixed ones are not computed again) and
the best of all is the draft. This holds for `-s gain` at temperature 0; every other mode runs the code it ran
before. The first stage alone makes a draft step 3.8 million cycles instead of 6.15 (with a head of 65,536
rows). The band was chosen on 32 prompts that are not among those of the tables below.
`data/draft-ids.txt` is now 24,313 ids instead of 8,426 ([usage.md](usage.md)).

**The second session's part.** The head has 32,768 rows instead of 65,536 in every mode. The upper
bits of Q6_K are unpacked without a detour, and the output layer takes four tokens at a time. The batch job
of the delta rule takes groups of nine, so that eight drafts and the current token are one group.
Matrices below 4 MB are split in half (`node_split` 128, was 144). `gn_tau` begins with 0.420, 0.405 (was 0.331,
0.331) and `gn_sig` with 0.610 (was 0.545). One by one the three kernel changes were within the spread when they
were screened (+0.05%, +0.12% and -0.01% of the cycles of four requests); they were taken as part of the
whole that was measured.

**Speed.** Both parts together against the service's build, HTTP, 220 and 512 tokens, the
builds in turn, 5 and 3 rounds. A file system job of the machine disturbed the night in bursts: 44 of 296
requests of the five builds were 5 to 29% behind the best round of the same request. The drafts do not
change from round to round, so a disturbance only slows; the first two columns take the best round of
every prompt, the others the median of the rounds. Tokens per second:

| requests | before, best | D86, best | before, median | D86, median |
|---|---|---|---|---|
| eight fixed prompts: code | 45.47 | 46.75 (+2.8%) | 42.57 | 45.14 |
| the same: Turkish | 34.91 | 35.39 (+1.4%) | 34.78 | 34.93 |
| eight other prompts: code | 44.20 | 45.06 (+2.0%) | 43.33 | 44.22 |
| the same: Turkish | 34.32 | 34.66 (+1.0%) | 33.59 | 33.92 |

This is not the measurement the rule of this project asks for. It was decided to take the build all
the same. Open: the repeat on a quiet machine; copies and requests asked again, where the two-stage
head with the old kernels was 2 to 3% behind on some sets in a single round; requests with a temperature
above 0, whose drafts now come from half the rows.

**Placement.** Unlike earlier changes this one does not keep the code at its addresses: `mv_run`
and what follows it in `blas.s` stand 22 bytes on, a group of kernels in `qdot.s` 2 bytes back. The groups of nine
also bring back an address conflict (4 KB) that groups of seven avoided. Both may cost speed and were measured
with the rest, not apart.

**Checks.** `make check` with the trained block: 341 lines, none failed. Answers equal to plain decoding,
text and count, on eight prompts of 1,024 tokens, sixteen copies and rewrites, eight prompts with structured
output and Turkish with code, four requests on a conversation of about 100,000 characters, and eight
prompts asked two at a time in two pairings. Two independent reviews by reading found no defect.

<a id="d87"></a>**D87 - One branch; the program finds the machine when it starts (2026-12-24).**
Asked for on that day: all branches merged into `main`, and a program that turns on what
suits the machine it runs on by itself.

**Before.** Four branches. `main` and `dl360p` (the same source, the second with the
server's record) were for the server: AVX kernels, a private copy of every matrix, 24
threads on fixed cpus. `laptop`, branched at `fa0f1f3` (2026-12-10) and 44 commits behind,
had AVX2 and AVX-VNNI kernels in the place of the AVX ones, left the expert stacks in the
mapped file, and pinned its threads by a table for a Core Ultra 5 225H. `mbp2019` added
`NOVNNI` and `MACOS` to the assembler's command line for a Core i5-8279U under macOS.
What a build did was fixed when it was assembled, by the branch and by symbols.

**Decided.** One branch and one build. `src/zenv.s` is the entry point and asks: CPUID for
AVX2 and AVX-VNNI; the cpus the process may use, each asked on itself for its core, its
kind and its memory node; `sysinfo` for the memory. From that it takes

- the kernels: for AVX those of `qdot.s` on the private forms; for AVX2 and for AVX-VNNI
  those of the two branches, now `src/kfile.inc`, assembled once for each level, on Q8_0
  rows in the order of the file (plus 128 for `vpdpbusd`) and on K blocks as the file
  holds them;
- the copy: every matrix when the memory is 1.5 times the copy and the copy has a use
  (the private K forms, which only the AVX kernels read, or a second memory node);
  otherwise the expert stacks stay in the file. An AVX machine without that memory reads
  them with the K kernels the engine had at `fa0f1f3`, which are the third assembly of
  `kfile.inc`. Below the copy plus 4 GiB the experts of a pass are read ahead, which was
  the `MACOS` build's alone;
- the threads: one per core that is not a low-power core, and their cpus.

`Q4ASM_ISA` and `Q4ASM_MEM` override the first two, for the checks.

**What was not taken from the branches.** The laptop's limits (256 tokens a batch, 8
checkpoints, 2 kept conversations, 4 ends of prompts): `main`'s stay, and a machine with
little memory keeps more state than it would choose. The first design for the integrated
GPU (`zgpu.s`, the helper `q4gpu.c`), which the branch had measured 30% slower and left off:
kept in `gpu/first/` as the record, not built, and its hooks in `blas.s`, `model.s` and
`thread.s` are not in `main`. `gpu/q4g` is as it was, a program of its own (`make q4g`):
the engine does not start it, and whether a prompt goes to the GPU is still the user's
step. The option of the laptop branch to put the main thread on efficiency cores
(`PIN_E_FIRST`, off there) is gone.

**The code of the server does not move.** How the kernels of `qdot.s` lie on the cache
lines was measured ([D86](#d86) is the one change that moved some). So nothing was
inserted into a file that is linked before them. The new files sort last (`z*.s`) and are
linked last; their constants are in `.text` and their variables in a section after
`.bss`, so that `.rodata`, `.data` and `.bss` keep their sizes. The other files reach
them through eleven instructions that replace instructions of the same length:

| Where | Was | Is |
|---|---|---|
| `mv_begin` (`blas.s`) | `call type_row_bytes` | `call env_mv_fix`, which sets the kernels of `kfile.inc` where they are in use and goes on to `type_row_bytes` |
| `mv_act` (`blas.s`) | `jmp act_q8kp` | `jmp env_act`: the activation in the order the kernel reads |
| `model_localize`, `loc_job` (`model.s`) | `call loc_type` (4) | `call env_loc_type`; in the loop that sizes the copy `call env_loc_pick`, which leaves an expert stack out |
| `loc_job` | the first two instructions of the Q8_0 copy | `jmp env_q8copy` and three bytes of filling: the rows in the order of the file, or back to the copy for `qdot.s` |
| `model_localize` | `call tab_local` | `call env_tab_local` (the same, but for `Q4ASM_TEST=localize`) |
| `ffn` (`model.s`) | `mov rbp, [rip+ws_base]` | `call env_ffn` and a two-byte no-op: the read-ahead, then the same load |
| `pin_self` (`thread.s`) | 69 bytes that computed the server's cpu | `jmp env_pin` and 64 bytes of filling |
| test-linear (`main.s`) | `call find_tensor` | `call env_find_tensor` (the same, but for `Q4ASM_TEST=localize`) |

The entry point is given to the linker (`-e env_start`); `_start` is unchanged and gets
the default number of threads as `-t n` in front of its arguments. Checked: the `.text`
sections of `blas.o`, `model.o` and `thread.o` have the sizes they had; of the 409
symbols of `.text` in the build of `d279755` none has another address in this build; every
symbol of `.rodata`, `.data` and `.bss` lies 8 pages (32,768 bytes) on, so its place in
its page and its cache line is the same.

On the server the program finds AVX, two nodes and 128 GB, and so runs the instructions
it ran, at the addresses they had, on the same forms of the weights, with 24 threads on
the same cpus. What is new on that path: a compare and a jump in `mv_begin`, `mv_act` and
`ffn` (a few a product, 40 a pass), and at the start about a hundred system calls that
visit every cpu once (two for each of 48). **That the speed there is what it was is expected from this and not
measured**: the merge was made on the laptop.

**Checks (on the laptop, Core Ultra 5 225H, while another session ran its own checks of
the model on the same machine).** T-ISA, new: a file with one matrix of each of Q8_0,
Q4_K, Q5_K, Q6_K, four stacks of experts and a Q8_0 matrix whose rows are not whole
blocks of 256, multiplied with every choice of kernels and
of the copy (avx, avx2, vnni; copy, file): within 2e-4 of NumPy on the decoded blocks
with the activation quantized as the engine does, and the same bytes among the six. One
exception came out of the check: a stack of experts in Q8_0 that stays in the file is
multiplied by `kern_q8`, a block at a time, and its copy eight blocks a step, so the last
bits differ between file and copy. This model's expert stacks are K types; it is left so
and the check compares that case among the choices with the same copy. The
copy for the AVX kernels on their private forms is the server's path, so the server's
kernels and placement code ran here on that file. With the VNNI bias shifted by 6 bits
instead of 7 the check fails. On the model, the logits of 48 tokens (47.7 MB) are the
same bytes in seven runs: AVX-VNNI with batches of 16, 1 and 5, AVX2 with 16 and 48, AVX
with 16 and 1. The state of the other checks on this machine is in
[machines/laptop.md](machines/laptop.md#what-is-verified). **Not run**: T-TOK and T-FWD
(no llama.cpp tree on the laptop), so the tie of this build to llama.cpp rests on those
runs of `d279755` and on the bytes above; `make check` on the server; the model with a
private copy of every matrix, which needs the server's memory; anything on the MacBook.

**Speed on the laptop (the same day, after the checks;
[machines/laptop.md](machines/laptop.md#speed)).** In turn with the `laptop` branch's
build on 12 threads, this build is no slower on any of three commands (a prompt of 677
tokens one token a pass: 57 to 64 s against 62 to 82 s). The three kernel families
against each other, which the branch had not recorded: in generation they are equal
(14,116 to 14,303 Mcycles for 96 tokens, medians of eight rounds with a warm page
cache); on single products of a prompt batch AVX-VNNI needs 11% and 15% fewer cycles
than AVX on Q8_0 matrices and the same or fewer on the experts, so the choice for this
machine stands. The AVX2 kernel for Q8_0 without VNNI needs 24% and 11% more than the
AVX kernel here; whether that holds on a processor without efficiency cores, the
MacBook's, is open, and `Q4ASM_ISA=avx` is the way to see it there. Whole prompts in
batches of 128 did not settle anything on a machine whose page cache cannot hold the
experts beside a desktop. The branch's build from a clean checkout starts 24 threads on
this machine's 14 cpus (48 tokens in 62 s, 4 s with `-t 12`); this build starts 12.

**The order of the files in the link is the locale's.** `$(wildcard src/*.s)` gives
`math2.o` before `math.o` (and `zk_avx2.o` before `zk_avx.o`) under `en_US.UTF-8` and
after it under `C`; it was so before this decision. The two orders differ in where the
code of those four files lies and, by 16 bytes, where 110 constants lie; no other code
moves. The checks above ran on the build of `en_US.UTF-8`. Which order the server's
builds had is not known from here, so the order was not fixed in the Makefile: fixing
it to the wrong one would move those constants on the server.

<a id="d88"></a>**D88 - What mini-vllm does; requests that arrive while others run, measured (2026-12-24, on request: take what is useful from it).** mini-vllm
(`kishorhange111/mini-vllm`, read at `bf1af35`, MIT) is a serving engine of 535 lines of
Python around a hand-written GPT-2 pass, with benchmarks of as many lines again, built to show three ideas of vLLM and to measure
each: paged key/value memory, continuous batching with chunked prefill and preemption,
and prefix caching. vLLM itself was gone through in [D32](#d32); what this adds is the
measurements, and one thing the engine did not have.

| mini-vllm | Here |
|---|---|
| The key/value cache as a pool of reference-counted blocks of 16 tokens; a sequence grows a block at a time; a full block is found again by the hash of its tokens and of all before it | Not taken. The state of this model is more than keys and values: linear attention keeps 2 MB a block, in 17 sets of 66 MB, and a prompt can only start from a saved copy of a set, which is what the checkpoints are ([D49](#d49), [D50](#d50)). The attention cache is address space taken at the start that the system fills as it is written, so it grows by pages already. What blocks would save is the copy when a conversation is left and brought back ([D25](#d25)), a second or two |
| Every step gives each running sequence the tokens it still needs within a budget, so a part of a prompt and the next tokens of other sequences share one pass | Partly there. Two requests that generate share a pass; a prompt is not merged with a generation, they take turns, 32 prompt tokens and then eight passes of the generation ([D35](#d35)). One pass for both is the step this engine has not taken; it changes the delta rule's job for a batch ([D77](#d77)) and would be measured on the server with the benchmark below |
| When the pool is full the newest sequence gives its blocks back and is computed again later | Not needed: all memory is taken at the start, and of the kept conversations the oldest gives way |
| As many sequences at a time as it is told (64 unless told; measured with 32 and 128) | Two, and a queue of eight. Each sequence has its own state sets |
| Tested to give, token for token, what one sequence at a time gives, also under preemption | The same rule here: T-TWO, and the two and three requests at a time of T-SRV |
| The benchmark: a seeded set of requests, all waiting at the start or arriving at random at a multiple of what the same machine completes; time to the first token and between tokens as p50 and p99; every request's timings in a file and the tables made from that file | **Taken**: `tests/bench_live.py` |
| Its published rows, a test that makes the published tables from them again, and a correction of an earlier headline kept in the README | Not yet: nothing measured with the benchmark is published here but the first run below, whose rows are not in the repository |

Its own numbers are worth keeping beside [D35](#d35): continuous batching gave 1.21
times the tokens per second of batches that wait for each other, and took the 99th
percentile of the time to the first token from 3.34 s to 0.04 s (at 0.75 of the load the
waiting batches complete). The larger gain is in the wait, as here (15 to 23% more
tokens per second for two requests, and the second starts at once). The token budget of
a step made little difference at its load: with the smallest, 256 tokens, the 99th
percentile of the time to the first token was 0.10 s against 0.04 to 0.05 s with more.

**`tests/bench_live.py`.** `burst` sends a seeded set of requests at once (half ask
about a document of their own, half ask for a text; temperature 0); `live --load x`
sends the same set at random moments (Poisson), at x times the requests per second the
bursts of the same name completed; `report` makes the table from the rows in
`build/bench-live.jsonl`, pooling the requests of the seeds; a run whose row is there
with no failed request is not run again, and a run with a failed request stays out of
the figures. T-LIVE (`make check-live`, in `make check`, no model) is its `selftest`:
the arrivals, the percentiles, the interval of a mean, the lines of a stream, four
requests against a stand-in for the server, the keys, the options, the table on rows
written by hand; it fails with each of 24 errors put into the file. The time to the
first piece and the gaps between pieces are those of the stream: a piece holds several
tokens where drafts were accepted.

**A first run, on the laptop** (the build of [D87](#d87), 12 threads, next to a desktop;
a fresh server for each run, 8 requests a run, seeds 0 and 1). It shows that the
benchmark runs against the server and what it reports; the numbers are that machine's on
that afternoon and say nothing about the server.

| | First piece p50 | p99 | Gap p50 | p99 | Tokens/s | Mean latency |
|---|---|---|---|---|---|---|
| All 8 waiting at the start | 64.0 s | 102.8 s | 87 ms | 1,761 ms | 3.3 ± 1.5 | 61.0 s |
| Arriving at 0.75 of what the bursts completed (0.064 requests/s) | 3.8 s | 16.9 s | 74 ms | 485 ms | 2.0 ± 0.6 | 8.6 s |

No request failed and no prompt token came from the cache. The first runs of the first
version corrected the benchmark itself, which no check of its arithmetic would have
found: the share of the two kinds of request followed the seed (seven texts and a
document with one seed, the reverse with the next, 6.8 against 0.8 tokens/s), and a
`live` run on the server that had just served the burst took 1,024 of its prompt tokens
from the conversations that server kept. The share is now the same for every seed, the
table has a column for the cache, and every run starts a server.

**Review.** A second reader, given the file, the clone of mini-vllm and this entry, and
not the author's view, found that a run in which requests failed counted as done and
went into the means, that the key of a `live --load` run held the rate, which changes
when a burst is added, and that two rows of one seed counted as two runs; that a line
cut off in the file stopped every later command and a line of the stream in another
form lost the run; and four statements about mini-vllm above that its sources do not
bear (its size, its number of sequences, the token budget, what was taken). All are
corrected. Its count of what `selftest` caught, 32 of 60 errors, is why the request
path now runs against a stand-in for the server in it.

**Not done.** The measurement this was taken for: the server's two requests at a time
under arrivals, with and without a long prompt beside a generation, on the server.
Whether one pass for a part of a prompt and the tokens of the other request would pay
is a question for that measurement, not for this laptop.

<a id="d89"></a>**D89 - The branch of the AArch64 port merged; of two ports to the laptop, the one that chooses at the start (2026-12-24, on request: go on merging all branches, here and on GitHub).**
One branch was left outside [D87](#d87): `claude/confident-cannon-r0smfp`, 25 commits on
`d279755`. It holds two things. The first is the branch `laptop` put on the engine of
2026-12-20 a second time, by another working session and in another way than D87: a
table of that machine's cores in `src/thread.s`, 12 threads by default, the expert
stacks left out of `model_localize`, kernels for K rows in the file's form in a new
`src/qdotf.s`, and the smaller limits of the old branch in `src/gen.s`. The second is
built on it: the start of an AArch64 port (`a64/`, [arm64.md](arm64.md)) and nine checks
that need no model.

**Chosen.** For the laptop, what `main` has: D87 decides when the program starts, in one
build for every machine, and the branch's port is a build for one. So `src/blas.s`,
`src/model.s`, `src/thread.s` and `src/gen.s` stay as they were on `main`, `src/qdotf.s`
is not taken (`src/kfile.inc` has kernels for the same rows, for AVX, AVX2 and AVX-VNNI),
nor the default of 12 threads, nor `gpu/first-design/` (`main` has the two files as
`gpu/first/`; the notes the branch put at their heads, that they are not built and why,
are taken), nor the branch's `docs/machine.md` (its facts about the machine, the model
of the processor, clocks, caches, settings and tools, are now in
[machines/laptop.md](machines/laptop.md); its list of the processor's flags is not). Everything else is taken:
`a64/`, its record, the checks, and what they need in `src/main.s`: `test-math`,
`test-linear -b N`, and an option without a value as the last word of the line ending
with the usage text instead of a fault.

| Check | New on `main` | Needs |
|---|---|---|
| T-ARGS | 55 command lines: 38 that name no command, stop where a value should follow or name a command that does not exist or lacks its file, which must end with the whole usage text, and 17 complete ones, which must run | nothing |
| T-LIST, T-DEQUANT, T-LINEAR on files the tests write | the tensor table, every element type, the float kernel | gguf-py |
| T-EXP, T-MATH | the exponential, and the functions and vector helpers built on it | NumPy |
| T-KFILE | the integer kernels for rows in the file's form, one activation and several | gguf-py |
| T-TOKFILE | the tokenizer on a vocabulary the test writes | nothing |
| T-POOL, and the others for the port | `make check-a64` | the cross binutils and `qemu-aarch64-static` |

**T-KFILE and the kernels of `main`.** The check was written for `src/qdotf.s`. It now
asks the x86 engine which levels its processor has, and runs it with the weights in
the file's form (a stack stays in the mapped file, a K matrix is copied as it is, and a Q8_0 matrix
of whole blocks of 256 is rewritten in the form its kernel reads) and the
kernels of each (`Q4ASM_ISA`, `Q4ASM_MEM=file`, `Q4ASM_TEST=localize`).
On the laptop: 1,257 products, each equal to NumPy within 2e-5 of the sum of the
magnitudes, a batch of up to 40 activations equal to single products bit for bit, and
every product with the same bits with AVX, AVX2 and AVX-VNNI kernels, with 1, 2 and 4
threads and in the AArch64 port. The checksum of the outputs that the branch recorded
for `src/qdotf.s` is the checksum now: five implementations of these kernels, three of
them never compared with the other two before, write the same bits. T-ISA reaches the
kernels for several activations only through the model; this check reaches them without
it. One difference is stated in the check: where the engine places Q8_0 rows as a model
run does, the large matrix gets a kernel for several activations, which `kern_q8` has
not, and its sums are formed in another order; those products are compared with NumPy,
with single products and among the levels, and the Q8_0 rows are run a second time
unplaced, for the comparison with the port. The check fails on each of four faults put
in: a wrong scale in the 256-bit loop of the Q4_K and Q5_K kernels for several
activations (AVX2 and AVX-VNNI fail, AVX passes), a wrong shift in the Q6_K kernel (all
three), no kernel for several activations chosen in `src/zenv.s`, and the check itself
asking for AVX under every name.

**Where the code lies.** `src/main.s` lies in the middle of the link, so what it gains
moves every file behind it; [D87](#d87) put all of its code behind the kernels for that
reason. The test commands are 1,103 bytes of code and 105 of constants. The `.skip` that
ends the code of `src/main.s` (it was 18 bytes, there to keep what follows a multiple of
256 bytes from where it had been measured) is now 3,011, and a second one of 3,991 ends
its constants, so that each grew by one page exactly. `nm` of the build before and
after: the 231 symbols of code before `src/main.s` and its own `_start` did not move,
the 274 behind it moved by 4,096 bytes, and five of `src/main.s` itself by 85 or 1,103;
of the 444 read-only symbols 261 moved by one page and 183 by two; the 471 of data by
two. The new constants stand at the end of the file's constants, and the usage text is
written in two pieces, so that no constant between them moved otherwise. A page keeps
what a multiple of 256 keeps, and the place of everything within its page as well. What
it does not keep is the distance between the code before `src/main.s` and the code
behind it. The build now stops when the code or the constants of `src/main.s` have
another size than the Makefile names (`MAIN_SIZES`).

**The layout that is kept is not the one that was measured.** The review of this merge
built the commits before it. The kernels were last measured at `74a29ad`
([D86](#d86)). The commit after it, `d279755` (2026-12-20, LoRA adapters), added
`src/lora.s` before `src/main.s` in the link and code to `src/blas.s`, `src/main.s`,
`src/model.s` and `src/qdot.s`, and left the `.skip` at 18: of the 396 symbols of code
that both builds have, five kept their place and two moved by a multiple of 256 bytes;
`kern_q8r` moved by 3,850 bytes, `fwd_batch` by 3,864. No entry here records a
measurement of that commit. D87 showed that nothing moved against `d279755`, and this
entry that everything outside `src/main.s` kept its place or moved by whole pages
against it: both are true, and neither says that the kernels lie where they were
measured. The padding is kept all the same: it keeps what lies behind `src/main.s` at
its place within a page, which is the most that can be kept when a file in the middle
grows. Whether that is worth anything is for the measurement in "Not done". The
comments at the other `.skip` of `src/` still say "from where it was measured"; they
say what each padding was put there for, and are left as they are.

**Verified on the laptop**, with the build before the merge (`8646976`) beside the merged
one: the logits of 48 tokens, 16 a batch, are the same 47.7 MB; `gen 48` ends in the
same state. T-ISA, T-CHAT, T-TWO (3 of 3), T-BATCH but for its step with `-P` (which
needs 11 GiB more than is free here), `q4asm-macemu` with the same logits as the Linux
build, and the eleven checks that need no model pass. `make check-a64` passes with the
x86 engine of `main` beside the port, as the branch's own tree does on the same machine.
T-SPEC: 75 cases, 0 failed. On the build before the merge 10 of the 55 lines of T-ARGS
end with a signal, which is the fault that was corrected (the check as it now is fails
38 there, 28 of them only for the line of `test-math` that the old usage text lacks).

Single products (`bench-mv`), the two builds in turn, ten rounds, Mcycles of the
product's jobs per MB of weights, median (least to most): no difference beyond the
spread of either build.

| Product | Before the merge | Merged |
|---|---|---|
| Q8_0 `attn_q`, 128 activations | 1.056 (0.921 to 1.109) | 1.054 (1.005 to 1.076) |
| Q8_0 `ffn_up_shexp`, 128 | 1.260 (1.214 to 1.496) | 1.306 (1.212 to 1.509) |
| Q4_K expert stack, 128 | 3.361 (3.216 to 4.080) | 3.364 (3.232 to 3.909) |
| Q6_K expert stack, 128 | 2.867 (2.734 to 3.192) | 2.833 (2.738 to 3.096) |
| Q4_K expert stack, 16 | 0.460 (0.428 to 0.525) | 0.443 (0.431 to 0.490) |
| Q8_0 `attn_q`, 1 | 0.047 (0.047 to 0.052) | 0.049 (0.047 to 0.050) |

These are the laptop's kernels (`src/zk_vnni.s`, behind `src/main.s`, a page further
than before). They say nothing about the server's, which lie in `src/qdot.s` and moved
by the same page.

T-SRV was started against the merged build and stopped after seven minutes at the
owner's word, before it reported anything: the laptop could not be used while it ran.
It is not run. What it would have covered of this merge is the reading of the options
in `src/main.s` on the way to `serve`, which T-ARGS covers for every option before
`test-exp`.

**Review.** A second reader, given the merge, both parents and this entry, and not the
author's view, found no defect in the merged code or checks, and found the statement
above about the layout: this entry and the rule in
[agent-engineering.md](agent-engineering.md) said that the kernels lie where they were
measured, which has not been so since `d279755`. It also found statements carried from
the branch that are false on `main` (a file of `src/` that is not there, a count of
lines, what `test-linear` does not reach), counts in this entry that did not hold (ten
checks for nine, 232 symbols for 231 and `_start`, "five runs" of products that have
four), and tables of [testing.md](testing.md), [plan.md](plan.md) and
agent-engineering.md that the merge had not brought up to date. All are corrected. Two
of its points changed what is checked: the usage text is written in two pieces and no check
looked at the second, so T-ARGS now asks for the last line too; and nothing stopped a
later change of `src/main.s` from breaking the padding, as `d279755` broke the 18
bytes, so the Makefile now does, for the code and the constants of that file. A file
added before it in the link, as `src/lora.s` was, or code added to another file, it
does not see.

A third reader then checked the corrections, after the merge was committed. It
confirmed the numbers above from builds of its own and found five statements that were
still inexact, among them the count of T-ARGS on the old build and the form of placed
Q8_0 rows; they are corrected in the commit after the merge.

**Not done.** T-SRV and T-AGAIN with this build, anywhere. `make check` on the server and a measurement there, against the build of
`74a29ad`: that is the comparison which says what `d279755`, D87 and this entry cost or
gain together, and whether the padding is worth keeping. T-TOK and T-FWD need the
llama.cpp tree and were not run. The port on a processor: everything ran in an
emulator.

**The branches are deleted (2026-12-25, on request).** `dl360p`, `laptop`, `mbp2019` and
`claude/confident-cannon-r0smfp` are gone from GitHub, and `laptop` from the working
copy; every commit of theirs is in the history of `main` (their last ones: `871e9c6`,
`bd6beaa`, `e532c58`, `c430e4b`). The port goes on on `main`. A session that still has
the port's branch and pushes it makes the branch again; what it adds is merged as this
was.

<a id="d90"></a>**D90 - What was missing in the engine and needs no model to be checked: eight groups (2026-12-25, on request: update the README and do what is still missing in the engine).**
A survey of the whole repository came first, by reading only: 306 items, of which 200 are
open and 106 were closed or rejected by a later decision. What the 200 need: 58 no model
and any machine, 54 the model on the laptop, 39 the server, 30 a decision, 8 the MacBook,
2 an ARM machine; for 9 the survey could not say. The list of what is open is now in one
place, [plan.md](plan.md#open).

**Chosen.** What can be done and verified without the model, in eight groups. They hold 19
of the 58 items; others of the 58 were corrections of documents, made the same day. The
rest was left for these reasons. The owner had said on 2026-12-24 that heavy runs on the
laptop keep him from using it, so nothing that loads the model was started. The server,
the MacBook and an ARM machine were not at hand. The items that need a decision are the
owner's. The next milestones of the AArch64 port are work of their own
([arm64.md](arm64.md#milestones)). What is left of the 58 is mostly checks, and is in the
list.

**The eight groups.** "Before" is the build of `84d3c8f`.

- **A request file that cannot be opened** (`src/chat.s`). `req_file` had `mov edx,
  e_reqsave_n` above the line that defines the constant. GNU as takes such a name for an
  address, so the instruction read memory at address 0x22. With `-L` and a directory that
  is missing or cannot be written, the server ended with a fault on its first chat
  request, since `946af80` (2026-12-10). It is `offset e_reqsave_n` now and a two-byte
  no-op, 7 bytes as before. T-ABS, new (`make check-abs`), looks for this mistake in every
  object of the three builds; on the objects of `84d3c8f` it names this one instruction in
  each. The remains of the
  ten-second quantum that [D35](#d35) took out are marked in the source as dead; their
  instructions stay, since the code and the variables behind them would move.
- **Output that was lost without a word** (`src/io.s`, `src/util.s`, new `src/zzio.s`;
  `a64/io.s`, `a64/util.s`). `out_flush` and `out_bytes` did not read what a write
  returned: `q4asm env > /dev/full` ended with status 0. A short write is continued now, an
  interrupted one made again, and any other failure ends the program with `q4asm: cannot
  write to standard output` and status 1. The command `serve` drops the output, as
  before: it prints a line when it has read or saved its conversations, and would end
  when a journal restarts. The old places call or jump to the new file through instructions of the same
  length, with filling. T-IO, new (`make check-io`), has 25 cases; before, 10 passed.
- **A dimension of 0, and sizes that wrap** (`src/gguf.s`, `a64/gguf.s`). A tensor with a
  dimension of 0 passed the reader. It is refused with a message; the 77 bytes came out of
  the padding of the file, which has 9 left. That sizes wrap in a row or in the third and
  fourth dimension was refused already and had no case. T-GGUF has 11 more files for both.
  A tensor without dimensions is still read as one element, as gguf-py reads it.
- **The tokenizer** (`src/tok.s`, new `src/ztok.s`; `a64/tok.s`). A piece of more than
  65,536 bytes was merged in parts of that length, which gave other ids than BPE defines;
  it is merged as one now, in tables mapped for its length and given back. A vocabulary
  without a token for one of the 256 bytes lost that byte of a text; such a file is
  refused. An empty array of tokens or of merges ended with "out of memory" and has its
  own message. The calls came out of the padding of `src/tok.s`. T-TOKFILE has five more
  texts and three vocabularies that must be refused, T-GGUF three more files; before,
  T-TOKFILE fails on six texts and the three vocabularies. The recorded checksum of
  T-TOKFILE is a new one, because its vocabulary now has all 256 bytes and there are five
  more texts.
- **The engine's numbers against the file** (new `src/zhparam.s`, `src/model.s`). The
  widths, counts, rope and PLE constants are constants of the source, and a file that
  states others was run with the wrong ones. `hp_check` compares 38 keys of the metadata
  before the first tensor is looked up, and stops with the key, the value found and the
  value expected. `model_init` begins with a jump to it, in the place of three
  instructions of the same 5 bytes together. A key the file does not have is not checked.
  T-GGUF has 105 more files for it, 64 that must be refused and 41 that must pass.
- **The command line** (`src/main.s`). The port of `serve` was looked at after the model
  files were opened; it must be a number from 1 to 65535 and is checked first. The usage
  text names every command and option. The options are read by a loop over a table and may
  stand in any order, each once (`--lora` and `--lora-scaled` up to eight times together); a number with something behind it, which was read up to
  there (`-t 2x`), ends with the usage text. All of it lies in the two paddings of
  [D89](#d89), and `MAIN_SIZES` holds. T-ARGS has 225 cases instead of 55; before, 177 of
  them pass.
- **The memory of a Mac** (`src/macos.s`). The macOS build had no call that tells the
  memory, and `env` printed "not known". It asks `sysctl` for `hw.memsize` now. On the
  8 GB MacBook the rule gives the choice it gave before; a Mac with more than the copy
  plus 4 GiB stops reading the experts ahead. The code of the layer is padded to one more
  page, so that what lies behind it in the macOS builds keeps its place in a page. The
  Linux build has none of this code. T-MACENV, new (`make check-macenv`), fails on the
  programs of `84d3c8f`.
- **The checks themselves** (`Makefile`, `tests/`). `make check-nomodel` runs the checks
  that need no model, no llama.cpp tree and no server, and `make check` begins with it,
  then asks for the model, the dumps of `make refs` and the llama.cpp tree before a check
  loads the model.
  New in it, beside the three above: T-PLACE (`make check-place`), which compares where
  the code lies, and how the constants and variables lie in their pages, with the list
  `tests/place.txt`; T-MACHO as a script (`make
  check-macho`), which was a reading by hand; `make check-macemu`, the checks without the
  model through `q4asm-macemu`; the part of T-ISA on the written file (`make
  check-isa-file`); and T-MAKE (`make check-make`), the targets of the Makefile against
  themselves. `EXP_BITS=1` and `MATH_BITS=1` print the two checksums that had no command.

**Where the code lies.** `nm` of the build of `84d3c8f` and of this one, both linked under
`en_US.UTF-8`:

| Symbols | Not moved | Moved |
|---|---|---|
| Code | 497 | 10 of `src/main.s` by -269 bytes, 8 of `src/gguf.s` by 21, one of `src/tok.s` by 23 |
| Read-only data | 0 | 444, by 4,096 |
| Data | 0 | 40, by 4,096 |
| Variables | 0 | 426 by 4,096, and `_end` by 4,152 |

No code symbol of a file that was not changed moved, and none of the files with the
kernels. In the macOS builds the code before `src/macos.s` did not move and the 274
symbols behind `src/main.s` moved by one page; there `src/main.s` has a padding of its
own, since a system call is 5 bytes and not 2, and the Makefile guards its size too.
The data moved by a page because the new code at the end of the link is 2,077 bytes and
1,992 were free before the next page. A `z*.s` file is not always linked last: a name that
sorts before `zk_avx.s` or `zk_avx2.s` puts its code before those kernels. So the output
file is `zzio.s`, and the code of `zhparam.s` lies in a section of its own, `zcode`, which
the linker puts behind `.text`. The program has 306,688 bytes; it had 294,344. Against the
list recorded for `84d3c8f`, T-PLACE names the nine symbols of `src/gguf.s` and
`src/tok.s`, two new labels, and that the instructions of `model_init` begin elsewhere,
which is the jump to `hp_check`. `tests/place.txt` was then written anew from this build,
with the three `zk_*.s` files, which hold the kernels for AVX2 and AVX-VNNI.

**A long piece costs more.** With the model's vocabulary (248,320 tokens, 247,587 merges)
a long piece without a break takes 3 to 5 times as long as before. Measured by the
verifier on the laptop, one thread, with a file that holds the model's tokenizer only, and
two test builds whose `tokenize` reads the text from a file:

| One piece | Before | Now |
|---|---|---|
| 1 MiB of random lower-case letters | 0.67 s | 3.23 s |
| 4 MiB of them | 3.62 s | 17.25 s |
| 16 MiB of them | 17.50 s | 84.50 s |
| 16 MiB of the vocabulary's letter tokens | 31.75 s | 123.08 s |

The first two, run again for this entry with the same builds: 0.75 and 3.01 s, 3.26 and
17.82 s. A request may have 16 MiB, so one request can hold the server for two minutes
where it held it for half a minute. A long piece also maps 9 bytes for each of its bytes,
and when the system refuses them the program ends, the server too. Text with breaks is not
affected (8 MB of short pieces: 0.906 s before, 0.905 s now). The ids are right now and
were not before; what the cost should be is open. (Settled by [D168](#d168): 16 MiB take some four seconds.)

**Changed while the eight were put together.** T-ABS runs its tools in the C locale: in
French and four other languages it did not find its own examples. `out_write` asks whether
the program is a server before it makes an interrupted write again: as it was, a server
whose standard output is a full pipe would not have ended on SIGTERM. The stand-in for the macOS kernel answers 8 GiB, the MacBook's memory, and not that
of the Linux machine: with the laptop's 31,574 MiB `q4asm-macemu` no longer read the
experts ahead, and the checks with the model would not have run that loop of the macOS
layer here.

**Verified on the laptop**, on the tree with all eight and the corrections under
"Review". `make check-nomodel` passes: T-ARGS
225 of 225, T-GGUF 148 of 148, T-IO 25 of 25, T-TOKFILE 86 texts and three vocabularies
refused, T-KFILE 1,257 products with the recorded checksum, T-ABS the objects of the
three builds without a failure, and T-LIVE, T-LIST, T-DEQUANT, T-EXP, T-MATH, T-LINEAR, T-LORA, the part of T-ISA
on the written file, T-PLACE, T-MACHO, T-MACENV and T-MAKE; twelve of them also through
`q4asm-macemu`. `make check-a64` passes under emulation: T-GGUF 41 of 41 with 107 not run
(they need `fwd`), T-IO 25 of 25, and the checksums of T-EXP, T-MATH, T-LINEAR, T-KFILE
and T-TOKFILE as recorded. By hand: `serve` with a standard output that is full, closed or
a pipe nobody reads, in a build whose `serve` loads no model: it listens and ends on
SIGTERM and SIGINT in seven cases of seven.

**Not verified.** Nothing ran with the model, on the server, on the MacBook or on an ARM
processor. These changes lie on the path of a model run and are verified by the checks
above only: the jump at the head of `model_init`, the reading of the options, every write
to standard output, the tokenizer, and the six bytes in `req_file`, which was run alone and
not in a server. The metadata of the model's two files, copied without their tensors,
passes `hp_check`, and its vocabulary passes the check of the 256 bytes; the files
themselves were not loaded. No speed was measured but the tokenizer's.

**Review.** Each patch was made in a work tree of its own and given to a verifier who had
not written it. The verifier applied it to a clean tree, compared the placement, read the
assembly, ran the checks and took the change out to see the check fail. Two patches were
sent back once: T-ABS passed the mistake for a constant of 4 MiB or more, and T-MAKE
failed under a locale that is not English. All eight were then accepted. What the
verifiers found and was not changed is in the list of [plan.md](plan.md#open), but for
remarks on the wording of messages and comments.

Three readers then reviewed the eight together: the x86 sources, the checks with the
Makefile, and the port. They found no fault on the path of a model run. What they found
that no verifier of a single patch could see, or that the verifiers had passed:

- In the macOS builds two patches together moved the code behind `src/main.s` by 4,093
  bytes and not by a page: one had taken a system call out of `src/main.s`, which is 2
  bytes in the Linux build and 5 there. Corrected, and the size is guarded.
- `serve -k` prints how many conversations it has read before it listens. With a standard
  output that is full or closed it ended there, after the model was loaded; the build of
  `84d3c8f` went on. The exception holds for the whole command now (`out_serves`).
- T-PLACE did not follow the kernels of the `zk_*.s` files, nor data; T-ABS did not run on
  the macOS objects; T-IO was not part of `make check-a64`; `make check` asked for the
  llama.cpp tree only after a check had loaded the model; T-MAKE passed a check whose
  failure is ignored, one that runs nothing and a script that no target runs. All are
  corrected, and each correction was tried with the fault put into a copy.

Left as they are, and in the list of plan.md: the port reads its options as before; T-IO
without `strace` leaves out the interrupted write; and no saved check starts a server
whose output is lost.

**Not done.** The list is [plan.md](plan.md#open), section Open. The run that would close
the gap named above, on the laptop, is under "Needs the model": the logits of 48 tokens
and the state of `gen` against the build of `84d3c8f`, T-ISA with the model, T-CHAT,
T-BATCH, T-TWO, T-SPEC and T-SRV. It takes the machine while it runs and waits for the
owner's word.

<a id="d91"></a>**D91 - The engine of the development server is part of `main` (2026-12-25, on request: work on the open items, every trial on the server).**

**What was found.** The service on the server had run a build since 2026-12-21 whose sources
were in no branch on GitHub: one commit that was never pushed (`5b1bd41`, 2026-12-20) and,
on top of it, changes in nine files that were never committed. D87 and D89 had merged every
branch and could not see them. They are now a commit as they stood, and that commit, built
on the server under `en_US.UTF-8`, gives the installed binary bit for bit (sha256
`5c0134e7...`); under `C` it does not. So the order in which the server's builds were
linked, which D87 left open, is that of `en_US.UTF-8`.

**What it brings.** `-s code` and `-s hermes`, drafting thresholds for greedy code with an
adapter, the second weighed against what drafts and verification cost in the request that
runs; draft rows for Rust, Go and JavaScript when the last message names the language; a
checkpoint at the exact place where conversations part (it was 128 tokens before,
[D50](#d50)); the logits of a prompt's end kept with a parked conversation; a long prompt
that gives way to a short request, up to eight times, where [D35](#d35) had taken that out;
n-gram tokens in the file of kept conversations; no output layer for the parts of a prompt
that are not its last; kernels that take two to eight activations a pass; `reasoning` as
Hermes Agent sends it, and `max` and `ultra` as names for `xhigh`; a shorter path for
adapters of rank 16 and 32. [usage.md](usage.md#options-before-the-command-in-this-order) and
[architecture.md](architecture.md) describe them. No measurement of these changes against
the build before them was written down in this repository; the experiments that came after
them on the server (57 to 67 in its `build/`) were not installed and are not part of this.

**The merge.** Four files had conflicts. In `src/http.s` D90 had marked the rest of the old
ten-second quantum as dead; the server's work uses it again, so its code stands and the
marks are gone. In `src/main.s` the two values of `-s` went into the reader of options that
D90 wrote, and into the usage text.

**Placement.** The layout to keep is now the one of the installed build, since that is the
one that ran. Against it, 234 code symbols lie where they were, 172 behind `src/main.s` a
whole page on, and every constant and every variable of it in the same place of its page;
only 14 symbols inside `gguf.s`, `main.s` and `tok.s` moved otherwise. Two
things had to be done for that. The `.skip` of `src/main.s` have new sizes. And ld begins
the variables at a page only where that takes fewer pages than beginning them where the
constants end; the merged program was on the wrong side of that rule, so that every
variable lay 872 bytes further into its page on the server and 920 on the laptop, whose
tools add a note of 48 bytes. 3,000 unused bytes at the end of the program (`src/zzio.s`)
bring it back on both.

**What a review of the merge found.** Two defects that neither side had alone, both
corrected through a call in the place of an instruction of the same length, so that nothing
measured moved (`src/zzhook.s`):

- `hc_mix` normalizes and quantizes in one pass since the server's work, and then always
  put the activation into the order that the AVX kernel for Q8_0 rows reads. The kernels
  for AVX2 and AVX-VNNI ([D87](#d87)) read it in the order of the file, so on every machine
  but the server each hyper-connection product was wrong: on a written matrix the values
  were off by as much as the largest of them. The server, which has AVX only, was not
  affected. No check without the model ran that code; T-HC, new, does, and fails with the
  code before the correction.
- A long prompt gave way to a short request although the second fiber was free to take it,
  which cost two copies of the conversation's state and left the long prompt on the fiber
  that cannot give way. It gives way now only when both have a request.

Two smaller findings are left open in [plan.md](plan.md#open).

**Checks corrected.** `tools/elf2macho.py` refused a program whose constants and variables
share a page of the ELF file; it writes every segment to pages of its own now, and
T-MACHO compares by address. T-MACHO finds a versioned `llvm-objdump`, as Ubuntu has it.

**Verified on the server**, with the service running and at the lowest priority:
`make check-nomodel` (the first run there of the checks of D90: with the build of `b4b5e11`
all passed but T-MACHO, for the name of the tool), T-TOK with 34 texts of 34 as in llama.cpp,
the two beyond 65,536 bytes among them, and T-CHAT. `make check-nomodel` was run again, with
T-HC, after the two corrections above, and all three once more on 2026-12-26 with the tree
that was merged into `main`, whose binary is the same as after the corrections (sha256
`922e2432...`).

**With the weights** (2026-12-26, on request, the service stopped for 61 minutes). The same
binary passed the checks of `make check` that load the model, against dumps that `make refs`
wrote anew just before: T-FWD* (the four comparisons with llama.cpp), T-BATCH, T-TWO, T-ISA
with the model, T-AGAIN (8 cases), T-SPEC (92) and T-SRV (125), none failed. With the run of
the same day above, every check of `make check` has passed with this build on the server,
in two runs and not in one. The model was the Heretic file with the downloaded draft block.
Other programs were at work on the machine, so the 57 minutes the checks took (31 of them
T-SPEC, 21 T-SRV) are not a measurement.

**Not verified.** The kernels for AVX2 and AVX-VNNI with the model since the merge, which this
processor cannot run. The speed against the installed build was measured with
[D92](#d92): no difference.

<a id="d92"></a>**D92 - Requests that wait: signs of life, no second reading, no lost counts (2026-12-26, on request: look for optimizations and build them in).**

**What was found**, in the log of six days on the development server (2,426 requests; numbers
of tokens and times only). 13.9 million prompt tokens were read; with every token kept that
had been read once it would have been 8.7 million. 1.2 million of the difference went to
requests that began like one which was being read at that moment on the other fiber: only a
finished sequence could be continued. 210 requests ended without an answer, 50 of them after
290 to 310 s of reading, 39 after 890 to 910 and 20 near 610. That these are limits of
clients on the time without a byte is an inference.

**What was built** (`src/zserve.s`; the code before it calls it through instructions of the
same length, and none of it moved, T-PLACE).
- A stream gets its head and a chunk with an empty `delta` after 10 s of reading and about
  every 10 s from then on.
- A request with the same beginning waits for the other's reading when that saves 1,024
  tokens, and goes on from a copy at a checkpoint.
- A request whose client left while it was in the queue is not begun.
- A long prompt that gave way is saved once by `-L`, and its counts and its time are those
  of its first start; open since [D91](#d91).

**Cost.** The copy passes through the spare place of the kept conversations. Without `-k` that
memory was never used before; now a copy takes it, about 22 KB a token, and it stays in use.
Since [D93](#d93) a conversation that comes back while every place is taken takes it too, so
`deploy/install` counts one conversation more than `-c` says, with `-k` or without.

**Verified** with a stub in the place of the model (T-STUB): the answers byte for byte, with
either request cut, with a short request during the wait and with every place taken. An
independent review found no fault in the code, but faults put into it that the check did not
see; it sees them now.

**With the model** (2026-12-26, on request, the service stopped for 72 minutes; the served
model file and its options, each server by itself). Two pairs of prompts with a common
beginning were sent at once at temperature 0, one waiting on the second fiber and one on the
first. All six answers are, character by character, those of the installed build to the same
prompts sent alone.

| Request that waited | Tokens from the copy | First text, from its own sending | The same, alone on the installed build |
|---|---|---|---|
| 10,241 tokens | 9,984 | 114 s | 111 s |
| 3,620 tokens | 3,584 | 34 s | 39 s |

The other request of each pair had its first text after 114 and 47 s (116 and 41 s alone). So
both of the long pair had begun to answer 117 s after the first was sent, where one alone takes
111 to 116 s. The first chunk came after 10.3
to 11.7 s and the next ones about every 11 s, where the installed build is silent until the
end of the reading. The same binary (sha256 `dbb4a034...`) then passed the checks of `make
check` that load the weights: T-FWD* (4), T-BATCH, T-TWO, T-ISA with the model, T-AGAIN (8)
and T-SPEC (92), both with the draft block the service serves, and T-SRV (125), none failed.
With T-TOK, T-CHAT and `make check-nomodel` of the same day that is every check, in several
runs and not in one.

**Speed** against the installed build (`5c0134e7...`), new, old, old, new, a fresh server
each, tokens per second by the server's timers:

| | installed | this build |
|---|---|---|
| Prompt of 9,301 tokens | 88.1, 92.2 | 91.6, 89.7 |
| Two prompts of 2,271 and 2,340 tokens | 90.3 and 90.5, 94.5 and 94.7 | 93.8 and 94.4, 92.5 and 91.5 |
| Generation after 9,301 tokens | 32.1, 32.5 | 32.4, 32.4 |
| Generation, four short prompts, mean | 46.7, 46.6 | 47.0, 47.0 |

No difference beyond what two runs of one build differ by; the answers and the accepted
drafts are the same in all four. Other programs were at work on the machine.

**Not verified:** what the chunks do to the clients' limits; that the conversation a copy
puts aside comes back from the real caches. In the run a conversation of 278 tokens did not:
its next turn read all 306 tokens again, 3.3 s, where the installed build found 278. The rule
of [D93](#d93), by which short ones give way first, would do that; the log does not name the
one that went. T-STUB has the case with a stand-in for the model.

**Installed** on the service on 2026-12-26, after this run
([the machine's record](machines/dl360p.md#the-served-model-from-2026-12-25-to-2026-12-29)); "the installed
build" above is the one before it.

<a id="d93"></a>**D93 - Short conversations give way first, and `-c` says how many are kept (2026-12-26, with [D92](#d92)).**

**What was found.** Of the 5.2 million tokens that were read twice in those six days, 3.2
belonged to conversations that had been pushed out of the four places or had no checkpoint
left. Requests of a few hundred tokens that come once (a title, a summary) take a place like
any other: the oldest gave way whatever its length. And when a kept conversation came back while all
places were taken, the oldest of the others was dropped for the current one, though the one
that came back left a place.

**What was built** (`src/zpark.s`).
- The oldest conversation below 4,096 tokens gives way, and the oldest of all only when there
  is none. One that comes back changes places with the current one.
- `-c <n>` keeps 1 to 16 conversations, 4 without it.
- At the end the server does not write the file of `-k` when no chat request ran since it was
  read or written.
- `-q` enters the identity of that file: states computed with coarser weights are not those
  of the model.
- The large part of a checkpoint is copied on all threads.

**What it gives**, by `tools/keep_sim.py` on 2,247 saved prompts of 121.7 million tokens.
Tokens read, in millions:

| Rule | 4 places | 5 | 6 | 8 |
|---|---|---|---|---|
| before | 12.15 | 10.80 | 10.28 | 9.55 |
| oldest gives way, places change | 11.21 | 10.46 | 9.90 | 9.53 |
| short ones first (the engine) | 10.32 | 9.94 | 9.70 | 9.32 |
| a short current one is not kept either | 10.32 | 9.94 | 9.61 | 9.24 |

15% less with four places, by a model that leaves out the answers, restarts and requests at
the same time; it compares rules and does not foretell a server. The last row is not built:
it gains nothing with four places. With the rule in place, eight places instead of four gain
less than the rule itself did, and the development server has no memory for them beside its
model.

**Cost.** A long prompt that gives way to a short request ([D91](#d91)) after its first 10 s
has read less than 4,096 tokens, so it is the first to go when another conversation is kept
before its next turn; it is then read from the start again. The answers stay right, and what
is lost is below 4,096 tokens a time.

**Verified** without the model (T-KEEP; a file written by the build before is read) and with
it by the run of [D92](#d92). **Not verified:** the gain on a server; the time of the
parallel copy of a checkpoint.

**Found when D92 and D93 were merged.** D92 kept the current conversation with `park_save`,
which looks through all 16 places, and those beyond `-c` have no memory any more. The two
branches merged without a conflict there, and each passed its checks alone. Together the
server ended with a segmentation fault as soon as a fifth conversation was to be kept for a
copy. D92 calls `park_keep` now, and T-STUB, which links both, fails with the old call.

<a id="d94"></a>**D94 - An installer that fits the service to the machine (2026-12-26, on request).**
`deploy/install` asks the engine (`env`, `list`, `render`) instead of repeating its rules
where it can, prints every choice with its number, and changes nothing unless told. The
memory decides whether the lookup tables are copied and how many conversations are kept; the
size of the file of `-k` decides how long systemd waits at a stop.

A running service is stopped only with `--restart`. A server that ends is taken back; one
that is slow is not, since a model may take minutes to load. Every unit that is replaced is
kept under a name of its own, since `rollback` knows one unit only and one written by hand is
nowhere else. It refuses while a drop-in file replaces the command line, because a new unit
would then change nothing.

Left out: uninstalling, and removing old files. `TimeoutStopSec` of the two units in the
repository went from 120 to 300 s: five conversations of 111,000 tokens are 19 GB, for which
120 s were computed to be just enough, and five at the limit of 131,072 are 21 GB.

**Verified** with stand-ins for systemd (T-INSTALL), and `plan` on the development server with
its real model and service. **Not verified:** `apply` and `rollback` against a real systemd.

<a id="d95"></a>**D95 - The conversion of BF16 matrices is an explicit file (2026-12-26).** The
matrices of the served model were converted by a script outside the repository
([machines/dl360p.md](machines/dl360p.md#the-served-model-from-2026-12-25-to-2026-12-29)); prompts are read
18 to 20% faster since. `tools/q8_convert.py` does it for any model file. By default it writes
an overlay, a small file with the converted matrices alone that is given before the model.

Chosen over a conversion inside the engine at load: the precision that is lost is then in a
file someone named, and the engine did not have to change. Chosen over a whole file as the
default: no second copy of 51 GB, and the model file stays as published. Costs: the order of
the arguments matters and a wrong order is silent; the originals are copied into memory too
and count in the engine's memory decision. A whole file (`--whole`) has neither.

Not converted: the indexer and the router, because their results choose cells and experts; the
output layer, because the draft head copies its rows.

**Verified.** T-Q8CONVERT, and a run on the published model file: the 198 matrices of the
record, byte for byte those of the file that is served. The first run on that file converted
nothing: it gives every tensor four dimensions, the test's files had two. The tool takes
trailing dimensions of 1 now and the test writes them. **Not verified:** the model with an
overlay in place of the whole file.

<a id="d96"></a>**D96 - What a request loses is told, and each has its own chance (2026-12-26).** Seven
silent losses on the way of a request, found by reading and shown with the stub model:

- A tool whose name has 256 to 509 bytes could be given, but the grammar's reader copied a
  name into 255 bytes, so its calls came out as text or as another call. The reader keeps
  the address of the name in the table now.
- A tool list beyond the grammar's table switched the grammar off without a word. The limits
  stay; a line on stderr says so, and [usage.md](usage.md#limits) lists them.
- In a tool call beyond 1 MiB, tokens were left out and later ones added behind the hole, and
  the answer said `tool_calls`. It ends at the first token that does not fit, with
  `finish_reason` `length`.
- `-L` cut long directory names, wrote over a file of the same millisecond and said nothing
  when a write failed. Now: `O_EXCL` and the next free number, both files or neither, and a
  line with the system's error.
- Without `seed`, a server drew the same numbers after every start. Each request has a state
  of its own, from `/dev/urandom`, the clocks and the process id. With `seed` the draws are
  those of the builds before.
- Every answer had the id `chatcmpl-q4asm`. It has 16 digits of its own, the same in all
  chunks of a stream, also when the request gives way and starts again.

Settings out of their range are not refused: none did harm, a refusal would end requests that
are answered today, and what each value means is a table in usage.md.

**Cost.** Answers without `seed` no longer repeat after a restart. A full disk gives a line a
request. **Verified** without the model (T-STUB: `long_names`, `too_many`, `long_call`,
`saving`, `chance`; 26 single faults, each found) and with it: different answers without
`seed`, the same with it, a call of a tool whose name has 300 bytes, ids of their own, saved
requests (the run recorded under [D99](#d99)). **Not verified:** a disk
that is really full (a limit on the file's size stood for it); a real macOS.

<a id="d97"></a>**D97 - A stream hears of its request while it waits in the queue (2026-12-26).** Since
[D92](#d92) a stream gets an empty chunk about every 10 s while its prompt is read. One that
waited for both places got nothing, and a client with a time limit left before its turn. The
request that runs looks at the queue anyway, so it sends those chunks too (`sv_door` in
[`src/zserve.s`](../src/zserve.s)).

With the first chunk the status 200 is spent, so none may go to a request that will be
refused. JSON and `messages` can be looked at in the queue. Whether the prompt fits is known
only by rendering it, in buffers the running request uses; instead its tokens are bounded
from above by a count over the document (`sv_fits`). About 100 KB of prose or 60 to 80 KB of
program text pass; a larger one waits in silence as before. A promise that fails all the same
ends as an event of the stream, not as a second head.

With it: a header without an end is answered with 431, not left to the end of the buffer; an
`accept` that keeps failing waits 100 ms and says so once, where it took a processor for
itself; and the checks reach the full queue, five stop strings, the routes without `/v1`,
SIGINT and a closed or full standard output. **Verified** without the model (T-STUB, twelve
groups; the faults put into copies were found) and with it: a stream in the queue was told
after 10.1, 20.1, 30.1 and 40.2 s, and the answers are those the requests get alone
(the run recorded under [D99](#d99)). **Not verified:** whether the
clients of the service leave less often.

<a id="d98"></a>**D98 - A program says which build it is, and takes no number it cannot read
(2026-12-26).** `q4asm version`, `env`, the server's second line and the bytes of the file
name the build: the beginning of a SHA-256 over the sources in the order of the link and the
link's options. Not the commit: a tree copied to the server has no git, and a changed tree
has the commit of the unchanged one. Not the checksum of the program: it cannot stand in it.
`make build-id` gives the same for a checkout, so a service can be traced to its sources. The
versions of `as` and `ld` are not in it, and the order of the link follows the locale.

Every object depends on the identity. When only `src/zver.s` did, a source replaced by an
older copy left its old code in a program that named the new sources, since make goes by
times. The cost is that a change of any source assembles all of them, half a second on the development server.

The commands that take numbers read up to the first strange character and let large ones
wrap; `bench-mv <tensor> 0` counted down from 0. Whole numbers only now, by the rule of the
options ([D90](#d90)). The metadata is compared by whole names, where a hash of 32 bits
refused a foreign key that shared it, and `tokenizer.ggml.model` and `.pre` must be `gpt2`
and `qwen4` where a file has them.

**Cost.** A file of this model whose converter wrote another `tokenizer.ggml.pre` is refused.
**Verified** without the model (T-VERSION, T-HPARAM, T-ARGS, T-GGUF, T-INSTALL) and against
the metadata of the two files that were served, and with the model (the run recorded under [D99](#d99)).
**Not verified:** the
AArch64 port has none of this.

<a id="d99"></a>**D99 - A kept conversation is looked at before it is used (2026-12-26).** Of the file
of `-k` the header, the lengths and the n-gram tokens were checked; the ids and the
checkpoints were taken as read, and positions index the restore of a state. `park_seq`
([`src/zpark.s`](../src/zpark.s)) asks of each conversation what the engine itself keeps to:
ids of the vocabulary, positions inside the conversation, and ages in the order of the
positions. One that fails is left out with a line on stderr, the others stay. The form of the
file is the same, and the builds before and after read each other's.

States and caches are not checked: they are gigabytes, and a checksum would change the form.

Not built: a mark for what a new long prompt had read when it gave way ([D93](#d93)). It is
below 4,096 tokens, and the mark would push out a conversation of more than that.

**Verified** without the model (T-KEEP, T-STUB; 21 broken variants, each found; 105 sequences
of 21 servers in a row, none left out), and with a file of the service: four conversations and
171,659 n-gram tokens read, the file left as it was.

**D96 to D99 with the model (2026-12-26).** On the development server, the service stopped and
other work on the machine (load 16 to 27). Every check of `make check` that loads the model
passes with the model of `local.mk`, T-SPEC and T-AGAIN also with the draft block the service
serves. Against the build the service runs, with its model and options, in the order old, new,
new, old: the texts and the drafts accepted are the same in all four runs; a prompt of 9,301
tokens 91.9 and 88.7 tokens/s against 92.7 and 91.7, two of about 2,000 tokens 92.6 to 95.1
against 94.2 to 95.5, generation behind the long prompt 32.3 and 31.7 against 32.2 and 32.2.
The two runs of the new build differ by more than the two builds do; a loss of up to 2% in
reading is not excluded. The service was started again with the build it had.

**Found when D96 to D99 were merged.** The number of a request's id and the document of a
queued request had been given the same place in the table of requests, and three of its flag
bits two meanings each. A chunk to a stream in the queue would have carried the id of the
request that ran. Git showed neither, and each branch passed its checks alone. The table
stands in one file now ([`src/defs.inc`](../src/defs.inc)), and T-STUB fails when the queue's
chunks name another request.

A review of the merged tree found nothing more in the server. It found that a source which
changes while `make` runs left a program with the identity of the one before: the sources
are compared again before every link now. And by reading, that the macOS layer closed every
socket it could not shut down, where only the listening one is meant; a connection would
have been closed a second time, by then perhaps another client's.

<a id="d100"></a>**D100 - The context holds 262,144 tokens, and the kept conversations have a bound
(2026-12-26).** A window of 250,000 tokens was asked for, as a first stage. The model's
files declare 1,048,576 tokens without a scaling of the rotation, so 131,072 was only the
engine's own limit ([D82](#d82)). `MAX_CTX` is 262,144; no function moves and `.bss` grows by
512 KB. Clients are told 250,000, which leaves room for an answer.

The forward pass was read again for the new positions. They need 18 bits, not the 17 of D82,
and all counters are wider; the scores of the pools take 67.4 MB instead of 33.5. T-QSA is
new: it runs the engine's own pooling, scores and choice of cells at positions up to 262,143
against NumPy, without the model, where nothing had compared them beyond 650 pools. The
rotation multiplies its angle in 32-bit floats as llama.cpp does, so its rounding error grows
with the position, to 0.01 rad at the most.

**Memory was the obstacle.** A token takes 23.9 KB of caches, a full conversation 6.3 GB. The
place of a kept conversation never gave memory back, and a conversation that comes back
changes places, so one long conversation filled one place after another: with `-c 4`, 37 GB
for five places at the new limit. All places together now use the memory of `(c + 1) *
131,072` tokens at the most, what they could use before (`park_room` in
[`src/zpark.s`](../src/zpark.s)). First goes what longer conversations left behind, then the
oldest kept conversation of 4,096 tokens or more, then short ones. Conversations up to
131,072 tokens are kept as before. The caches of the second request give back what lies
behind 131,072 tokens when it ends. With `-c 1` or `-c 2` two very long conversations cannot
change places; the one that leaves is then not kept, and a line on stderr says so.

**What it does not solve.** Two requests that both run near the limit hold 12.5 GB beside the
kept ones, and by the sum `deploy/install` makes (with its reserve of 4 GiB) that is more than
the development server has. One does fit. Reading 250,000 tokens
takes most of an hour the first time (49 minutes, below). A long prompt gives way to short ones for about 220 s in all ([D92](#d92)), then they
wait.

**Going back.** The form of the file of `-k` is unchanged. A build from before refuses the
whole file when one conversation in it is longer than 131,072 tokens (not only that one, as
D82 says), and writes a new one after the next request. Copy the file first; `deploy/install`
says so when it is given such a build or goes back to one.

The units allow 600 s to stop. The file has 21.3 GB at the most, and the development server
wrote 4.1 GB in 65 s on 2026-12-26, 63 MB/s. At a shutdown of the machine systemd gives all
services of a user together 120 s, whatever the unit says.

**Verified** without the model: T-QSA (20 faults put into the engine, each found), T-KEEP with
random orders against a model of the bound and the memory in use (14 broken variants, each
found; the first form of the test passed three of them, because it counted the memory of the
Python that started it), T-STUB, T-INSTALL, T-MATH at the new angles.

**With the model** (2026-12-27, the development server with other work on it, load about 20; the
served model, draft block and list, `-s hermes -P`): T-CTX passes with a prompt of 252,147
tokens. It was read in 2,934 s, 85.9 tokens/s, and the answer names all four code words, in
the first lines and at about the positions 113,000, 156,000 and 245,800, at 39.5 tokens/s with
drafts. After a restart 251,904 tokens came from the file (7.2 GB), the answer began 4 s after
the request, and without drafts it was the same, at 18.6 tokens/s; it was the same again when the conversation came back after another one. The process
had 83.5 GiB in use at the most, lookup tables included, and at least 23 GiB of the machine
were available. Every check of `make check` that loads the model passes with this build.
**Not verified:** two requests near the limit at once; how well the model answers questions
that need more than finding a word in so long a text.

<a id="d101"></a>**D101 - Kernels for AVX-512 with VNNI (2026-12-26, on request: optimize for the server's processor, a Ryzen 9 7950X).** Zen 4 has `vpdpbusd` in the EVEX form only.
The program looked for AVX-VNNI and gave this processor the AVX2 kernels. `src/zenv.s`
now knows a fourth level, `avx512` (F, DQ, BW, VL, VNNI and a system that keeps the zmm
registers), and `src/zk_zen4.s` holds its kernels:

- K blocks: a block of 256 is unpacked once into four zmm registers and its scales into
  four more; every activation of the segment is multiplied from there. The kernel of one
  activation is the kernel of several with a segment of one.
- Q8_0 rows: the values of eight blocks are stored in turn, four of each, in the private
  copy and in the activation (`zk_tr8`), as `kern_q8r` does with four blocks. A block adds
  up in one dword, so no sum is moved across a register. Lossless.

The integer sums, the float operations and their order are those of the other levels, so
the results are the same bit for bit (T-KFILE, T-ISA, also with the model). A prompt is
processed 1.51 times as fast with 8 threads and 1.43 times with 16; generation without
drafts is not faster, the memory is the limit there
([machines/ryzen7950x.md](machines/ryzen7950x.md)).

`Q4ASM_ISA=vnni` is refused on a processor with AVX-512 but without AVX-VNNI. The code of
the `zk_*.s` files behind `src/zenv.s` moved by one page, filled on purpose; `tests/place.txt`
was renewed for that and nothing else. **Not done:** the float kernel, the vector functions
and the quantization of the activations stay with AVX.

<a id="d102"></a>**D102 - Threads on both chiplets, and drafts by the costs of this machine (2026-12-26, on request, the second part of [D101](#d101)).** D101 left generation as it was, because the memory is its
limit. Two things were in the way of the memory's speed on the Ryzen 9 7950X.

*The threads.* The processor is two chiplets, each with its own third-level cache and its own
way to the memory. Eight threads took the first eight cores, all on one chiplet. Now
`env_topo` asks for the cache of every cpu (leaf 0x8000001D), and on one memory node with
exactly two such caches of as many cpus and cores each it gives half the threads to each, as it does
with two nodes. Weights and `nodes` stay as they were. Any other shape (one cache, more
than two, an uneven set of allowed cpus, an Intel processor) keeps its order.

*The drafts.* `gn_tau` and `gn_sig` hold what a draft costs beside what it saves, as measured
on the first server: 124 million cycles for a pass, 26 for a further position. Here it is 212
and 21 to 30, so the rule drafted too little. With AVX-512 and one memory node it reads
`env_tau` and `env_sig`, the costs of this machine at 105 million cycles a token. Values of
60, 80, 100, 115, 130 and 170 gave 37.5, 39.2, 39.7, 39.7, 38.5 and 38.1 tokens a second
(the last two in another round, where 100 gave 39.1). The code of `gen.s` has its length:
two `lea` became loads of a pointer.

Together, `-t 8 -s gain`, nine requests of at most 140 tokens: 32.7 to 33.1 tokens a second before,
37.6 with the threads alone, 39.7 with both (measured with 100, the table holds 105). Nine other requests, which chose nothing: 35.0
before, 41.5 after (+19%). The answers are the same in every run. `tests/place.txt`
needed no renewal. More threads than eight do not make generation faster; a prompt gains up to 16.

Tried and not taken: the draft block of Unsloth's separate file (`-M`), within 2% of the
block in the model; 2 MB pages, which leave the bandwidth where it is (69 to 71 GB/s).
**Not done:** the condition is not measured on another processor with AVX-512, and one with
more memory channels may want the first table.

*Reviewed the same day* by agents that had not written it, each finding tried again by
another. The kernels: 280,000 random cases against the AVX, AVX2 and VNNI kernels, rows
beside unmapped pages, no difference (but for the exception [usage.md](usage.md#the-machine)
names). Corrected: two caches with as many cpus but unlike numbers of cores put two threads
on one core; two caches whose numbers do not follow each other were not split; where the
system does not tell the cpus, the thresholds are the first ones again, as the nodes are
not known there. T-ARGS asks the system and not the program for the shape of the machine,
T-ISA asks that a level the processor lacks is refused, and T-PLACE follows `zk_zen4.s`
(its lines are new in `tests/place.txt`; no other place changed).

<a id="d103"></a>**D103 - The AVX-512 kernels beside the engine of the development server (2026-12-26, on request).**
The branch of [D101](#d101) and [D102](#d102) began before [D91](#d91) was in `main`; `main` is merged
into it.

One defect that neither side had alone: `hc_mix` quantizes its activation itself since D91 and
`hc_order` (`src/zzhook.s`) knew two orders, that of the AVX kernels and that of the file. The
kernels of `src/zk_zen4.s` read a third, eight blocks in turn, so with AVX-512 every
hyper-connection product was wrong, by up to 0.96 of the largest value. `hc_order` calls
`zk_tr8` at that level now, and T-HC, which came with D91, fails without it.

`gn_hook` has the thresholds of `-s code` and `-s hermes` on top of the table of the machine
(`gn_taup`, `gn_sigp`). Their factors, 1.15 and 0.78, now multiply the thresholds of the machine, and
the costs `-s hermes` begins with (`ct_prior`; `-s code` does not use them) stay those of the server;
neither has been measured with AVX-512.

The kernels for AVX2, AVX and AVX-VNNI lie one page further on than in `main`, as D101 has it, and
`zk_zen4.s` is new in `tests/place.txt`; nothing else lies elsewhere than in `main`.

On the Ryzen 9 7950X, `-t 8 -s gain`, the two sets of nine requests of D102: 38.6 tokens a second
with the build of D102 and 40.1 with this one, 42.1 and 42.7; the answers are those of D102, byte
for byte. With 80 and 130 million cycles a token in place of 105, the first set gives 39.0 and
38.7, so the thresholds stay.

Reviewed before the commit by agents that had not made the merge: every way of an activation to a
kernel, and both parents against the result. They found nothing in the code.

**Merged a second time on 2026-12-27,** when `main` had gone on to [D100](#d100). This is the state that
went into `main`; D101 to D103 had been D92 to D94 on the branch. Git found conflicts in documents
only, but two checks needed the other side: T-STUB did not link, because its stand-in for the
model lacked `env_isa` and `zk_tr8`, which `hc_order` asks for; T-ARGS read the new line `build` as
cpus, and looked for "not pinned" in the output of `version`, which had come between. No source
of the engine was changed for the merge, and `tests/place.txt` is that of the first one. What ran is
in [machines/ryzen7950x.md](machines/ryzen7950x.md#checks). **Not verified:** the merged build on the
development server, which takes the AVX kernels.

<a id="d104"></a>**D104 - What a context of 262,144 tokens asks of the server (2026-12-27, on request: work on the open items).**
Four items that [D100](#d100) left open, and that count since the framework is told 250,000 tokens.

**The memory of two long requests.** The bound of D100 is on the kept conversations alone. Two
requests near the limit hold 12.5 GB beside them, twice what two could hold before. On the
development server the service had 72 GiB in use on 2026-12-27, 16 GiB of the machine were available
and nearly all swap was taken, and the service is the process the system would end first. Now what the two
requests hold beyond 2 * 131,072 tokens is taken from the kept conversations, before the
caches are filled (`park_begin`, `park_need`, `park_limit` in
[`src/zpark.s`](../src/zpark.s)). With `-c` 3 or more the caches of all conversations together are never more than
those of `(c + 3) * 131,072` tokens, the most there could be before D100. The bound on the kept
ones does not go below 262,144 tokens: a conversation that gives way and is not kept would be
read again from its start. So with `-c 1` and `-c 2` the most is that of `-c 3`. One long request costs the
kept ones nothing while the other is short: what the second fiber's caches still hold after its last
request goes back first.

A request counts with its prompt and up to 32,768 tokens of its answer, also when it goes on from a
copy of what another one had read (`park_ahead`). A longer answer takes memory without asking; what it
took counts from the moment its sequence is kept (`run_seen`).

**Short requests beside a long prompt.** A prompt gave way eight times, about 220 s in all. One of
250,000 tokens is read for 49 minutes, so a short request could then wait for most of an hour. Now it goes on
giving way, every 60 s, as long as each slice brings it 256 tokens beyond all slices before
(`y_left` in [`src/zserve.s`](../src/zserve.s)). The condition is there for the case that the prompt is
not kept when it gives way: it begins again then, and without an end to that it would never be read.
To give way while it waits for the reading of another request with the same beginning (D92) costs it nothing and is not
counted.
The price is on the other side: every short request that passes makes the long one wait for its
answer.

**Large streams in the queue.** A stream that waits gets a sign of life every 10 s, but only when
its prompt surely fits the context, because the first of them promises status 200. A body of more
than some 200 KB was never sure, so every long conversation waited in silence. It does so for
240 s now and then gets its chunks. The log of [D92](#d92) has clients that left after 290 to
310 s, and to one that has left a status is of no use. A prompt that is too long after all is refused with an
event of the stream. The count that says "surely" is closer too: `\n` and `\t`, the escapes that program
text is full of, weigh no more than their two bytes; a quote and `\u` do.

**Copy drafts.** The table of places where four tokens occurred before had 2^17 entries. By the
arithmetic of a table filled at random, 45% of the places of a text of 250,000 tokens are still in it at its end,
and 79% with 2^19 entries, which is what it has now. The table was one of the statics that
`fb_swap` exchanges byte for byte whenever the two requests take turns; left there it would have made
each exchange twice as large. It has memory of its own now (`gen_own` in
[`src/zzhook.s`](../src/zzhook.s)), and an exchange moves 1.06 MB in the place of 1.56. What either gives
in tokens per second is not measured.

**Placement.** No code that is measured moves (T-PLACE). `fbss` is shorter by whole pages.

**Verified** without the model, on the development server: every check of `make check-nomodel`. T-KEEP has the new
bound against a second writing of the rules in Python, T-STUB the prompt that gives way more than eight times,
the one that is never kept, and the large streams. Of 19 faults put into the engine the two found
18; without the 256 tokens a prompt that does not get on still ends, only later.

*Reviewed the same day* by agents that had not written it, the findings on the memory tried again by
another. Corrected: what the second fiber's caches still held after its last request was counted against the kept
conversations, which lost up to two of 100,000 tokens for nothing; after an answer of more than
32,768 tokens up to 3.1 GB stayed in use uncounted; a prompt that waited for another with the same
beginning used up its turns there and then let nobody pass until its end; two forms of a
tool call whose arguments come as a string could be longer than the count said. T-KEEP did not look at the running
sequence's caches when a request begins, and T-STUB had no two long prompts with one beginning; both do now.

*A second review*, of the corrected version, found three more faults in how the memory is counted, and reading
the code for them a fourth. All are corrected. At the end of a request on the second fiber, and before a copy of
the other request's sequence, a sequence whose answer had been longer than 32,768 tokens was kept by a
bound that did not know its length yet. The idle fiber's caches went back only after the current
sequence was kept, so a kept one could give way for memory that was about to be free. And a request that
goes on from a copy made room for the copied tokens alone, not for the rest of its prompt and its
answer. The review also named four faults that the checks let pass. T-KEEP has cases worked out by hand for
all four, and for the conversation that comes back while there is too much; T-STUB has four
long prompts one after the other, and a prompt that waits longer than its slice, for which its stand-in
gives all parts of the server the same faster clock.

*A third review*, of these corrections, found the first fault in one more place: the file of `-k` was
written after a long answer with a copy whose bound did not know that answer, 2.7 GB too much in the case that was tried. T-KEEP
ran the first fiber only, so a table row taken from the wrong fiber passed; it plays the cases for either
fiber now. And with `-c 3` and `-c 4` a conversation can be lost that only `-c 1` and `-c 2` lose by D100: beside
two requests near the limit the places have too little for a long one that comes back and a long one that
leaves. From `-c 5` on there is always enough. Thirteen faults put into the engine, one after the other,
are each found: one or more for every correction and every gap, and the 60 s slice.

**With the model** (2026-12-27, on the development server with the service stopped for 54 minutes, the build
of [D106](#d106)): every check of `make check` that loads the model passes. T-CTX was run with
the served model on a text of 30,000 characters only, 12,613 tokens, and passes. **Not verified:** a text
near the limit, and two of them at once, since these changes; the last full run is that of [D100](#d100).

<a id="d105"></a>**D105 - An installer for the MacBook, with a second engine (2026-12-27, on request).**
Asked for: q4asm, fit for that machine, and an uncensored model of general knowledge with at least 16 tokens a
second, behind a chat page, by one script. The two do not go together. q4asm runs one model,
of 36.2 GB, and [the record of the machine](machines/mbp2019.md) puts it at 3.5 to 6.2 tokens a
second at the most. So [`deploy/mbp2019/`](../deploy/mbp2019/README.md) installs q4asm, and serves the
page from llama.cpp's `llama-server` with a small model, until `q4mac use q4asm` is typed.

- **The speed is measured on the machine, not promised.** By published numbers for the same
  memory speed the best of the small models, Gemma 4 E2B in 4 bits, comes out at 15 to 17. The
  script takes the first of four models that reaches 16 there. The order is that of the answers
  to five questions in Turkish; the faster ones get most facts wrong.
- **Open WebUI** is the page. OpenChat-UI, whose name is nearest to what was asked for, is no
  longer maintained and has open advisories. 0.14.3 without document search needs no package that
  macOS 10.14 lacks, but for `google-re2`, for which one file stands in.
- **Everything is built or pinned here:** `llama-server` is cross-built, as the releases have
  no program for Intel Macs, and each download has its SHA-256.
- The engine's own model is not converted to a smaller one, and q4asm learns no second
  architecture: either is a project of its own.

Reviewed the same day by three agents that had not written it, their findings tried by three
others: 12 different faults, all real, all corrected. The worst: an interrupted `pip` left packages that
no later run repaired; a model a little too slow with little disk ended the installation;
`use` kept an engine that did not start; a web page could have read the chats by DNS
rebinding. A second reader of the corrected script found five more, small ones, among them that
`use` of the engine in use left it stopped after an interruption; corrected too. **Not verified:** anything on the Mac itself.

<a id="d106"></a>**D106 - A second forward pass, for other open models, in both builds (2026-12-27, on request).**
Asked for: q4asm arranged so that it works with other open models, and progress of the ARM port. Both
are one step. The port had no forward pass because the one there is asks for 36 GB of model and
for the private forms of its weights; a pass for simpler models needs neither, and its models fit
the memory of an ARM machine.

- **A pass of its own beside `model.s`, not a general `model.s`.** The sizes of Qwen4-35B-A3B are constants of
  that file and part of its speed ([D7](#d7)), and its code must not move. What both share is below: reader,
  dequantizers, kernels, thread pool, norms.
- **`llama`, `qwen2` and `qwen3` first.** They are one computation with three switches, and many
  small open models have one of these names in their files. Models with experts come later.
- **A table says what a model is** ([`src/dense.inc`](../src/dense.inc)), one for both builds. A key or tensor
  that the table does not know stops the program ([Other models](architecture.md#other-models)).
- **Only `fwd` for now.** Text needs the tokenizers and chat templates of these models; the steps are in
  [plan.md](plan.md#other-models).
- **Placement.** The code lies behind `.text`, so nothing that is measured moves (T-PLACE).

**Verified** without a real model of these architectures. T-DENSE compares eleven small models with the definition in
NumPy: vectors and logits within 1e-5, relative. Both builds, the kernels of the levels AVX, AVX2 and AVX-VNNI, every batch size and
thread count tried give the same bits. Every check of `make check-nomodel` and of `make
check-a64` passes on the development server. So do the checks that load the engine's own model, which this
pass does not compute: its results are what they were.

Once, by hand, llama.cpp computed the first eight models too. With float weights its logits differ by
5e-4 to 3.5e-3, relative, and the most likely token is the same everywhere. With quantized weights they differ by 2 to 5%. That is
the quantizing of the activations: against a calculation that does not quantize them, q4asm's
rule is off by 1.8 to 3.3% on average and llama.cpp by 1.7 to 3.3%.

*Reviewed the same day* by four agents that had not written it, their findings tried by four others: 24
findings, all confirmed, some of them made by two. What could give a wrong result without a message:

- Files whose weights ask for a transform before each product (`prism.hadamard.*`) say so in keys
  without the name of the architecture, and those were passed over. Such keys now have to begin in a way the table knows.
- `rope_freqs.weight` was divided by unread: a 0 or a NaN in it gave finite, wrong logits.
- A key with the value 0 counted as absent, and of a key that was there twice the last one won.
- The port took a token id of 2^64 + 1 for 1.

The others: `-l` had no effect; half of the threads had no rows of small matrices; a routine of the first pass had moved; two old
checks used `llama` as the name of an unknown architecture. T-DENSE let 25 of 41 faults pass, since its
models were too alike. It has three more models, 26 more cases to refuse and different constants now,
and where an activation lies at a half it allows for either rounding. Of 26 faults put into the two builds after that, most of
them of the kinds that had got through, it finds 25; the one it does not, a shorter series for the logarithm, changes no bit.

*A second review*, of the corrected version and of the documents, found one more fault that gave a wrong
result without a message: of a model in two files, the first alone was computed when the other held
only tensors that a model may lack, such as the output matrix. The number of tensors that a split file
states is compared now. A second, different `general.architecture` was passed over as well. Six faults put into
these two corrections are all found. The other findings were statements of the documents, corrected.

**Not verified:** a real model file, against llama.cpp; the port on an ARM processor; the
kernels for AVX-512 in this pass; the speed, which was not measured. Files with Q5_0 or Q5_1 matrices are refused, and so are most `Q4_K_M` files of
models whose width is no multiple of 256.


<a id="d107"></a>**D107 - The program is inferasm (2026-12-28, on request).**
Asked for: the engine is no longer for one model alone. Beside language models it is to take decisions
(a text and a few options in, their probabilities out) and embeddings, under a name that says so. This
decision is the name and nothing else: no result and no measured instruction changes with it. Before
D107 the program, its builds and the repository were named q4asm, and every record written before this
day keeps that name.

- **What has the new name.** The program and its builds (`inferasm`, `inferasm-macos`, `inferasm-macemu`,
  `inferasm-a64`), the targets of the Makefile, every message (`inferasm: `), the usage text, the line of
  `version` (`inferasm build <digits>`), the variables of the environment (`INFERASM_ISA`, `INFERASM_MEM`,
  `INFERASM_TEST`), the keys the tools write into GGUF files (`inferasm.q8.*`, `inferasm.gain.cal`), the
  unit and the directories of the installer (`inferasm.service`, `~/.local/lib/inferasm`,
  `~/.local/state/inferasm`), the program of the MacBook's kit, and the repository. `/v1/models` answers
  `"owned_by":"inferasm"`; the id of the model is what it was. There is no target of the old name in the
  Makefile: `make q4asm` finds no rule.
- **What is still taken under the old name**, so that nothing installed or written before breaks:
  the three variables as `Q4ASM_...` (where both names of one are set, the name of now counts, wherever
  the two stand in the environment); the key `q4asm.gain.cal` of a draft block's file; an overlay with
  the keys `q4asm.q8.*`, which `tools/q8_convert.py verify` takes as it is; a program that says `q4asm
  build` (the installer reads the build of either); the directory of saved requests of an installation
  of before (`tools/replay.py`); the word `q4asm` in the MacBook's kit; and an installed service, below.
  A message about a variable names it as it is called now, also when it was set under the old name.
- **What keeps its name on purpose.** `q4kept01` and `q4ng0001`, the first bytes of a file of kept
  conversations and of its n-gram part: they name a format, and another value would have every server
  drop the conversations it kept. `q4g`, the program for the GPU, and `q4mac`, `~/q4asm-mac` and the two
  launch agents of the MacBook's kit: a Mac that has the kit keeps its folder, its models and its
  agents, and moving them could not be tried without the MacBook. The records: the decisions up to D106,
  `docs/reviews/`, the measurements on the pages of the machines and in the dated parts of
  [plan.md](plan.md). And the service of the development server, which was not touched: it still runs
  as the unit `q4asm` from a build of before D107 ([machines/dl360p.md](machines/dl360p.md)).
- **No code moved** ([Code placement](agent-engineering.md#environment)). The new name is three bytes
  longer, and the texts with the name lay among the constants and, in some files, among the code. A
  text that names the program now lies in a section of its own, `zmsg`, behind the constants of all
  files, and its old place keeps the bytes it had (`MSG_IN`, `MSG_OUT`, `NAMED` in
  [`src/defs.inc`](../src/defs.inc)). What had to be new code is in [`src/zzname.s`](../src/zzname.s),
  linked last, in the section `zcode`: `env_var`, `nm_gainkey`, `nm_hphead`, each reached through an
  instruction that takes the place of instructions of the same length. `nm` of the builds before and
  after: no symbol of code has another address; the constants lie where they lay; the variables of the
  Linux build and of `inferasm-macos` lie one page further on (those of `inferasm-macemu`, which never
  began on a page, 0x1900 and 0x1920 bytes). The list of T-PLACE was written anew for one reason: eight
  labels of messages that lay among code (`e_reqsave`, `e_trunc`, `e_align`, `e_ttype`, `e_data`,
  `e_dim`, `e_dims`, `e_toklim`) are in `zmsg` now and no longer symbols of `.text`; no address, size or
  place within a page of the list changed.
- **An installed service moves.** [`deploy/install`](../deploy/install) installs the unit `inferasm.service`
  under `~/.local/lib/inferasm` and `~/.local/state/inferasm`, and knows the installation of before by its
  unit `q4asm.service`. Without `--model` it takes the options from the old unit's command line and goes
  on with its file of kept conversations where that lies; the old unit is kept for the way back, and is
  back byte for byte when the new server fails or the installer is interrupted, or later with `rollback
  --restart`. What it cannot say with its own options, or could not bring back, it refuses before
  anything is stopped; it copies, moves and deletes no file of the old installation
  ([usage.md](usage.md#as-a-service)).
- **The kit of the MacBook** installs `bin/inferasm` and writes `inferasm` where it wrote `q4asm`; a kit
  of before that is installed says `ENGINE=q4asm` in its settings, which the new one reads as the same
  engine. The old program stays beside the new one in `bin/`. Tried on the development server with
  bash 3.2 and a model of the kit's list: the old kit installed, the new one over it, and a new
  installation; nothing of it on a Mac.

**Verified.** The builds of before (`e8017c1`, build `d2c6c18b661e14ed`) and after (build
`5e7a6ee208b27836`) on the development server, the service stopped for it:

- The checks with the model, one after the other, on the build of after: T-ISA, T-TOK, T-CHAT, T-FWD,
  T-BATCH, T-TWO, T-SPEC, T-SRV and T-AGAIN pass.
- The same text for the same input: 300 tokens after the essay prompt with `-s 0`, and with `-s gain -M
  -F`, have the same ids and the same state checksum in every run of both builds (192 drafts, 140
  accepted in both); the logits of 512 tokens in batches of 128 are the same.
- Speed, in million cycles of the whole run, the builds in turn, the first round of each left out. Other
  programs kept the machine at a load of 17 to 25 throughout, so the runs of one build differ by up to
  3.7% among themselves:

  | | Before | After | |
  |---|---|---|---|
  | `-s 0 gen 300`, first window (before first in every round) | 40,033 40,146 39,780 | 40,222 40,417 40,189 | +0.7% |
  | the same, second window (the order changing with every round) | 40,381 40,294 39,780 39,797 39,896 | 41,250 40,214 40,585 40,155 39,752 | +0.9% |
  | `-s gain -M -F gen 300` | 26,515 26,431 26,703 | 26,549 26,613 26,521 | 0.0% |
  | `-b 128 fwd`, 512 tokens | 14,386 14,431 14,971 | 14,740 14,507 14,549 | 0.0% |

  Plain decoding is 0.8% slower on the average of the eight pairs, and between -0.4% and +2.2% in the
  single pair: these runs do not tell that apart from their own spread. No instruction of a measured
  kernel has another address or other bytes, and with drafts and for a prompt there is no difference. What is
  different between the two runs besides the build is the name of the program, which is three bytes
  longer and moves what the system puts on the stack before the program starts. Whether that is it is
  open ([plan.md](plan.md#needs-the-server)): the same build under two names would show it.
  (It was run the same day, [D108](#d108): the name makes no difference that shows.)
- Without the model, on the development server: the 28 checks of `make check-nomodel`, T-INSTALL among
  them with 1,217 checks (368 before D107), and the twelve commands of `make check-a64`, with the
  checksums that were recorded before.
- That the tests find faults: 8 of 8 put into the two names of the variables (T-ARGS), 3 of 3 into the
  old keys of an overlay (T-Q8CONVERT), 38 of 38 into the installer (T-INSTALL).

**Not verified.** Anything on a Mac: the kit, `inferasm-macos` beyond T-MACHO and the emulated run of
`inferasm-macemu`. The port on an ARM processor (under `qemu-aarch64` only). An installation of before
moved on a real systemd: T-INSTALL plays systemd with a stand-in, and the service of the development
server was left as it is. The model checks through `inferasm-macemu`.

*Reviewed the same day* by three agents that had not written it: the engine (no fault; four comments
that said something else than the code, corrected), the tests, tools and documents (no fault that
blocks; a default directory in `tools/replay.py`, four missing cases and six statements, corrected), and
the installer with the kit. That third review found the installer wanting where a move is cut or
cannot be undone: an interrupt during the move left the service stopped with an advice that was
refused; a unit that systemd has from another directory, or whose file is gone, was stopped and
could not be brought back; a wrapper (`numactl`), a variable of the engine or a `%h` in the old
unit's line was dropped or taken literally without a word. All of it is corrected, most of it by
refusing before anything is stopped, and T-INSTALL has the cases (1,217 checks; 38 of 38 faults
put into the corrected parts are found). A fourth agent read the corrected installer: the seven
areas hold, but for one fault, corrected: at a terminal a second Ctrl-C reached the `systemctl`
of the way back, which the installer started in its own process group. The programs it starts
have a session of their own now. That has no test: T-INSTALL sends its signals to one process
([plan.md](plan.md#any-machine-without-the-model)).

<a id="d108"></a>**D108 - Decisions from the probabilities of the options (2026-12-28, on request).**
Asked for: a mode that reads a text and a question and answers with a probability for each of
the given options, without generating text, with the model that is loaded; what was measured for it
before is in [plan.md](plan.md#decisions-from-the-probabilities-of-the-options).

- **What it is.** `POST /v1/systemone` and the command `decide` ([usage.md](usage.md#decisions)). A
  question is one prompt; the logits of the answer symbols at its end are the result, and the softmax
  over them, in double precision, the probabilities. Three kinds of question: `choice`, `noul` (yes or
  no) and `score` (a scale).
- **The request and the answer are Jev's**, as [JevAlt](https://github.com/mertkayacs/jevalt) documents
  them (read on 2026-12-28; none of its code is here): `state`, `questions` with `type`,
  `instructions` and `criteria`; `answers` with `choice`, `score`, `legend`, `noul`, `probabilities`
  and `confidence`; `usage` and `timing_ms`. Not theirs, and so extra fields: `threshold` and `target`
  in a question; `logits`, `logprobs`, `chosen` and `margin` in an answer; `cached_tokens`. Refused
  and not passed over: `reasoning` on or auto, `abstain`, `coverage`, which need generated text or a
  calibration that is not there.
- **The prompt is this engine's own.** Jev's decision models read all questions in one prompt, at
  places they were trained for. This model was not, so every question has a prompt that ends where the
  answer would begin, and the options stand behind symbols (`A`, `B`, ...), each one token: the
  engine checks that, and refuses a model in which two symbols share a token or one has none.
- **The fixed part first.** What is asked and the options stand in the system turn, the text in the
  user turn behind them: the same question about another text shares everything up to the text. A
  checkpoint is pinned where the text begins; after the answer the sequence goes back there and is kept
  like a conversation, so the next request with the question reads the text alone, on either fiber
  and behind other requests. No conversation gives way for it: it takes a place only when one is free
  or holds a short sequence, and only when the memory of the places has room as they are. The cost: a
  request with several questions reads the text once for each.
- **Through `chat_complete`, not beside it.** Matching a prompt against the sequences, the wait for the
  other fiber, giving way, the batches, the log line and `-L` are there once. Four of its calls are
  calls of [`src/zzsys.s`](../src/zzsys.s) now, which do what stood there unless the request is a
  decision. That file is linked last; `nm` shows the constants and variables one page further on and no
  symbol of code elsewhere (T-PLACE).
- **No threshold is built in, and the probabilities are not calibrated.** The measurements before
  this decision found that the model ranks well and says yes too rarely, and that a threshold on the
  difference of the logits gains what the most likely option does not. So the answer has the logits,
  and a request may bring a threshold; where the threshold comes from is the user's
  (`tools/decide_eval.py` chooses one on labelled texts).
- **No early exit.** Reading the answer off a block before the last one was measured before this
  decision and is not built: a linear classifier on the values behind block 20 of 40 had 98 of 100
  invented messages and all 80 invented pairs right, and merged 9 of 176 real pairs that are apart.
  Invented texts did not show it.
- **Not in the AArch64 build**, which has neither this model's pass nor a server.
- **Later, and not begun:** the small models trained for decisions (Karar-4B and its kind, of the
  Qwen3.5 structure), behind the steps of [plan.md](plan.md#other-models): they need a tokenizer and a
  template of their own, and Jev's one prompt for all questions.

**Verified.** On the development server, build `18350a2292ba8d11`, the service stopped for it:

- T-DECIDE, 35 checks: for the five questions of three requests the prompt is the documented one, token
  for token (its texts through `tokenize`, piece by piece), and the symbols are the tokens of `A`, `B`,
  `C`; the logits of the answer are those `fwd` computes for the same tokens, to the six decimals they
  are written with, and the probabilities, log-probabilities, confidence, score, margin and chosen option
  follow from them; a text with `<|im_end|>` and `<|im_start|>` in it makes no control token; a server
  gives the answers of the command.
- The fixed part is not read again: a question of 100 to 110 tokens took 1.0 to 1.1 s read whole and 0.34 s
  about another text, three questions in one request 3.3 s and 1.15 s, also behind a chat request. With
  five questions in turn and four places the one asked longest ago is read again.
- The other checks with the model pass on this build: T-ISA, T-TOK, T-CHAT, T-FWD, T-BATCH, T-TWO,
  T-SPEC, T-SRV, T-AGAIN. They ran in two parts: another user of the machine restarted it in the middle
  of T-SPEC, and the rest ran after that.
- The same text for the same input as the build of D107, and the same speed, in million cycles of the
  whole run, the builds in turn, the first round left out:

  | | D107 | D108 | |
  |---|---|---|---|
  | `-s 0 gen 300` | 39,908 40,748 39,843 40,900 | 40,768 40,379 39,913 40,040 | -0.2% |
  | `-s gain -M -F gen 300` | 26,553 26,377 | 26,452 26,711 | +0.4% |
  | `-b 128 fwd`, 512 tokens | 14,471 14,402 | 14,499 14,504 | +0.5% |
  | the build of before D107 as `q4asm` and, the same file, as `inferasm` | 39,933 40,070 40,196 40,544 39,816 39,953 | 40,491 39,982 40,002 39,891 39,981 40,999 | +0.3% |

  The last row answers what [D107](#d107) left open: one file under the two names differs by -1.6% to
  +2.6% from run to run and by 0.3% on average. The name shows no effect, and the 0.8% of D107 lies
  within what a build differs from itself.
- How good the answers are, on 48 messages and 32 pairs that were invented for it
  (`data/decide-invented.json`, `tools/decide_eval.py`; [usage.md](usage.md#decisions) has the table):
  the most likely option 38 of 48 and 29 of 32; with a threshold chosen on the other half 47 of 48 and
  29 of 32; the mean of the margins of both orders of a pair puts all 256 pairs of a yes and a no in
  the right order. The order of the two options changed 6 of 48 answers and 1 of 32. 272 questions took
  0.44 s each.
- Without the model: T-STUB asks the real server code with a stub for the model, byte for byte: the three
  kinds, thresholds (also with a model that says A, B or C), 33 requests that are refused, the fixed part
  kept and found again in turn with other questions, with chat requests, on the second fiber and behind
  long texts, and no conversation giving way for it. Of 20 faults put into `src/zzsys.s` it finds 20. The
  28 checks of `make check-nomodel` and the twelve of `make check-a64` pass.

**Not verified.** The answers on real texts: the table of [plan.md](plan.md#decisions-from-the-probabilities-of-the-options)
was not repeated through the server, since its texts lie on another machine; what was measured here is on
invented ones, which that table has shown to be the weaker test. The macOS build beyond T-MACHO, T-ABS and
its place check: no decision was asked of it. A decision that gives way to a shorter request in the
middle (the reviewers ran one on the stub: the answer was right, and its first questions were read
again).

*Reviewed the same day* by two agents that had not written it, each with the stub at hand. The first found no fault
of memory and no way for a decision to change a chat request, and five lesser ones: the fixed part could
take the memory of a long conversation where the places are at their bound; the frame was 8 bytes off the
alignment its comment claimed; `chat_complete`'s own search for a pin could move the pin; a fixed part of
4,096 tokens or more was kept twice; the bound for the size of the answers was looser and later than
stated. All corrected. The second read the corrections and found three more: the pin was not set after a
sequence whose pin had lain in another slot (a slot that is emptied keeps its pin bit, which `ck_pin`
reads as a pin: `sy_pin` cleared those bits then; since [D167](#d167) `ck_pin0` does, for chat requests too); the new cases of T-STUB raced the thread that reads the
stub's output; the bound of the answers counted descriptions that only a score repeats. Corrected, and
each has a case that fails without it. Those last corrections were not read by a third agent.

<a id="d109"></a>**D109 - Embeddings, with a model trained for them (2026-12-28, on request).**
Asked for: embeddings, from a model that was trained for them and not from the middle of the language
model (the mean over the tokens behind a block of Qwen4-35B-A3B merged at least 21 of 176 real pairs that
are apart, [plan.md](plan.md#decisions-from-the-probabilities-of-the-options)). The first model is
Qwen3-Embedding-0.6B in its GGUF files, through the second forward pass ([D106](#d106)).

- **What the vector is was read off the file and the card, not assumed.** The files
  (`Qwen3-Embedding-0.6B-f16.gguf`, `...-Q8_0.gguf` of the repository `Qwen/Qwen3-Embedding-0.6B-GGUF`)
  say `general.architecture` `qwen3`, 28 blocks, a width of 1,024, `qwen3.pooling_type` 3 (the last
  token), `tokenizer.ggml.pre` `qwen2`, `tokenizer.ggml.add_eos_token` true with
  `tokenizer.ggml.eos_token_id` 151643 (`<|endoftext|>`), and have no output matrix. The card says the
  same in its words: the vector of the last token, scaled to the length 1; a query is written as
  `Instruct: ...\nQuery:...` by the caller, a document as it is. So the engine puts the end token behind
  the text, takes the output norm at that token and scales it; it adds no instruction. The card's
  two files of settings name different end tokens (`config.json` 151643, `tokenizer_config.json`
  `<|im_end|>`); the GGUF file decides, and llama.cpp reads it the same way (the tokens below).
- **The tokenizer `qwen2`** is the engine's own with two differences, as llama.cpp has them: no marks
  among the letters of its expression, and a piece that is a token is merged like any other. `tok.s`
  lies before the kernels and did not grow: eight of its calls go to [`src/ztok.s`](../src/ztok.s)
  now, and `hp_tok` takes `qwen2` beside `qwen4`. The AArch64 port has the same kind.
- **One key more in the table of the dense pass**, `pooling_type` ([`src/dense.inc`](../src/dense.inc)),
  which both builds read; the file was refused for it before. Only 3 is computed with; another value
  runs `fwd` as before and is refused by `embed`.
- **`embed` and a server of its own.** `inferasm embed <text> <files>`, and `inferasm serve <port>
  <files>` with such a model: `GET /health`, `GET /v1/models`, `POST /v1/embeddings` in the form of the
  OpenAI API, a text or a list, floats or base64, `usage` ([usage.md](usage.md#embeddings)). It is not
  the server of the language model with a route more: that one is built on the state of one model, and
  two models in one process were not asked for. There `POST /v1/embeddings` is answered with status 501
  and the reason, and `embed` with the files of the language model ends with a message.
- **No logits.** The vector is read off the output norm, so the product with the output matrix is left
  out for an embedding: for this model that matrix has a third as many weights as the 28 blocks
  together. What it saves was not timed.
- **Refused, not passed over:** a file with another pooling or none, one that puts a token before every
  text, a tokenizer with more tokens than the model has rows, a text longer than the context or than
  8,192 tokens, and a text for which the model gives values that are no numbers.
- **Not built, and said so where it would be asked for:** shorter vectors (`dimensions`), lists of
  token ids, poolings other than the last token, a cut for long texts, more than one request at a time,
  a service through `deploy/install`, and in the AArch64 build the command and the server (it has the
  tokenizer and `fwd` for these files). The pass is the one of [D106](#d106), written for generality:
  nothing was done for its speed ([plan.md](plan.md#embeddings)).

**The bound was written before the measurement:** against llama.cpp with the same file, on 25
invented texts (Turkish and English, short and long, queries with their instruction, one with combining marks), the tokens the
same id for id, and the cosine of the two vectors at least 0.9999 with the file of float weights and
at least 0.995 with the Q8_0 file, where both programs quantize the activation of every product and
not by the same rule ([D106](#d106) measured 2 to 5% between their logits for that reason).

**Verified.** On the development server, build `10bca58d444b814b`:

- **Tokens.** For the 25 texts the ids of `tokenize` are those of llama.cpp (`/tokenize` of its
  server, the same file), and the engine puts the end token 151643 behind them as llama.cpp does.
- **Vectors, against llama.cpp** (`tests/embed_ref.py`, the cosine of the two programs' vectors):

  | File | Least | Mean | Bound |
  |---|---|---|---|
  | F16 | 0.9999997 | 0.9999998 | 0.9999 |
  | Q8_0 | 0.9989848 | 0.9995222 | 0.995 |

  Both bounds hold. With float weights what is left is the last digits of single precision. With Q8_0
  the difference is the quantizing of the activations, which each program does by its own rule: the
  Q8_0 vectors of either program lie as far from its own F16 vectors (least 0.9982, mean 0.9991, the
  same for both programs) as from the other's F16 vectors, and nearer to the other program's Q8_0
  vectors than to any F16 ones. So the bound of 0.995 was wider than needed, and a Q8_0 file costs
  about 0.001 of cosine in either program.
- **Vectors, against transformers**, through the example of the model's card (two queries with
  their instruction, two documents; the card gives the four similarities 0.7646, 0.1414, 0.1355 and
  0.6000): the F16 file gives the same four digits, the Q8_0 file differs by at most 0.0034.
- **Speed** (24 threads, other work on the machine): Q8_0 300 tokens/s for the 25 texts in one request
  and 121 for a text of 5,874 tokens, F16 235 and 109; 25 ms and 37 ms for a text of 6 tokens. llama.cpp
  was not timed.
- **The language model is as it was.** The checks with the model pass on this build, one at a time,
  with the service stopped: T-DECIDE, T-ISA, T-TOK, T-CHAT, T-FWD, T-BATCH, T-TWO, T-SPEC, T-SRV,
  T-AGAIN. Against the build of [D108](#d108), the two in turn, the first round left out, in million
  cycles of the whole run:

  | | D108 | D109 | |
  |---|---|---|---|
  | `-s 0 gen 300` | 39,943 40,212 40,452 40,369 | 40,301 39,920 40,139 39,928 | -0.4% |
  | `-s gain -M -F gen 300` | 26,697 26,575 | 26,399 26,520 | -0.7% |
  | `-b 128 fwd`, 512 tokens | 14,792 14,830 | 14,623 14,879 | -0.4% |

  The same text, the same 192 drafts with 140 accepted, the same checksums of the state and the same
  most likely tokens; the differences lie within what one build differs from itself ([D108](#d108)).
  `embed` with the files of the language model ends with its message, and T-STUB has the status 501.
- **Without a model:** T-EMBED, against the definition in NumPy (three models the test writes; the
  vectors, the same bytes for every batch, thread count and level of kernels, the server, what is
  refused), also through the macOS layer; T-TOKFILE with the kind `qwen2` in both builds, 29 of 86
  texts with other tokens than `qwen4`; the 29 checks of `make check-nomodel` and the twelve of
  `make check-a64`. Of 24 faults put into the embedding code T-EMBED finds 23; the one it cannot see
  is the logits computed again, which changes no output.

**Not verified.** A second reference program for the Q8_0 file. The limit of 8,192 tokens and an answer of 64 MiB with
the real model (the reviewers ran both with a small one). The two larger models of the family, which
the pass does not take. The macOS build with the real model, and the AArch64 build beyond the
tokenizer and `fwd` on written files, under emulation. Retrieval quality on a benchmark: what was
measured is that the vectors are those of the references, not how good those are for Turkish texts.

*Reviewed the same day* by two agents that had not written it. The first, on the code, found no fault of
memory in the server (it ran requests of up to 16 MiB, broken and half-sent ones, 78,200 texts) and
these: a vector of values that are no numbers was written as 1 and -1; a file whose tokenizer is
larger than the model let a request end the server; `add_bos_token` was passed over; the logits were
computed and never read; the OpenAI client's default `base64` was refused; a client that had left
kept the server busy with its list; a `Content-Length` that is no number counted as 0; and nine
faults the tests would not have seen. All corrected or built, with cases in T-EMBED. The second
read those corrections and found none wrong in the code, four statements of the documents that
were (a message, two counts, a list of thread counts), and that a `general.name` of about 3,900
bytes could be written past the buffer of an answer that is full to the last vector, which is in
[plan.md](plan.md#embeddings). The tests added after it (a server with a model without a vector, the
refusal of `qwen2` by the x86 engine as a failure of T-TOKFILE) were read by no one else.

<a id="d110"></a>**D110 - Text with other models: `gen`, the tokenizer of Llama 3, Q5_0 and Q5_1 (2026-12-28, on request).**
The first two steps of [Other models](plan.md#other-models): a real file of each of the three
architectures of [D106](#d106) through the engine and compared with llama.cpp, and text in and out. The
files are small ones anybody can get: Qwen2.5 0.5B and Llama 3.2 1B as `Q4_K_M`, Qwen3 0.6B as `Q8_0`.
Before this step the first was refused, the second ran through `fwd` but not through `tokenize`, and
nothing generated text with any of them.

- **Q5_0 and Q5_1** are read, in both builds. They are what `llama-quantize` writes in the place of Q4_K
  and Q5_K where a row is no multiple of 256; Qwen2.5 0.5B is 896 wide, so most of its matrices are Q5_0.
  A product with them is computed with floats: the rows are opened, once for a batch, and the activations
  are not quantized. That is exact and needed no new kernel; an integer kernel is a matter of speed
  ([plan.md](plan.md#other-models), step 4). `dequant.s` lies before the kernels, so its last jump, of the
  same length, goes to a new file behind them, [`src/zzblk.s`](../src/zzblk.s).
- **The tokenizer `llama-bpe`** beside `qwen4` and `qwen2`: the flag of [D109](#d109) became a kind
  (`tk_kind`). It has no marks among the letters, takes a piece that is a token whole, and up to three
  digits are one piece. Llama.cpp knows more names for the same rules (`llama3`, `llama-v3`); they are
  refused until a file that has one is seen. The AArch64 port refuses a tokenizer it does not have since
  this step; before, it read such a file with the rules of `qwen4`.
- **`gen`** is a loop of its own beside the pass, not `gen.s`: that one is built on the state of the
  language model, its drafts and its checkpoints, and calls `model.s` by name. It is greedy, takes the text
  without a chat template, computes logits for the last token alone, and ends behind a token that ends a
  text. Which tokens those are is not one number: Llama 3.2 names 128009 and also ends with others. So the
  three keys are looked up, and nine names: of the names llama.cpp ends a text at, about thirty, those that
  the files of the three families have. `</s>` is one of them, which in the Qwen files is no special token;
  llama.cpp ends there all the same.
- **The token before a text** is put there where the file asks for it. The file of Llama 3.2 has no key
  about it; llama.cpp does it for `llama-bpe` all the same, and so does the engine. `tokenize` prints the
  ids of the text alone, as before.
- **Refused:** a file that asks for a token before every text and names none of its vocabulary, a text
  without a token to begin with, more tokens than the context, adapters.
- **Not built:** sampling, a chat template and the server for these models (step 3), and Q4_0 and Q4_1.

**The bounds were written before the measurements, and one had to be replaced.** For files with float
weights both programs compute the same products: every cosine between their logits (each less its mean) at
least 0.9999, the same most likely token except where the first two of llama.cpp lie less than 0.05 apart,
and 48 generated tokens the same up to such a place, behind which nothing is compared. For quantized files the first bound was a cosine of
0.99 at least and 0.998 in the mean, and 19 of 20 most likely tokens the same. Two files failed it:
Qwen2.5 with a least cosine of 0.9893 (mean 0.9983), Llama 3.2 with a mean of 0.99798 (least 0.9911). That
bound took llama.cpp for the truth, but it quantizes its activations too, and by another rule. So a
measure was added that stands apart from both: the logits llama.cpp gives for the same weights as floats
(`llama-quantize --allow-requantize <file> <file> F16`). The bound for it, again before it was measured:
inferasm at most 1.25 times as far from them as llama.cpp with the quantized file is, by the mean of
1 - cosine. That 19 of 20 tokens are the same stayed. For the generated text of a quantized file the limit
stood in the program alone, not in this record: it may leave that of llama.cpp where the first two lie less
than 1 apart. That is wide; the widest place in the table below is 0.27.

**Verified.** On the development server, against llama.cpp (`tests/dense_ref.py`; three texts of 197 or 212
tokens together, five beginnings):

| File | Tokens of 39 texts | Cosine, least | Cosine, mean | Same most likely token | 48 tokens after five beginnings |
|---|---|---|---|---|---|
| Qwen2.5 0.5B, F16 | all the same | 0.9999921 | 0.9999987 | 212 of 212 | all the same |
| Llama 3.2 1B, F16 | all the same | 0.9999991 | 0.9999998 | 197 of 197 | all the same |
| Qwen3 0.6B, F16 | all the same | 0.9999967 | 0.9999998 | 212 of 212 | all the same |
| Qwen2.5 0.5B, Q4_K_M | all the same | 0.9893048 | 0.9982758 | 206 of 212 | two the same, three leave it where the two largest lie 0.05 to 0.08 apart |
| Llama 3.2 1B, Q4_K_M | all the same | 0.9910968 | 0.9979813 | 192 of 197 | two the same, three leave it at 0.01 to 0.27 |
| Qwen3 0.6B, Q8_0 | all the same | 0.9980005 | 0.9995043 | 206 of 212 | three the same, two leave it at 0.05 to 0.08 |

The three F16 files were made from the quantized ones and hold their weights rounded to half precision, which
changes a matrix by about 0.0002 of its size. How far each program is,
with the quantized file, from the logits of those weights as floats (the mean of 1 - cosine):

| File | inferasm | llama.cpp |
|---|---|---|
| Qwen2.5 0.5B, Q4_K_M | 0.001184 | 0.001499 |
| Llama 3.2 1B, Q4_K_M | 0.001506 | 0.001462 |
| Qwen3 0.6B, Q8_0 | 0.001088 | 0.001085 |

So what separates the two programs with a quantized file is the quantizing of the activations, of which each
has its own; neither is much nearer to the weights. Qwen2.5 comes out nearer with
inferasm, as is to be expected where the activations of most products are not quantized at all.

- **Both builds alike:** the AArch64 build under emulation gives the same six tokens and the same text as the
  x86-64 build for the three quantized files, and the same ids from `tokenize`.
- **Without a model:** T-DNGEN, new: the tokens of `gen` against the pass in NumPy, the token before a text,
  the ends of one, the limits, in both builds and through the macOS layer. T-DEQUANT with the two types,
  T-DENSE with two models of them, T-TOKFILE with the kind `llama-bpe`, T-GGUF with 63 files more; the
  port runs 130 of its files now, 49 before. The 30 checks of
  `make check-nomodel` and the 13 commands of `make check-a64` pass.
- **Faults put in,** one at a time, 53 of them, in both builds: 50 are seen by the check named for the part. Of
  the other three one changes the speed alone, and two take away a comparison that no output depends on (an id
  beyond the tokens has an empty text).
- **T-STUB** failed in three runs, beside other checks or right behind them, at the time between the first two chunks of a slow
  stream (0.21 to 0.27 s, for 0.28 at least). The program it runs differs from that of the commit before in its
  build id alone. The first chunk had reached the test late and the second in time, so the bound is now on the
  time since the request; an interval of 200 ms in the place of 300 is still seen.
- **A fault these found while it was written:** a mask of `src/zzblk.s` held its bits in the wrong order; the
  file of Qwen2.5 gave noise, and T-DEQUANT, extended to the two types, showed 605 of 2,304 values wrong.

**Not verified.** Speed: none was measured, and nothing was done for it. The checks with the language model, which
need the service stopped: the code before the kernels lies where it lay, instruction by instruction
(T-PLACE); what changed in it are one constant, one register and the targets of a jump and a call. The macOS build with a real model. Larger models of the
three families within the limits, and files made by other quantizers.

*Reviewed the same day* by four readers who had not written it (the x86-64 code, the AArch64 code, the tests,
the documents), each with a second one who tried to refute what the first had found. They found no wrong
output and no access outside a buffer, and 33 points, some of them twice, all confirmed and all dealt with:

- **In the code.** `-b 1` could not be told from no `-b` and read the text 128 tokens at a time, in `embed` and
  the server of embeddings too: `cmd_nums` now keeps which options the line had (`dn_opts`). Four names that
  end a text in llama.cpp with the Qwen files were missing. The port took a number of 20 digits for `gen` as
  none, and looked at the first entry only of a key that a file has twice.
- **In the tests.** Eight faults the readers put into the code went unseen, four of them in the port as well:
  no room for the new tokens, a block too many of Q5_0, a wrong bit in the set of element types, ids that come
  all at the end, the last instead of the first of equal logits, `add_bos_token` of another type, an end token
  that comes first, three digits at the end of a text. Each has a case now that sees it.
- **In the documents.** Old counts, commands and exceptions in five pages, and four statements of this record:
  the names llama.cpp ends at, the weights of the F16 files, a limit that was not written here, and
  that the token before a text was compared id for id. It is not: `tokenize` does not print it, and
  `dense_ref.py` took it from llama.cpp. A build without it left llama.cpp's text at the first token.

Two more read those corrections. They found nothing wrong in the code, and six points: a test that could
fail on a loaded machine (it now looks at the first id of 9,000), two comments of the port, and three
statements of the documents. What was changed after them, tests, comments and documents, was read by no one else.

<a id="d111"></a>**D111 - The Ryzen 9 7950X again: a prompt in 18% less time, and a model that comes back at once (2026-12-28, on request: optimize for that server).**
What the server is asked there was read off the timing lines of its log (the numbers only): short
requests, 445 tokens in the middle, some 200 of them new, and 9 tokens of answer. So the prompt is 85% of
a request, and [D101](#d101) and [D102](#d102) had left two things to gain.

*The kernels of `src/zk_zen4.s`.* Measured alone, in cycles of the time-stamp counter for 256
weights and one activation (the best of several runs on three cores):

| | 4 activations | 8 | 32 |
|---|---|---|---|
| Q8_0, rows of 2,048 | 11.2 -> 6.1 | 9.5 -> 6.3 | 9.5 -> 6.3 |
| Q4_K | 16.7 -> 12.4 | 19.2 -> 12.3 | 20.6 -> 12.7 |
| Q5_K | 18.3 -> 13.8 | 19.8 -> 12.8 | 20.7 -> 13.3 |
| Q6_K | 16.0 -> 11.9 | 17.8 -> 12.0 | 19.3 -> 12.4 |

- **The activations begin on a cache line.** `act_q` lay 16 bytes into one, although a `.balign 64`
  stands before it: `.lcomm` puts the buffer into another section than the one that aligns. So every
  load of 64 bytes touched two lines, and Zen 4 has one such load a cycle. This alone took 12 to
  20% off the kernels. The data behind the buffers moved by a whole page.
- **Four activations together in the K kernels.** An activation has four float sums, and four of them
  fill a register: the sums of the lanes, the conversions and the float part are done once for four.
  Each lane sees the operations of before in their order.
- **At most eight activations a pass** (eleven at the end). They lie 8 KiB apart, so the same block of
  all falls into the same sets of the first cache, which has eight ways: with 16 and more the gain
  was gone before this.
- **Two Q8_0 rows at a time** for four activations, which are then loaded once for both.

The results are the same bit for bit (T-KFILE, which now tries the numbers of activations at which
the ways part; T-ISA with the model against the AVX and AVX2 kernels). With one activation nothing
changed, and generation is as fast as before: the memory is its limit.

*The model leaves the memory.* It is a shared machine: when the server had been idle, nothing of the
model file was in the page cache and 2.3 GB of its private copy lay in the swap. The first
request after a pause of five minutes or more took 4.8 s for its prompt in the middle and 22.9 s at worst,
where the others take 0.9. The engine read experts ahead only on a machine too small for the model
([D87](#d87)), and that did less than it said: Linux reads for one `madvise` no more than the
read-ahead of the disk, 128 KiB here, of an expert's 600 KB. Now (`src/zzwake.s`):

- the calls are made for every 128 KiB;
- at every block of a pass at most eight `mincore` calls look whether the experts are there. If not,
  those of the pass are asked for at once, and a thread beside the pool asks for all others, block by
  block; another one asks for the private copy;
- only with one memory node, only when `MemAvailable` and the limit of the container leave room, and
  each at most once a minute. Whoever runs the program has to own the model files or be root:
  `mincore` tells others that everything is there, and then all is as it was.

**Measured** on that machine ([machines/ryzen7950x.md](machines/ryzen7950x.md#the-second-time-2026-12-28-d111)): a
prompt of 489 tokens takes 17.9% less time with 16 threads (the best of eight runs each, 17.7% by the
middle one); drafted generation is the same within the spread. With the model out of the page cache the
second request behind the pause took 0.9 s with the helper, where it had taken 1.7 to 3.6, and the first 2.8 to
3.4 s where it had taken 3.2 to 5.4: the disk gives 7.4 GB/s and a request needs some 10 GB of experts, so the first one stays
slow. From the swap, 1 GiB comes back in 1.8 s when it is asked for as a whole and in 2.3 s by page faults.

**Not done.** A wider float part for the float kernel, the vector functions and the quantizing of the
activations: AVX still, about a tenth of a prompt. Nothing keeps the model in memory: that is for the
owner of the machine to say (a limit for the swap of the container; 16 threads in the place of the 12 it
runs with gain about a tenth).

**Verified.** On the Ryzen, with the model, one at a time: T-ISA, T-BATCH and T-DECIDE on the form that went
into `main`; T-CHAT, T-AGAIN (every draft option, with a draft block of its own) and T-DECIDE on the one before
the merge with [D110](#d110); T-TWO on the one before the review. T-SRV on the one before the merge: all but two checks, an idle
server that writes its conversations within 120 s and what follows from it; the build of [D109](#d109) fails there
in the same way ([plan.md](plan.md#needs-the-model)). Without the model: `make check-nomodel` and
`make check-a64` on the development server, T-KFILE and T-WAKE on the Ryzen. Of seven faults put into `src/zzwake.s` T-WAKE finds
six; the seventh asks for more in a call and changes nothing. T-LORA fails on the Ryzen with the build of
[D109](#d109) as well: one value of 960 is 7.7e-5 from the reference in NumPy, where 3e-5 is allowed.

**Not verified.** T-SPEC on the Ryzen: it was stopped, since the machine was short of memory and serves others.
T-TOK and T-FWD, for which there is no llama.cpp there. The first request after a pause with the form that went into `main`: the runs
above are of the one before the review, and the live server had the model file in use afterwards. The
language model on the development server with the buffers on a cache line; an embedding takes there what it took (2.22 s
and 2.21 s). The other machines with AVX2 and AVX-VNNI, whose kernels did not change.

*Reviewed the same day* by an agent that had not written it, the AVX-512 code by reading. It found no
fault in the kernels, and in `src/zzwake.s`: the two helpers shared one time, so that asking for the private copy
kept the experts waiting for a minute; the private copy was asked for without a look at the memory; with two
memory nodes the helpers would have brought pages to the wrong one; a helper could share the cpu of
a pool thread; and T-KFILE did not try the new Q8_0 way. All corrected, the first with a case in T-WAKE. The
corrections were read by no one else.

*T-WAKE, 2026-12-31.* On the ARM server ([arm64.md](arm64.md#the-machine-it-was-begun-for)) it failed in 3 of 26 runs, with too few pages of its file in memory, while
another program there read a model from the disk all the time. The program of the check took the count of its last look, up to 10 s later, unless one look found every
page. In the one failed run that was watched, 29,696 to 30,336 of the 30,720 pages had come, more than the 29,184 the check asks for; then the system took them back, in one
state all of them. A page counts now if it was in memory at any look. With a third of the file thrown out of the page cache 0.25 s after it came, the check as it was fails in
all four states that bring the stacks back, and passes as it is. Five faults put into `src/zzwake.s` (three blocks left out, one stack of three, every second piece, nothing asked for, the room not
looked at) are found by both, with the same counts. Then 20 of 20 runs passed on the ARM server with that program still reading, and 10 of 10 on the development laptop (btrfs). By the
rate before, 20 runs without a failure could still be luck, about one time in eleven; the trial with the thrown out third could not. Read by one reader who had not written it: no fault, three wordings corrected. Nothing under `src/` changed.

<a id="d112"></a>**D112 - A short answer in one pass (2026-12-28, on request: 100 tokens a second on the Ryzen 9 7950X).**
The request was a number: generation at 100 tokens a second on that server, with whatever is special about
it. What was measured first, on the build of [D111](#d111), with other programs on 10 to 30 of its 32 hardware
threads ([machines/ryzen7950x.md](machines/ryzen7950x.md#the-third-time-2026-12-28-d112)):

- The memory gives 70.8 GB/s, a pass reads 2.97 GB: 24 passes a second is the bound, the engine makes 19.3
  (57.5 GB/s, 81%).
- With drafts (`-s gain -F`), 200 tokens: Turkish prose 33.7 tokens a second, code 51.6.
- A pass with more positions, by `fwd -b` over 256 tokens: 8 positions in 120 ms, 16 in 163 ms. So a round
  of a token and 15 drafts that are all right gives 98 tokens a second, one of 8 gives 66. No draft source
  is right that often on new text. 100 tokens a second for one answer of new text is not within this
  machine's memory, with the weights as they are; and the service there has never had two requests at a time.

So the question was put to the user what to do, with these numbers, and the answer was: the short answers of
the live service. Its log (the numbers only) has 173 requests, 132 of them with an answer of 8 or 9 tokens,
114 of those the same length, in 179 ms in the middle: 50 tokens a second. They are JSON objects of a decision,
the same few again and again.

*Why they took two or three passes.* A copy draft needs four tokens to find a place, and the corpus it searches
holds generated tokens only ([D32](#d32)): the first three tokens of an answer are never part of a copy. The
draft head covers them one or two a round. Every pass reads the 2.3 GB that all its positions share once more.

*What was built* (`src/zzwhole.s`). The answers of 2 to 16 tokens are kept whole, at most 32 of them, each
with a count. At the start of a round, when the answer so far and the round's token begin a kept answer that
goes on, the token and what follows it there are handed to `gen_next` as the tokens the caller expects
(`ext_ids`, the way the frame of a tool call comes): they are the drafts of the round, no draft step is
computed, and the model verifies every one. Of several kept answers that fit, the one that followed the two
answers before most often is taken, then the one that followed the answer before, then the one given most
often, then the last: a server that asks everything twice, or about things that alternate, or mostly gets one
answer, is guessed right. A wrong guess ends the round at the token that differs, and the next round finds the
answer with that token: one short pass more. The text is the same, token for token, as with every draft.
What the caller expects itself (a tool call) goes first.

`gen.s` reaches the file through three instructions that replace instructions of the same length: in
`gen_begin` (the answer before is kept), in `gen_next` where it loads `ext_n`, and where it called `corp_add`
(the tokens of the answer are noted). No code symbol moved; the variables are ten pages of `zvars`.

**Measured** on the Ryzen, a server of its own beside the live one, `-t 16 -s gain -F data/draft-ids.txt`,
requests of the shape the bridge of that service sends (a question, a text, `{"karar": "..."}` as the answer,
8 tokens), the server's own figure, the build of [D111](#d111) and this one in turn:

| The order of the requests | Build of D111 | This build | Answers in one round |
|---|---|---|---|
| As in the log of the service: one answer four times in five, every request twice; 64 answers, three times in turn | 48.1 to 48.2 | 86.2 to 86.5 | 57 of 64 each time (the build of D111: 4 of 64, counted in the first of the three) |
| Every request twice, the two answers in turn; 64 answers | 35.3 | 83.0 | 60 of 64 |
| The two answers in turn; 32 answers | 35.2 | 63.4 | 29 of 32 |
| Drawn at random; 64 answers | 35.7 | 50.7 | 37 of 64 |

Tokens a second, all tokens of the answers over the time the server gives for them. During the last three
rows other programs took more of the machine (a prompt took 810 ms in the middle where it took 577), in the
second row only while the build of D111 ran: the count of the answers in one round does not depend on that,
the times do.

An answer in one round takes 83 to 97 ms, 84 in the middle: 8 tokens at 95 a second. The build of D111
took 169 to 171 ms in the middle. An answer that was guessed wrong takes 147 to 150 ms in the middle. The
answers are the same in every run. A request as a whole (the client's time) is 15 to 16% shorter in the
first row: 64 requests in 25.5 to 25.6 s where they took 30.2 to 30.3. Where the order of the answers says
nothing (the last row), 37 of 64 are still one round: the two answers are about as frequent.

**Not reached: 100.** A round of 8 positions is 84 ms on this machine, and it is memory: the weights all
positions share and the experts of each. Two ways past it were looked at and not built. The drafts of an answer
could ride in the last batch of its prompt, where the shared weights are read anyway (9 positions more for
about 50 ms): but a batch of more than 16 tokens can only be committed whole (`fwd_commit`), so a guess that
is wrong there would cost the batch again. And weights with fewer bits or fewer experts a token change the
text ([D14](#d14)). The application could also ask for a decision without any generated token
(`POST /v1/systemone`, [D108](#d108)); that is for the owner of the service.

**Not tried:** 2 MB pages for the private copy on this machine with its one memory node (the reason they
failed on the first server, [D36](#d36), does not hold here). The machine had 0.8 GB free and no free block
of 2 MB at the time; making them would have taken the page cache of the other services. Tried on 2026-12-31: the
kernel gave 76 of the 2,436 MB asked for, so it is still not known ([the record](machines/ryzen7950x.md#the-eighth-time-2026-12-30-d141)).

**Verified.** T-WHOLE (new, without the model): the three calls in a program of their own against the rules
written again in Python, about 80,000 calls in four scripts, the registers each call has to keep; eleven models
with one rule changed each are all told apart. T-AGAIN has a part with short answers: seven requests for a
decision with each of `-s 0`, `-s 3`, `-s auto` and `-s gain`, the answers of `-s 0`, and an answer given
again in one round.

On the Ryzen, one at a time, beside other programs, the build `9280815a9cbc5fbc`: T-AGAIN with a draft block of
its own (`MTP`) and without, T-TWO, T-DECIDE and T-ISA pass; T-SRV passes but for the two checks that fail there
since before ([D111](#d111): an idle server that writes its conversations, and what follows from it).
`make -k check-nomodel` passes but for T-MACHO (no `llvm-objdump` there) and T-STUB. T-STUB fails there in
one check that counts the chunks of a waiting stream in 1.5 s (5 to 7 are allowed, 8 came): run six times in
turn with the sources of before the change, it failed three times with the change and five times without,
and it fails on the laptop in the same way with both. Once in nine runs, with a load of 20 on the machine,
another of its checks read the log before the line of a decision was written. T-SPEC and T-BATCH pass on the
build `c64745c9f725a548`, which is the same program but for the 16 bytes of its identity: only comments changed
after it. No symbol of another file moved (`nm` of the builds before and after: the end of the data alone, by
the pages of `zvars`), and T-PLACE passes with the list as it was.

**Not verified.** T-TOK and T-FWD (no llama.cpp on the Ryzen), T-CHAT (no jinja2 there), T-CTX and
`make check-a64`. Nothing ran on the development server, so `make check` as a whole has not passed on this
form. The requests of the measurement are made up after the bridge of the service, with answers of 8 tokens;
its own requests (mostly 9 tokens) were not sent in it. Sampling at a
temperature above 0, requests with tools and two requests at a time with kept answers: only what T-SRV and
T-STUB happen to run of them. Text of other kinds was not timed again; a request whose first token begins a
kept answer and then goes on differently has one round of up to 15 drafts that are not all right.

*Reviewed the same day* by an agent that had not written it, by reading. It found no fault in the engine's
code: nothing that changes the text, no register the three places in `gen.s` need, no access outside the
tables. It found that T-STUB did not link the new object, that three comments and the workflow guide still
said which file is linked last, that documents were missing, and that T-WHOLE showed its sensitivity for six
rules only; all corrected, the last with five more models (the two fibers, the caller's tokens, a place that
is taken again, an answer that is not kept, a count at 255). The corrections were read by no one else. What it
raised and what stays as it is: the order of the answers is the server's, not a fiber's; an answer is kept
only when its fiber begins the next one; and how long a short answer takes can tell a client that the
server gave it before, to anyone, as with the corpus of [D32](#d32).

*Installed in the service the same day*, when the user had said so (18:03, the way its start script says, half
a minute without the service). Its own log, the numbers only
([machines/ryzen7950x.md](machines/ryzen7950x.md#the-third-time-2026-12-28-d112)): of the first 52 answers of
9 tokens 50 were one round, 92 ms in the middle where the 206 before took 176; that is 98 tokens a second, and
the lines of 90 ms read 100.0. Four answers took seconds while a second engine ran on the machine and the
service waited for processors, as 11 of the 206 before had.

<a id="d113"></a>**D113 - The chat server with other models (2026-12-28, on request).**
Step 3 of [Other models](plan.md#other-models): `inferasm serve <port> <file>` with a file of the
architectures `llama`, `qwen2` and `qwen3` answers `/v1/chat/completions`. Before, that command was
refused for such a file unless it was one for [embeddings](#d109).

- **The request path is the one of the language model.** `http.s`, `zserve.s` and `chat.s` read the
  request, queue it, write the stream, look for stop strings, hold a JSON answer to its form and count
  the tokens. A second server would have been shorter to write and would have had to find the faults of
  the first again. What differs is in one new file, [`src/zzchat.s`](../src/zzchat.s): the prompt, the kept
  conversations and the next token. It is reached by calls of the same length as the instructions that
  stood there, so no measured code moved ([D90](#d90)); with the language model each goes on to what it
  replaced. `tests/place.txt` changes by the new label `chat_answer` and by names that became global.
- **The chat template is not run, but recognized.** It is a program in Jinja, and an interpreter for it would be
  larger than the rest of this step. Three forms are written by the engine: ChatML, Qwen3's and Llama 3's.
  Which one a file needs was decided in three ways, the first two of them wrong:
    - *By its marks* (`<|im_start|>`). Hundreds of published models are fine-tuned with a template that has
      those marks and a sentence of its own; they would have got a prompt they were not trained on, without a message.
    - *By its texts*: 500 lines split the template into tags and branches and took it when all it can write
      is a piece of a form. The second review ran it on 762 published templates: of the 186 it took, 26 give another
      prompt with jinja2 (a line feed behind a tag, a role that is renamed, reasoning that is kept). What a
      program writes is not to be read from its texts.
    - *By its hash*, which is what is built. [`tools/chat_templates.py`](../tools/chat_templates.py) collects
      the templates of the most downloaded GGUF files, runs each with jinja2 on the conversations of T-DNCHAT, and
      writes those that are one of the forms in every one of them into [`src/zztpl.inc`](../src/zztpl.inc), with
      16 bits of what the form needs to know. The default system text is left out of the hash, since fine-tuned models
      change it more than anything else; it is taken from the file. Of 803 templates 210 fit, in 174 hashes; they are 75% of the downloads
      of these architectures. Every other template is refused at the start, also one that differs in a byte.
  The price is that a template published tomorrow is refused until the table is written again, and that the forms
  of Mistral and DeepSeek are not there. An interpreter would end both, and give the tools; it is
  [open](plan.md#other-models).
- **A conversation is its tokens and the addresses of its keys and values**, so another one is taken by
  writing addresses, and an earlier point of it by setting a length. `-c` says how many are kept beside
  the current one, 3 without it. One goes on in place when the prompt continues
  it, and of two that share as much with the prompt that one is taken; otherwise what is shared is copied, to
  an empty place first, and then over the one used the longest time ago. The memory is
  not bounded together: the start says how many there are and what each may take.
- **Settings that a request leaves open** are those of llama.cpp: temperature 0.8, `top_k` 40, `top_p`
  0.95, `min_p` 0.05. Reasoning is off unless it is asked for, as with the language model.
- **A long prompt** is read in batches that become smaller when one takes more than a second, so that
  `/health` and the queue are looked at in between.
- **Reasoning that is never closed.** The template of Qwen3-2507 leaves it to the model whether it reasons. What such a
  model writes between the marks is given as `reasoning_content`, asked for or not.
- **Refused:** tools (their form differs from template to template), `-k`, a file without a template.

**Verified.** On the development server.

- **Against llama.cpp**, with five real files and eight conversations each (sixteen for Qwen3, with the
  reasoning on and off): the text and the tokens of all 48 prompts are the same. The answers at temperature 0, up to 60 tokens:

| File | Prompts the same | Answers the same |
|---|---|---|
| Qwen3 0.6B, F16 | 16 of 16 | 16 of 16 |
| Qwen2.5 0.5B, F16 | 8 of 8 | 8 of 8 |
| Llama 3.2 1B, F16 | 8 of 8 | 8 of 8 |
| Qwen2.5 0.5B, Q4_K_M | 8 of 8 | 7 of 8 |
| Llama 3.2 1B, Q4_K_M | 8 of 8 | 5 of 8 |

  With quantized files the two programs quantize the activations by rules of their own; how far each is from the
  weights as floats was measured with [D110](#d110).
- **Against jinja2**, every published template of the table through the program (`tools/chat_templates.py check`):
  210 templates, 18,049 prompts, no difference.
- **T-DNCHAT**, new, without a model: 1,178 checks, in the x86-64 build and through the macOS layer. The 33 checks of
  `make check-nomodel` and the 13 commands of `make check-a64` pass, T-PLACE with GNU ld 2.46 and 2.47.
- **Faults put in.** 117, one at a time, in copies of the source: T-DNCHAT finds 113, some of them by a server that ends
  or no longer answers. Of the other four one only lets the queue wait longer while a long prompt is read,
  and three change nothing a client can see: each takes away a test that another one makes good. Faults that were not found
  before led to cases for the limits of the template, the kinds of its marks, a default text outside a tag, a waiting
  stream and the place a conversation takes.
- **Two faults of the check itself.** Eight runs side by side stopped at a prompt of 32,000 tokens read one at a time
  (`-b 1`), 25 s alone and over 180 beside the others. It now leaves that prompt too, and reads in the log how far it came.
  And of six requests that have to be refused after ten seconds in the queue only the first was in it: eight fit, and
  the check had sent more. The others waited outside, where no answer can be begun too early, and passed whatever
  the server did. A fault put into `sv_most` that no check found showed it.

**Not verified.** The big language model with this build: its service was not stopped for it. `gen.s` has one call
of the JSON path replaced for this step (T-STUB and T-PLACE pass). Speed, which is step 4. Files with a matrix row of
more than 8,192 values, refused since [D110](#d110). The macOS build on a Mac. Open: an answer that begins
with white space and then opens its reasoning gives it as content (no model that does so was seen).

**Reviewed** four times by agents that had not written it, each with trials of its own on the server.
The first, of the first form, led from the marks to the texts. The second found the 26 templates above, a template that took
quadratic time, that asking the first question of a long conversation twice overwrote that conversation, and two checks that
could not fail or depended on the speed of the computer. The third, of the table, compared the hash with Python's on 2.9
million templates and the prompts of 210 templates in 87,772 further conversations. It found
that the template in Qwen's own Qwen3 files (9 million downloads) looks for the marks of a tool anywhere in a question, which
none of the 26 conversations told apart (a flag, and four conversations more); that some templates
always close the reasoning (a flag); that marks in a default system text have to be tokens; that Jinja makes a line feed of a
carriage return; that a template of 256 KB held the start for 30 seconds; and that a new conversation overwrote the
newest one when all share a long system text, by a rule that took the place of a conversation sharing half (gone: the oldest
gives way). All corrected.
The fourth read the corrections and found no fault in what the server does (400,000 random templates and 40,000 default texts
against Python, 1,783 requests against a fresh server, 4,680 against a model of the rule for the conversations). It found that
no case could tell the new limits of the template from none; both sides of each are now in T-DNCHAT. So is a
waiting stream whose prompt is too long by the system text of the template alone.

<a id="d114"></a>**D114 - A short answer with the last batch of its prompt (2026-12-28, on request: 125 tokens a second on the Ryzen 9 7950X).**
After [D112](#d112) the service there gives its answers of 9 tokens in 92 ms, 98 tokens a second, and the
request became 125. D112 had named what stands in the way: a round of nine positions is a pass of its own, and
before its first position a pass has read every matrix that all positions share. By `fwd -b` a pass of 4
positions takes 99 ms there, one of 8 takes 120 and one of 16 takes 163: about 5 ms a position on some 75 ms
that no position can be blamed for. The last batch of the prompt pays those anyway.

*What was built* (`src/zzwith.s`). The answer that is expected (a kept answer of `src/zzwhole.s`) is put
behind the last tokens of the prompt, in the prompt's last batch. The output layer is computed for the
prompt's last position and for every draft (`fwd_batch` did it for the last token or for all), and the model's
own choice at each of those positions is compared with the draft behind it, as a round of `gen_next` does.

- *All right:* the batch is committed, and `gen_begin` hands the tokens to `gen_next`, which gives them out
  before it does anything else.
- *One wrong:* a batch of more than 16 tokens can only be committed whole (`fwd_commit`), so there is no
  state behind the last right token. The state goes back to a checkpoint taken before the batch, and the
  batch is run once more with the prompt's tokens, the tokens that are known now (the drafts that were right
  and the model's own token in the place of the wrong one) and, when a kept answer begins like that, the rest
  of it as drafts. The third batch has no drafts. A wrong guess costs a batch.
- *The same prompt again:* after such a batch there is no state of the prompt's end to go back to, where a
  request asked again started before. So the logits of the prompt's end and behind every token of the answer
  are kept (18 MB), with the prompt and the answer; when the very same prompt comes and the sequence still
  ends with that answer, the model's choices are made again in the kept logits, and the answer is given
  without a pass.

Every position is chosen once, in its order, so the reader of a JSON answer sees what it would have seen.

*When.* Temperature 0 (a drawn token may only be drawn by `gen_next`), no tools under a grammar, no reasoning,
no decision, the other fiber without a request, a last batch of the prompt that has room for the drafts (128
tokens in all); an answer
that followed the answers before it at least twice and more than twice as often as any other; and guesses
that were right four times in five lately (a quarter of the way to 0 or 1 with every answer: after a wrong
guess the next answers are rounds of their own until guesses hold again). In any other case the prompt is
read as before and the answer is a round as in D112.

*What the server reports.* The time of the prompt ends where the last batch has done its share for the
prompt: the share of the answer's tokens in that batch, by their number, and every batch that was run again,
count as time of the answer. Without that the line of such a request read `generated 9 tokens in 1 ms`.

`chat.s`, `gen.s` and `model.s` reach the file through seven instructions that replace instructions of the same
length: no code of those files moved. The code of `zzwhole.s` behind them did, with its new entries, and
its tables by 32 bytes inside their pages; the variables of `zzwith.s` are six pages of `zvars`.

*Measured* on the Ryzen 9 7950X ([machines/ryzen7950x.md](machines/ryzen7950x.md#the-fourth-time-2026-12-28-d114)),
the build of D112 and this one in turn, a server of its own each, requests as long as the service's (prompts of
486 to 660 tokens of which 394 are the same, answers of 8 and 9 tokens), the answers the same in every run:

| | Build of D112 | This build |
|---|---|---|
| The short answers of the service's own log in their order (60, every prompt new): all answers | 93.8 to 94.8 tokens a second | 150.5 to 150.8 |
| of them with the prompt | none | 43 |
| An answer of 9 tokens that came with its prompt, by the server's line | 90 ms | 34 ms in the middle, 28 at best |
| the same by the request: prompt and answer | 692 to 710 ms | 617 to 619 ms |
| The 60 requests, prompt and answer | 44.5 to 44.7 s | 41.8 s |
| A guess that was wrong (2 of the 60) | 147 to 172 ms | 168 to 214 ms |
| Every request twice, one answer in four another one (64): all answers | 89.7 to 90.3 tokens a second | 112.3 |
| of the 32 new prompts with the prompt; of the 32 asked again without a pass | none; none | 11; 14 |

An answer that comes with its prompt costs 21 to 27 ms of the request, where a round of its own costs 90. In
the second order one guess in four is wrong, the guard holds most answers back, and a wrong guess that is
made costs 370 to 420 ms where the round took 172: that order is what the guard is for.

**Not done.** A batch run again reads the prompt's last tokens again, up to 126 of them: keeping the
state behind every token of a large batch, as a batch of 16 does, would make a wrong guess as cheap as it is
in a round, and is a change to the state sets of `src/model.s`. Requests of two fibers at a time read their
prompts as before.

**Verified** on the Ryzen 9 7950X, one check at a time, the build `0457d60071ce1c7e` and then, with the sources
of [D113](#d113) under it, the build `a80c6e77a3ede969`, which is the one that is published: T-AGAIN (new: fourteen
requests with longer prompts get the answers of `-s 0`, and with each draft option seven of the twelve that get
one answer come with their prompt), T-TWO, T-DECIDE, T-BATCH, T-ISA, T-SPEC; T-SRV but for the two checks of
the idle server, which fail there with the builds before too; `make -k check-nomodel` but for T-MACHO
(`llvm-objdump` is missing there) and, with the second build, T-DNCHAT (no jinja2 there) and two checks of
T-STUB that are not of this step (below), with T-PLACE on the list as it was, T-WHOLE (new: `am_early`, a twelfth
model with one rule changed) and T-STUB. T-STUB has a group for this step, with a scripted model whose answer
is another one for a text with the byte 1, and a pass of more than 16 tokens now spoils the state there as it
does in `model.s`: the first answers as rounds, later ones in the one batch of their prompt, the same request
without a pass, a wrong guess as the batch run again with the four tokens that are known, the guard, no such
batch when tokens are drawn, and a short request that comes while such a prompt is read. Of eleven faults put
into `src/zzwith.s` it finds eight; one changes nothing that can be reached, and two cannot show with that
model. In the measurements every answer was that of the build of D112, which has none of this code; the first
order was measured once more with the second build, 94.3 tokens a second against 151.7. Not run: the checks
against llama.cpp (T-TOK, T-FWD), which is not installed there, T-CHAT and T-DNCHAT (no jinja2 there), T-CTX,
the AArch64 port, and anything on the DL360p.

*The two checks of T-STUB.* Its queue part counts the chunks a waiting stream gets in 1.5 s and allows 5 to 7;
it counts 8 when the thread of the check wakes late. With the whole of T-STUB that happened on the Ryzen in the
run of the second build and in one of three runs after it, and on the development laptop in 7 of 10 runs with
the sources of D113 and in 4 of 6 with these. The group of this step read every line of its server's passes
again each 5 ms while it waited, which kept the other threads of the check from their turn (9 of 9 runs failed
on the laptop then); it reads the new lines only now, in the commit behind this one. The group itself passed
in every run. (The bound of 7 went with [D121](#d121), the count itself on 2026-12-31; both stand there.)

*Published before the last checks ended.* The commit of this step was pushed at 20:29, by another session
working in the same directory, while T-BATCH, T-ISA, the checks without the model and T-SPEC of the second
build still ran; its message says they had passed. They ended at 20:46 with the results above.

**Review** by a second reader that had not seen the work, twice. The first found that the mark "the last
chunk of this feed is not the prompt's end" belonged to no fiber: a request that came while such a prompt was
read got no logits for the end of its own prompt, and its answer was made of what the workspace held. The
mark is the fiber's now, and T-STUB has the case (it shows as an answer of `!`). It also found that the hook
in `fwd_batch` took the place of two instructions, which T-PLACE counts (now of one), that a checkpoint at a
multiple of 256 was lost where the last batch went back to `gen_feed`, and that a batch run again computed
logits for the known tokens, which nothing reads. With these the limit on the last batch became what it is:
the prompt's tokens and the drafts in 128, not 112 and 16. The second read the corrections and every variable
of the file against a request of the other fiber, and found no fault in the code; what it found in the new
part of T-STUB (a window of 80 ms in which the case was a check) and in this record is corrected, by the
author alone. Left as they are: `pf_done` is safe because nothing gives way between its two places, not by
a fiber of its own; a batch that is run again does not ask whether the client is still there; and a request
that gives way and begins again counts as a wrong guess.

*Installed in the service the same day*, when the user had said so (20:34, the way its start script says, half
a minute without the service; the binary that was checked, byte for byte). The service had no request of its
own in the minutes after. Of twelve made-up requests through its bridge with one answer of 8 tokens, sent while
no other engine ran, the first took 148 ms, six were one round of 85 to 87 ms, and the last five came
with their prompt in 32 to 34 ms by the server's line
([machines/ryzen7950x.md](machines/ryzen7950x.md#the-fourth-time-2026-12-28-d114)). Its own requests came
at 22:35: 199 answers of 8 and 9 tokens at 82.2 tokens a second by the server's lines, the last 60 at 132.7. The
guess was right for seven in ten, the guard let 62 of the 199 through, and a wrong guess with the prompt cost
170 to 450 ms, more with more tokens of the prompt in the batch (the same record).

<a id="d115"></a>**D115 - The speed of the second pass (2026-12-28, on request).**
Step 4 of [Other models](plan.md#other-models). Until now the pass for `llama`, `qwen2` and `qwen3` read its
matrices from the mapped file, opened float and Q5 rows for every product, and did everything but the products and
the attention on one thread. A timer around every part of it showed where a batch went: with 24 threads and a prompt of about 985 tokens,
the feed-forward products took 45% of the time of Qwen3 0.6B as F16 and 64 to 67% of the two files as `Q4_K_M`; the
work that one thread did, norms, rotation and SwiGLU, 9 to 11%.

*What was built* ([`src/zzdnmul.s`](../src/zzdnmul.s), and the attention in [`src/zzdense.s`](../src/zzdense.s)):

- **The weights go through `model_localize`** as those of the language model do: private memory, half of the
  rows on each memory node, the private forms of the kernels. It needed no change; what is not wanted is left
  out by the rule it has for stacks of experts.
- **Q5_0 and Q5_1 become Q8_0 rows.** No bit is lost, since `q - 16` fits a signed byte. Q5_1 has a second
  scale: `m + 16 d` of every block times the sum of the activation over that block is added behind the
  product. With it these rows get a quantized activation like all others, where they were multiplied with floats before.
- **Rows of Q8_0 that are no multiple of 256** get blocks of zeros behind them in the copy, and the vectors of the
  pass have zeros there; so the kernels for eight blocks take them. Rows that stay in the file are multiplied by
  `dn_kq8`, which adds in the same order: a result has the same bits wherever the weights lie.
- **The product of floats has a new definition,** one sum of eight places instead of an even and an odd one.
  The old one is that of `dot_f32`, made for a single pair of vectors. With three rows and three tokens at a time
  the second sum only costs registers: a tile with one sum is about 15% faster. The bits of a pass with float
  matrices are therefore not those of [D106](#d106); T-DENSE holds them to the definition as before.
- **Rows are opened once for all tokens of a batch,** in parts of 8 KB for up to 48 rows, about half of a
  core's second-level cache. A kernel per token opened them again and again.
- **Little memory.** With less than 1.5 times the copy (and the rows written on the way) the matrices stay in the file, as with
  `INFERASM_MEM=file`. There `dn_kq8` opens a Q5 row just before its product, in the form it has in memory; only the
  `m + 16 d` of Q5_1 are kept.
- **Keys and values are half floats,** in the cache and in the file-independent definition (T-DENSE rounds them too).
  The tokens of a batch, up to 16 at a time, share the opening of every block of cells.
- **Norms, rotation, additions, SwiGLU and the maximum in the softmax** run on all threads or on vectors.

*Measured* on the DL360p ([machines/dl360p.md](machines/dl360p.md)), the chat server's own times for a prompt of 983 or 987 tokens and 96 tokens of answer, the median of three requests behind a
first one that is not counted, with temperature 0; llama.cpp's server with the same file and thread count and one slot. Before every
run the machine was at least 93% idle, with the main service loaded beside it and its memory nearly full. One run was repeated:
the new build with Llama 3.2 1B as F16 and 12 threads gave 54 / 8.2 the first time.

| Tokens a second, prompt / answer | Threads | D113 | D115 | llama.cpp |
|---|---|---|---|---|
| Qwen3 0.6B, F16 | 12 | 109 / 28.2 | **263 / 37.9** | 223 / 21.3 |
| Qwen3 0.6B, F16 | 24 | 213 / 42.6 | **506 / 51.6** | 434 / 29.0 |
| Qwen2.5 0.5B, F16 | 12 | 151 / 32.7 | **353 / 49.0** | 322 / 34.0 |
| Qwen2.5 0.5B, F16 | 24 | 301 / 41.6 | **666 / 62.9** | 616 / 40.1 |
| Qwen2.5 0.5B, `Q4_K_M` | 12 | 172 / 29.4 | **395 / 106** | 200 / 46.0 |
| Qwen2.5 0.5B, `Q4_K_M` | 24 | 312 / 31.4 | **762 / 110** | 285 / 26.3 |
| Llama 3.2 1B, F16 | 12 | 55 / 17.3 | **136 / 23.5** | 142 / 16.5 |
| Llama 3.2 1B, F16 | 24 | 112 / 25.5 | **258 / 31.3** | 260 / 19.5 |
| Llama 3.2 1B, `Q4_K_M` | 12 | 110 / 59.4 | **163 / 72.1** | 153 / 31.8 |
| Llama 3.2 1B, `Q4_K_M` | 24 | 208 / 71.7 | **332 / 88.2** | 284 / 38.9 |
| Qwen3 0.6B, F16, a prompt of 5,739 tokens | 24 | 106 / 19.0 | **282 / 29.6** | 202 / 13.8 |

A prompt is read 1.5 to 2.5 times as fast as before, 2.7 times where it is long, and an answer written 1.2 to 3.6 times as fast. The largest factor
is that of the file with Q5 rows, which were opened to floats for every token.

**What does not follow.** Twice the threads write no answer twice as fast: with 24 an answer is 3 to 36% faster than with 12,
least with the smallest file, whose products are short beside the work of starting them on all threads. The start takes longer by the copy: 0.1 to 0.9 s, where it was below 0.1. And the F16 file of Llama 3.2 1B is
read no faster than by llama.cpp (258 beside 260 tokens a second): its rows of 8,192 floats are the plain work that both do alike.

*What the check with real files found.* The first comparison with llama.cpp gave nonsense for Llama 3.2 1B
as `Q4_K_M` while every model of T-DENSE passed. The activations are quantized once for all matrices that
read them, if their kernels want the same form, and the private Q6_K kernel of the AVX level wants other sums than those of Q4_K and Q5_K.
No model of the check had both in such a group. `qwen3-k` has now, and fails with the old rule.
A model written for a test has the mixtures its author thought of; the file of a real quantizer had this one.

**Verified:** T-DENSE holds the new pass to its definition on fifteen models, and two more, whose values overflow, to the same bits in every run: 145 runs of
the x86 engine and 81 of the port, 68 and 66 refusals, no failure; with the kernels of AVX2 under emulation too, matrices copied, in the file and as on one node.
The port gives the bits of the x86 engine (`A64_DENSE_BITS`, new). All 33 checks of `make check-nomodel` pass on the server, side by side, and the thirteen commands of `make check-a64`.
Against llama.cpp, through both chat servers: 32 prompts of three files are the same token for token; of the answers of
60 tokens the 16 of the F16 file are equal, and 11 of 16 of the two `Q4_K_M` files, where llama.cpp rounds activations otherwise.
The checks that need the language model did not run with this build, since the service has the memory: its pass is not
touched, and the code before the kernels lies where it was (T-PLACE).

**Review:** independent, twice. The first round (four reviewers, each finding checked by another reader) found one serious fault, "out of
memory" at the start on a machine with one memory node and AVX2, where nothing is copied; a softmax that passed a NaN on in the port
and not here; scales left by an earlier product that reached the padding; and a rule for the memory that did not count what is written on the way. All are fixed,
with models in T-DENSE for the ones that a model can show. A reviewer put 18 faults into copies of the source; the checks found all of them, 15 by T-DENSE and 3 by T-DNCHAT. The second round, on the
fixed state, ran about 240 random models with a type drawn for every matrix through AVX, AVX2 under emulation and the port, and
found no fault in the engine and one in the check: T-DENSE wrote the gate and its partner with one type, whatever the model asked for,
and so passed a build with a wrong correction for Q5_1. It takes the types now, and stops at a type that no matrix has.

**Not done.** Files with rows of more than 8,192 values are still refused (step 5). The AArch64 build does the
same operations and gives the same bits, and has neither the two memory nodes nor blocks of cells opened for
several tokens: nothing was timed there, for there is no such machine.

<a id="d116"></a>**D116 - A wrong guess keeps the prompt's batch (2026-12-29, on request: 125 tokens a second on the Ryzen 9 7950X).**
The service's own requests with [D114](#d114) came at 82 tokens a second where its orders had been replayed
at 150: its guess of the next answer was right seven times in ten, the guard of D114 (four right guesses in
five lately) held 137 of 199 answers back to a round of their own, and a wrong guess that was made cost 170 to
450 ms, the more the more tokens of the prompt stood in the batch that was run again. D114 had named the
cause under "Not done": a batch of more than 16 tokens has one state, its last.

*What such a batch does with the state* (`src/model.s`). A state set is 63 MB: for each of the 30 linear
blocks the conv window and the delta rule's state, and the PLE history. A batch of up to 16 tokens keeps
the state behind every token (17 sets). A larger one would write 63 MB a token, so its tokens read and write
the sets 0 and 1 in turn, which is right for the conv windows; the rows of the delta rule's state stay in the
first-level cache through a group of 9 tokens and pass through a set only between two groups; and the PLE
history is written once, for the last token, from the workspaces. So the state before the batch is gone after
the second token, and only the last one is whole.

*What was built* (`src/zzpart.s`, 164 lines; `fwd_batch` reaches it through one call in the place of its call
of `lay_solo`). In the batch that carries the drafts of a short answer, the state behind the prompt's last
token is kept as well, in set 2, by the layout alone:

- the prompt's last token writes set 2 and the first draft reads it: the conv windows go there by themselves;
- for the delta rule's job the tokens before the drafts end a sequence of their own (`tk_e`, which nothing
  else reads): a group of tokens ends there, its rows are written to the set its last token writes, and the
  drafts begin the next group, which reads them from there;
- the PLE history of that set is the columns of the nine positions before the drafts: those of the batch are
  in its workspaces after the pass, and with fewer than nine tokens of prompt in the batch the others are
  copied from the committed history when the batch is laid out, since the pass may write over that one.

Every token is computed as before, with the same instructions in the same order; what changed is where two
kinds of rows pass through memory. `fwd_part` then accepts the prompt's tokens: the sets 0 and 2 change
places, and the position, the two last tokens and the draft head's hidden state are those behind the prompt.
The indexer needs nothing: a draft writes the key of its position, as in every round. No instruction of
`src/model.s` moved (T-PLACE).

*What a wrong guess does now* (`src/zzwith.s`). The prompt's tokens are committed, and the tokens that are
known (the drafts that were right and the model's own token) are a batch of their own behind them, with the
rest of a kept answer that begins like that as its drafts: the pass a wrong guess costs in a round of
[D112](#d112) too, but with the first round saved. Nothing goes back to a checkpoint and no token of the
prompt is read twice. A last batch of up to 16 tokens keeps every state, so there the drafts that were right
are committed with the prompt. An answer that ends where the expected one goes on needs no further token.
So the guard is another. Whether the guess was right no longer decides, and the rule that the expected
answer must have followed the answers before it more than twice as often as any other is gone. What is left
to guard against is a server whose short answers are new every time: there no kept answer begins with the
model's token, the second batch has no drafts, and it is a pass that a round would not have cost. So such a
batch is made while the answers were kept ones, given before, two times in three lately (a quarter of the
way to 0 or 1 with every answer; `am_new` of `src/zzwhole.s` says whether the answer kept last was in the
table before).

*Measured* on the Ryzen 9 7950X ([machines/ryzen7950x.md](machines/ryzen7950x.md#the-fifth-time-2026-12-28-d116)),
the build of D114 and this one in turn, a server of its own each, in the order of the 199 answers the service
gave at 22:35, every prompt a new one, the answers the same in every run. The machine ran work of another
project meanwhile (load averages of 16 to 38), so single answers took seconds in both builds and the
middle of each kind of answer is what compares:

| The 199 answers | Build of D114 | This build |
|---|---|---|
| With the prompt, the guess right | 47: 40 ms | 126: 41 ms |
| One round, the guess right | 92: 94 ms | 13: 99 ms |
| The guess wrong | 60: 179 ms | 60: 131 ms |
| Every answer at the middle of its kind | 107 ms an answer, 82 tokens a second | 72 ms, 121 |

A pair before it, with the guard in its first form (guesses right one time in three), gave 84 and 132 tokens
a second the same way, the answer with its prompt at 34 ms and the wrong guess at 124. The second state costs
an answer that comes with its prompt nothing that is seen. Of the 139 answers whose guess is right, 126
come with their prompt where 47 did; the 13 that do not are the first five of a server and those whose last
batch has no room for the drafts. On a machine that does nothing else the order was not measured.

**Verified** with the build `d675bed31da72134`, on the Ryzen 9 7950X one check at a time unless said otherwise.

- *T-PART* (new, `make check-part`): a program of its own, the engine with one routine more (`pt_check`,
  assembled into `src/zzwith.s` with `PT_CHECK`). After every commit of a part of a prompt's last batch it
  goes back to the checkpoint before the batch, reads the same tokens in batches of their own, and compares
  the two states byte for byte: the state sets, the draft head's hidden state, the two last tokens, the raw
  indexer keys of the last 16 positions, the checksum of the pooled keys, and the position. The check sends
  requests whose guess is wrong and makes their prompts longer token by token: 20 such commits, with 3, 4 and
  8 tokens of prompt before 14 drafts (the history begins before the batch), with 9, 10, 18, 27, 28, 64 and
  100, in a batch of 128, and in batches of up to 16 tokens with drafts that were right. No difference. The
  engine itself then gets the same 76 requests: the answers of its `-s 0`, and request by request the drafts
  of that program, made and accepted (818 and 714). The oracle is the engine's batch without drafts, which
  T-BATCH ties to single passes.
- *T-STUB*, the group of D114 with a stub that keeps the state of a large batch as far as `pf_cut` says and
  spoils it when another part is asked for: the prompt not read again; the batch of the tokens that are
  known, with and without a kept answer for the rest; behind 3 and behind 7 tokens of prompt; an answer that
  ends where the expected one goes on, with and without a further batch; the same request once more without a
  pass; the guard open through wrong guesses and closed after answers that were never given. Of 18 faults put
  into `src/zzwith.s` it finds 18. The rest of T-STUB passes on the Ryzen but for the two counts of chunks
  in 1.5 s that D114 records (8 where 7 are allowed, on a machine that was busy), and on the development
  laptop likewise.
- *The checks that were there:* T-AGAIN (the twelve answers with longer prompts all come with their prompt now,
  the thirteenth is the guess that is wrong), T-TWO, T-DECIDE, T-ISA; T-SPEC for six of its seven prompts (77 comparisons, none wrong; for the seventh,
  the prompt beyond 2051 tokens, the run without drafts that the others are compared with did not end within
  the check's 600 s on the machine as it was then); T-BATCH but for its last run
  (batches of 1, 5, 16, 48, 64 and 36, and 100: the same logits; the run with the lookup tables copied was
  ended, see the record of the machine); `make -k check-nomodel` but for T-MACHO and T-DNCHAT (no
  `llvm-objdump` and no jinja2 there) and the two counts of T-STUB, with T-PLACE on the list as it was under
  GNU ld 2.46, and under 2.47 on the laptop, T-WHOLE, T-MAKE (which knows `check-part`) and T-VERSION.
- *The measurements:* in the four runs of the 199 answers, 60 of them wrong guesses each, the answers of the
  build of D114 and of this one were the same.

Not run: T-SRV (the machine was in its swap by then, and the check was not begun again), the checks against llama.cpp (T-TOK, T-FWD), T-CHAT and T-DNCHAT (no jinja2 there), T-CTX,
the AArch64 port, and anything on the DL360p. The first form of this step (`36d72b51af0217b3`, before the
review) had passed T-PART, T-AGAIN and T-TWO there.

*Published on other sources.* While these checks ran, [D115](#d115) went into `main` (the second forward pass:
`src/zzdense.s`, the new `src/zzdnmul.s`, and lines of `src/zzchat.s`, `src/zzblk.s` and `src/zenv.s`). No file
of this step is among them and the two merged without a conflict in the sources. The build that is published is
`da14184d4b57701c`; of it T-PLACE, T-WHOLE, T-VERSION, T-ABS and the group of T-STUB for this step pass on the
development laptop, and T-PART on the Ryzen 9 7950X (2026-12-29, 01:23 to 01:27: the same 20 commits, no
difference, the engine's answers and drafts as before). Its other checks with the model ran there later in
that night, each begun when the load average was below 8 and the service idle, one at a time; other work
came back on the machine during each of them. T-AGAIN passes (03:04 to 03:11: with every draft option the
answers of `-s 0`, the twelve answers with longer prompts with their prompt). T-SPEC passes for all seven
prompts this time (03:25 to 04:04: 95 comparisons, none wrong). T-SRV passes but for the two checks of the
idle server, which fail on that machine with every build (04:30 to 04:50: 118 checks pass; `/health` answers
in 0.14 s while a prompt is processed). A run of T-SRV before it (04:07 to 04:28) had that check wrong as
well, 20.68 s where 5 are allowed: in those minutes the same server took 14.3 s for a prompt of 28 tokens,
126 s for a prompt of 3,932 tokens of which it had 3,906, and 112 s for the request that takes 24 s, so what
was slow was the machine, and the second run shows it. The order of the 199 answers was run a third time
between them (03:13 to 03:24, the load average 7 when it began and 20 when it ended): at the middle of each
kind of answer 133.4 tokens a second where the build of D114 has 82.7, a wrong guess in 125.5 ms where it
takes 181, 126 answers with their prompt where 47 are, the answers the same
([machines/ryzen7950x.md](machines/ryzen7950x.md#the-fifth-time-2026-12-28-d116)).

*Installed in the service on 2026-12-29*, when the user had said so for the time the checks had passed
(04:51, the way its start script says, the container healthy within 40 s; the binary that was checked, byte
for byte; the build of D114 is kept beside it and the service's log until then is saved, since the container
takes it along).

**Review** by a second reader that had not seen the work, of the first form of this step. It read every
reader of the layout in `src/model.s` against the change, ran the layout of all 1,792 pairs of prompt tokens
and drafts through a model of its own of the sets, the groups, the windows and the history, and found no
fault in the engine part or in the loop of `pf_feed`. What it found is corrected: T-STUB no longer showed
that the guard closes (it does now, and a guard that never closes is one of the faults it finds); `pt_check`
left out a first batch in which the model chose the end, and compared the position only after it had read
the tokens again (it compares the position `fwd_part` left, for every first batch); the answers of T-PART's
program say nothing of the state `fwd_part` left, since it goes on from the second reading (the engine itself
gets the same requests now, with `-s 3` and `-s 0`); one of T-PART's needs could be met without a draft that
was right; the commit of a part counted as time of the prompt; and comments in `src/model.s`, `src/zzpart.s`
and `src/zzname.s` that the change had made untrue. Left as they are: the K and V caches are not compared by
`pt_check` (they are written at their positions by the same pass in both readings); T-PART has no answer
that ends where the expected one goes on (two JSON objects are never one the beginning of the other), which
only T-STUB has; and the program of T-PART names the engine's build, its sources being the same. A second
reader then read the corrections and the guard in its second form (kept answers, not right guesses), which
was written after the first review, and found no fault in the code. What it found is corrected in the
checks: T-PART did not show that the engine itself commits the parts (its drafts are compared with those
of the program with the comparison now, request by request), and a wait of T-STUB could end before the
batches it then looks at had been written. Left as they are: `am_find` still writes `am_place` and
`am_other`, which nothing reads since this step; a request that passes the conditions and writes no answer
counts as an answer that was not a kept one; and the program of T-PART ends when a client leaves while it
reads a prompt the second time.

**Not done.** The order is not measured on a machine that does nothing else. Which answer
is expected is as in D112: on the four orders of the service's answers that are saved, no rule that counts
what followed what guesses better than it by more than one answer in a hundred (the answer before, the
most frequent one, counts smoothed toward the frequencies: 77 to 78 in a hundred where it has 77, 83 to 84
where it has 83), so the wrong guesses that are left are the answers themselves.

<a id="d117"></a>**D117 - The rest of the AArch64 port, made from `src/` by a program (2026-12-28, on request).**

The port had the products, the tokenizer and the pass of the small models, written by hand. Open were the
forward pass of Qwen4-35B-A3B, generation, the server and the private forms of the weights
([arm64.md](arm64.md#milestones), A4 (b), A6, A7, A8): 27 files of `src/` with those of the small models, 25,400 instructions, and every
later change of them a second time.

**Decision.** These files are not written again: `tools/a64/port.py` makes them from `src/`. It
reads the sources as the assembler does, follows registers, flags and the stack through the whole
program, and writes the AArch64 instructions that do the same. The passages with no counterpart are
written by hand under the lines they stand for, and the program stops when those lines change
([arm64.md](arm64.md#the-files-made-by-toolsa64portpy)). What it writes is in the repository and is
assembled as it is; T-PORT fails when `src/` has gone on without it. The files written by hand before stay,
because they are the ones where the two processors need another program: the thread pool, the integer
kernels, the vector functions.

**Why not by hand.** The rule of the port is that a routine does what its original does, in its order, with its
bits. That is a rule a program can keep, and 25,400 instructions are what people get wrong: the difference
between the two processors that costs a day is a flag, an upper half of a register or a byte of the stack
that somebody reads far below. The program asks that question for every instruction. **Why not an
emulator in the binary or a compiler from a third language:** the first is slower and hides the
memory order, the second gives up the one source of this project.

**What it costs.** A made file is longer than one written by hand would be and uses the registers of x86-64,
sixteen of thirty-one. Its kernels are few: what is hot is in the files by hand.

**Private forms (A4 (b)).** Rearranged Q8_0 rows and the rows of `-q` are those of `src/`, with kernels for
`sdot`. K rows are copied in the form of the file: `a64/qdotf.s` unpacks a block once for all
activations. The interleaved form of `src/` exists because AVX has no wide integers; whether another
form would be faster on an ARM processor needs one to be measured.

**Two later steps of `src/`.** While this one was checked, [D120](#d120) (decisions with the small models) and
[D123](#d123) (the architecture `qwen35`) were finished. The first came over by running the program, with no line by hand.
For the second it learned two forms of instructions and a label in front of a repeated passage, and the tokenizer
`qwen35` was added to `a64/tok.s` by hand. So what D123 says of the port, that it refuses such a model, no longer
holds: `DN_HYBRID` is set in it as in `src/`, and T-DENSE and T-TOKFILE ask both builds for the same.

**What was found on the way.**

- The time stamp counter of the server runs at 2.7 GHz, and the first costs of a draft (`ct_prior` of
  `src/gen.s`) are written in it. The counter of ARM machines runs at 25 MHz to 1 GHz. Read as it is, the first
  times measured would have pulled some of the costs down by a hundred and left the others, and
  `-s code` would have drafted by that. No comparison of outputs shows it, because a draft never changes the
  text. The port scales its counter to that unit.
- The driver of T-KEEP pushed a return address and jumped; it calls now, which is
  the same on x86-64 and can be translated.
- A page of an ARM kernel may have 16 or 64 KB. The ranges that the kept conversations give back and that
  T-WAKE's part asks for were cut to 4,096 bytes; a kernel with larger pages refuses such a
  range or takes more than was meant. `a64/page.s` fits them to the size that the system names: inward
  for what is given back, outward for what is asked for.
- The flag of `src/zzwake.s` that says a helper is at work is an ordinary load and store, which
  x86-64 keeps in order. The port reads it with `ldar` and writes it with `stlr`.
- T-LOSSY compared the rows of `-q` with the Q8_0 weights they were made from, within a width that a wrong scale
  of a block passes. It computes the stored form itself now, to a millionth.

**Verified** (2026-12-28 and 29, on the development server under `qemu-aarch64-static`; the lists are in
[arm64.md](arm64.md#what-has-been-checked)). Passed: `make check-a64` as a whole on the sources of this step, and
`make check-nomodel` of the x86 engine on the same tree; T-WAKE, which the server's file system does not allow, on another machine.
With Qwen4-35B-A3B: `fwd`, `gen` and twelve requests to a server as the x86 engine answers them, T-FWD, T-TOK, T-BATCH, T-CHAT
and T-AGAIN. With Llama 3.2 3B and with Karar-4B: the same commands and fourteen requests each. With Qwen3.5-2B: the commands.
On an ARM processor (two Neoverse-N1 cores, 2026-12-29): `make check-a64` as a whole, the port built there and byte for byte the
file of the cross build, and T-POOL 1,200 times.
**Not finished:** T-SPEC, T-SRV, T-PART and T-ISA with Qwen4-35B-A3B on the port, and T-DECIDE and T-TWO with the final build (an earlier
one had passed them). They need days under emulation. T-SPEC was ended in the seventh of eleven runs, without a result; T-SRV after
37 cases, all passed. By the owner's decision of 2026-12-29 the port is checked on the ARM machine only, which cannot hold this
model, and its checks without a model took the place of T-SPEC as the condition of this step. So drafts with the large model are compared with the x86 engine
in the runs of `gen` and by T-AGAIN, not by T-SPEC. *Added 2026-12-30:* the ARM machine does run this model, from its disk and with its
service stopped; T-ISA, `fwd`, `gen` and fourteen requests to a server passed there ([arm64.md](arm64.md#the-large-model-from-the-disk)).
*Added 2026-12-31:* so did T-TWO, T-DECIDE and T-PART, with the build of ecdf3b1
([arm64.md](arm64.md#the-night-to-2026-12-31)). T-SPEC and T-SRV are open ([plan.md](plan.md#needs-an-arm-machine)).
*Added 2027-01-01:* T-SPEC passed there, 77 runs and 75 cases, in 19 hours with the service stopped
([arm64.md](arm64.md#t-spec-on-the-arm-machine)). T-SRV in its mode `--other`, with Qwen3.5-2B and -9B: 116 and 117 of 119 cases passed, and the
requests of those that failed get the same answers from the x86 build ([arm64.md](arm64.md#t-srv-with-other-models)). What only the
server of the large model has passed there the same day with short texts, five cases of five ([arm64.md](arm64.md#t-srv-short-texts)).

*A model for a small ARM machine.* Llama 3.2 3B Instruct as `Q4_K_M` (2.0 GB) was run on both builds, and, since it had not
been run before, on the x86-64 build against llama.cpp by the rule of [D110](#d110) (`tests/dense_ref.py`): 39 of 39 texts
have the same tokens; the logits of 197 tokens have a cosine of 0.99637 at least and 0.99878 in the mean; the most likely
token is the same at 196 of them; the mean of 1 - cosine to the logits of the same weights as floats is 0.001006 for
inferasm and 0.001007 for llama.cpp; and the 48 tokens after each of five beginnings are the same. Four longer texts beside that rule
(1,541 tokens, a relative distance of 0.043 in the middle, the same most likely token at 1,496) have one token that
stands out, the 427th of the first: the cosine of the two programs is 0.76 there. Against the weights as floats 1 - cosine is 0.42 for inferasm and
0.13 for llama.cpp, so both leave them at that token. Over the 480 tokens of that text the means are 0.001414 and
0.000798, more than the 1.25 times that the rule allows its own texts, and without that one token 0.000538 and 0.000536.

**Not known** when this was published: the speed, and a model on an ARM processor; both were tried later that day
([arm64.md](arm64.md#models-on-an-arm-processor)). The emulator keeps the order of stores of the processor it runs on, so
a missing barrier is seen by none of the emulated checks; T-POOL on the ARM machine is the one that can show it, on two cores.

**Review.** Three independent ones. The first compared the translator with the processor on 9,587 pairs of
instructions and read 17,205 instructions of the made files; the second put faults into copies and looked for the check
that sees them; the third read what the first two had changed. None showed a wrong result of the port. Their
findings are put right: the page size, the order of the flag above, four forms that the translator would have written
wrongly for code that `src/` does not have, and checks that asked for less than they said: T-LOSSY, the
logarithms in T-STUB, the identity of the port in T-VERSION, and `check-a64` itself, which T-MAKE now
holds to the list of `check-nomodel`, to the port in every line and to every recorded checksum. A fourth, narrow one
read what putting this step on [D116](#d116) had changed. It found no fault in the code; five findings about the rules of
the build and the test of T-PART are put right, and the two cases it had made fail were made again and are seen now.
Two of 1,178 comparisons of T-DNCHAT failed once on the loaded server: the test read the server's log before the line it looks for
was written. It waits for the line now. Three limits of time that a busy machine can pass, also under the emulator, are put right:
those of T-KEEP and of the client of T-DNCHAT follow `CHECK_SLOW`, which `check-a64` gives them, and the names T-STUB takes for five
seconds begin when their files are there.

**Left.** `a64/dense.s`, the pass of the small models by hand, is still in the repository and not part of the program:
`a64/zzdense.s` and `a64/zzdnmul.s` have taken its place.

<a id="d118"></a>**D118 - Rows of more than 8,192 values (2026-12-28, on request).**
Step 5 of [Other models](plan.md#other-models). `blas.s` has room for the quantized activations of a batch in
slots of 8,192 values, eight for each of 128 tokens, and refuses a longer row. The widest vector of the language model
has 4,096. The feed-forward part of Qwen2.5 1.5B has 8,960, that of Qwen3 4B 9,728, that of the 8B models of Llama 14,336.

*What was built.* A vector of the second pass takes as many slots as it needs, up to four, so 32,768 values, in every architecture.
[D123](#d123), written at the same time, needed the same for the feed-forward part of `qwen35` and came to `main` first: `dn_begin` is
its code. It left the limit of the other architectures until somebody checks a file that needs more, which is this step.
Nothing in `blas.s` changed, whose place is measured ([D90](#d90)): `mv_begin` is shown a row of 1 to 256 values with
the same remainder of 256, by which it picks the kernel, and the true length and the true bytes of a row are then written
over what it derived. A slot is only a number for `mv_act` and `mv_pair`, and the kernels take the length
from memory: none of them has a limit of its own.

*Measured in one point only:* the products of the shorter rows are the same instructions with the same sizes.

**Verified:** T-DENSE has five models with rows of 14,336 to 32,768 values, in K, Q8_0, Q5 and float matrices, beside the nine of D123: 255 runs, no logit further from NumPy's than rounding explains, and 97 files and command lines refused, and the same bits
with the kernels of AVX2 under emulation. All checks of `make check-nomodel` pass on the server, also through the macOS layer.

Against llama.cpp with files of `Q4_K_M`: the tokens of 70 texts (49,688) are the same for both models, and the logits of the 1,541 tokens of four texts are near:

| | Relative distance, median | 99% | Largest | Same largest logit |
|---|---|---|---|---|
| Qwen2.5 1.5B | 5.5e-2 | 7.9e-2 | 1.1e-1 | 1,468 |
| Qwen3 4B | 4.2e-2 | 1.7e-1 | 4.6e-1 | 1,504 |

The farthest token of Qwen3 4B and the next two lie in one text, a piece of Markdown with tables, the only one looked at token by token. At two of the
three llama.cpp lies as far from itself, 0.35 and 0.50, when its cache holds floats of 32 bits in the place of 16; at the third 0.10, where the engine is at
0.37. The largest logit is the same at all three.

On the port, translated from this source, the 28 checks of `make check-a64` pass under emulation on the server. T-KEEP needed a longer limit of time there than
the test allows, on a server busy with other work; nothing else in it was changed.

**Review:** independent, with a second reader for each finding. No fault in the x86-64 engine; three findings, all taken:
T-DENSE had no wide row in a full batch, so that a table of sums left at its old size passed every model and stopped the
program with 128 tokens (`wider-q51` has 100 tokens now); a comment still named the old limit; and the port that was written by
hand accepted the new widths without computing them. The last one no longer applies: since [D117](#d117) the port's
pass is translated from this source.

**Not done.** No file wider than 32,768 values is known to me. The 8B models have not been run: only their widths, in T-DENSE.

<a id="d119"></a>**D119 - More architectures, and models with experts (2026-12-29, on request).**
Step 6 of [Other models](plan.md#other-models). The pass knew `llama`, `qwen2` and `qwen3`. It knows five more now: `smollm3`, `granite`, and with
experts `granitemoe`, `qwen2moe` and `qwen3moe`; and `llama` with experts, the form of Mixtral.

*Which ones, and why these.* The rule was: what the table in [`dense.inc`](../src/dense.inc) can say with a flag, a key or an optional
tensor, and nothing that needs another form of block. SmolLM3 is Llama without rotation in every fourth block. Granite is Llama with four
numbers of the file as factors. The ones with experts share all but the feed-forward half. Left out for that reason: `gemma3` and `olmo2` (norms behind
the halves of a block), `phi3` (one matrix for q, k and v), `deepseek2` (compressed keys), everything with a sliding window.

*What was built.*

- **Flags that a key or a tensor can ask for.** A scale in a `llama` file or a router in a dense one is refused by name, as an unknown
  key is: a number that is passed over in silence gives a model that is wrong and still talks.
- **Experts** ([`src/zzdnmoe.s`](../src/zzdnmoe.s), new; [how](architecture.md#experts-in-the-second-pass)). The items of a batch, an expert
  of a token each, are sorted by expert, and every matrix is one product over all of them. So all threads share the work also
  where one expert has most of the tokens, and an expert's rows are read once for all its tokens. Up to 256 experts, 8 of them for a token.
- **What the experts give is added in the order of their rank,** not in the order in which they were computed: a result has the same bits
  for every size of a batch. Of equal scores the expert with the lower number comes first.
- **Two tokenizers,** `smaug-bpe` (SmolLM3) and `refact` (Granite). The first differs from `llama-bpe` in the
  treatment of a piece that is a token itself. The second cuts the text at every digit first and then uses the expression of GPT-2.
- **A vocabulary may lack the bytes that no character of Unicode has** (C0, C1, F1, F5 to FF; F1 begins only characters of planes that are
  empty). Granite's lacks fourteen of the 256, and the check of every byte refused the file. A text that is no UTF-8 and has one of
  them loses it, where llama.cpp puts U+FFFD.

*What the real files found.* Two faults that the written tests had passed. The check of the bytes, above. And with Granite 11 of 70 texts had other
tokens: `'s`, `'t`, `'m` and `'d` were not kept together. GNU as does not replace a macro argument inside quotes, so that
`cmp al, '\c'` compared with the letter c. The vocabulary of the test had no merges for contractions, and without them both ways of cutting give the same
tokens. It has them now, for every kind of tokenizer.

*Against llama.cpp,* files of `Q4_K_M`, the tokens of 70 texts and the logits of the tokens of four:

| | Tokens that differ | Logits: relative distance, median | 99% | Largest | Same largest logit |
|---|---|---|---|---|---|
| SmolLM3 3B | 0 of 48,916 | 5.5e-2 | 1.0e-1 | 2.7e-1 | 1,464 of 1,541 |
| Granite 3.1 2B | 0 of 50,281 | 5.5e-2 | 9.9e-2 | 3.7e-1 | 1,490 of 1,549 |
| Granite 3.1 1B-A400M (32 experts, 8 for a token) | 0 of 50,281 | 7.0e-2 | 1.3e-1 | 1.8e-1 | 1,444 of 1,549 |
| A mixture of four Qwen3 0.6B (2 for a token) | 0 of 49,659 | 6.2e-2 | 1.1e-1 | 1.8e-1 | 1,444 of 1,541 |

The distances are those of the dense files ([D118](#d118)): llama.cpp rounds activations otherwise.

*Speed:* not timed. The server was busy with other work when this step was finished, and a number taken beside that work would say nothing. SmolLM3 and Granite 3.1 2B
run the pass whose speeds [D115](#d115) gives for other models; a model with experts has no time yet.

**Verified:** T-DENSE has fourteen models more, thirty-six in all beside the nine of [D123](#d123): 381 runs, no logit further from NumPy's than rounding explains, and 124 files and command lines refused, and the same bits with the kernels of AVX2 under emulation
for all that this step and the one before added. T-DNCHAT and T-DNDECIDE have two models with experts, `qwen3moe` and `qwen2moe`. T-TOKFILE reads every text with six kinds of tokenizer, that of D123 among them, and refuses eight vocabularies with a byte left out. All 36 checks of `make check-nomodel`
pass on the server, side by side. So do the 28 of `make check-a64` on the port, under emulation. Three of them had run out of time
on the busy server; they pass with the limits of time that [D117](#d117) gives them.

**Review:** independent, twice, with a second reader for each finding. The first round found two faults: a vector shorter than the one before left old values
behind its end, and where those were infinite a token's result became no number and reached others (found by reading; a model whose shared expert
overflows shows it now, and failed with either half of the correction taken out); and a file with the full 4,096 tensors and no
output matrix wrote past the table. The second round read the tokenizers and the corrections. In the engine it found nothing: 648 random texts of up to 125 KB, 2.2 million
tokens, are the same as llama.cpp's with both real vocabularies, and 26 more models with experts, 18 of them with values that overflow, gave the same bits in every
setting. It found two constants missing in the port, a sentence that claimed too much of llama.cpp, and that T-TOKFILE passed five of 23 faults in
the cutting of texts and two in the check of the bytes. It has merges across the places of the cuts now and finds all 23.

**Not done.** The chat server refuses the files of SmolLM3 and Granite, whose chat templates have forms of their own; `gen` and `fwd` take them. Files
of Mixtral have a tokenizer of the SPM kind, so `fwd` alone takes them, with ids; none was run. An expert whose width is no multiple of 8 is refused, and so is a shared
expert in a `granitemoe` file. `qwen2moe` was checked only with small models that the test writes, in the engine's definition and in llama.cpp.

<a id="d120"></a>**D120 - Decisions with the small models, and more of the embeddings interface (2026-12-29, on request: develop the engines for decisions and embeddings).**
Two things were open since [D108](#d108) and [D109](#d109): `POST /v1/systemone` answered 404 with a model of
`llama`, `qwen2` or `qwen3`, and the embedding server refused `dimensions` and lists of token ids and began every text
from an empty context. (D122 to D119 are the numbers of work that was under way elsewhere when this was written.)

**Decisions** (`src/zzchat.s`, `src/zzsys.s`).

- *The questions, the arithmetic and the answer are those of D108*, the same code. What differs is the prompt and
  the place that is kept. The two texts of the prompt (`sy_ask`, `sy_about`, cut out of `sy_render`) are the same
  for every model; `dnc_prompt` puts them where the template of the file puts a system and a user message, with
  the reasoning closed. A prompt of one fixed form, that of D108, would have been wrong for Llama 3 and
  for the templates that trim or close differently.
- *The question stays in the place it ran in.* The big model keeps a checkpoint, since its state cannot go
  back; here the caches are cells by position, and to go back is to lower a number (`dnc_keep`).
- *Which place gives way.* The first form took the place used the longest time ago, as a conversation does: one request with
  four questions then cost four conversations their place (found in review). A place now remembers that
  a decision used it, and the next question takes a free one or such a one first. So a request with many questions costs
  one conversation at the most, and that only when all places hold one; a new conversation still takes the oldest
  place, whatever it holds. No place is set aside: with more
  questions in turn than places are left for them, each is read again.
- *The command* `decide` is the same path without a server (`dnc_decide`).

**Embeddings** (`src/zzdense.s`).

- *`dimensions`*: the first values of the vector, scaled to the length 1 again, in both encodings. The engine cannot
  see whether a model was trained for it; any whole number up to the width is taken.
- *Token ids*: taken as they are, without the end token. A caller who tokenizes knows what they want at
  the end, and an engine that added a token could not be asked for the vector of a list as it stands.
- *The shared beginning* of two texts one after the other is not read again. The bits stay, because a token's
  vector does not depend on how the tokens are divided into batches, which T-DENSE already asks for. For the four
  queries of `tests/embed_ref.py`'s kind, with the instruction of the model's card, 55 of 103 tokens were not read.
- *A long name.* The room for the end of an answer was a fixed 4,096 bytes, and a `general.name` of more could be
  written past the buffer. A name beyond 65,536 bytes counts as none now, in every route that writes it, and the
  room holds one of that length.

**Checked** on the DL360p on 2026-12-29, beside its service and other work, at the lowest priority. T-DNDECIDE is new: 16 template forms
against jinja2 and the definition in NumPy, 1,366 checks. T-EMBED has 198. Nine faults put in one at a time (a question
that takes a conversation's place, a fixed part that is not kept, a mark of a turn as the token before the text, no
limit for the name, a whole text taken from the caches, a wrong count of remembered tokens, no check of an id, a list computed to its end
for a client that has left, a place chosen without looking at its age) are all found. All of `make check-nomodel` passes but for T-WAKE, which cannot run on that file system. After that run
the sources changed in a comment and in 112 bytes of padding of the read-only data (`src/zzchat.s`: with GNU ld 2.47 T-PLACE had
found `.data` 8 bytes off, with the 2.46 of that machine not; 16 bytes suit both), and T-PLACE, T-VERSION, T-ABS, T-ARGS, T-STUB,
T-DENSE, T-DNGEN, T-DNCHAT, T-EMBED and T-DNDECIDE ran again. With real files:
Qwen3-Embedding-0.6B (Q8_0) gives the vectors of the command, all values the same, for texts behind each other and for ids;
Qwen3 0.6B (Q8_0) gives the same answers through the server, the second time from the kept part, and through the command.
T-DECIDE passes with the language model (Qwen4-35B-A3B, 8 cores and the matrices in the mapped file, 29 minutes): its prompts are,
token for token, those of before `sy_render` was cut in two, and the server gives the command's answers. It ran before the change
of the comment and the padding.

**How good the answers are** is a matter of the model, and small ones are poor at it. On the 48 messages and 32 pairs of
`data/decide-invented.json` (Turkish) Qwen3 0.6B is at chance (24 of 48, always yes; the margin puts 205 of 576 pairs in the
right order), and Qwen3 1.7B says no to every message but ranks them (506 of 576), so that a threshold has 39 of 48 right where the language
model has 47 ([usage.md](usage.md#decisions) has the table). That the first is the model and not the engine: the chat route, asked with the same two texts
at temperature 0, writes the symbol the decision chose for 40 of 40 messages, and the files' logits were compared with llama.cpp in [D110](#d110) (the 0.6B).

**Review** by a reader who had not seen the work, then a second one for the corrections. The first found no wrong answer and no
write past a buffer that a request could cause. Corrected: the places (above); the name in `/v1/models` and in the chat
server, where the first form of the limit did not reach; the count of shared tokens on stderr, which was that of a
request's first question for all of them; and the search for where the text begins, which took a token before every text for
a turn if it was the same mark. Left as it is: a number such as 1e-400 is 0 as a token id, since the reader of numbers
gives a double. The second found no fault in the code, and two checks that did not show what they said (a client that leaves
in the middle of a list, which had been answered by then; which of several questions gives way): both do now.

**Not done.** The other checks of `make check` with the language model (T-FWD, T-SPEC, T-SRV and the rest) were not run: the machine
had neither the memory nor the time free beside its service. Of that model's path only `src/zzsys.s` changed. Times: the machine was too busy for any. The models trained for decisions (Karar-4B and its kind) are
of the architecture `qwen35`, which has linear attention in three of four blocks: a pass of its own ([plan.md](plan.md#decisions-from-the-probabilities-of-the-options)).
T-DECIDE's three requests were not run against llama.cpp with a small model; T-DNDECIDE's definition is this project's own.
The AArch64 port is not changed.

<a id="d121"></a>**D121 - The development server serves and checks Heretic v3 in 8 bits (2026-12-29, on request).**
The service of the development server changed from Mako Pro to `Qwen4-35B-A3B-Uncensored-Heretic-v3` in the
quantization UD-Q8_K_XL, and `make check` there from the first version of that model in UD-Q4_K_XL to the same files.
The user chose the version, the quantization, that both change, and the form in which the checks load it. The files, the unit
and the way back are in [the machine's record](machines/dl360p.md#the-served-model-from-2026-12-29-to-2026-12-30).

**Converted first.** 316 BF16 matrices of the file became Q8_0 with `tools/q8_convert.py` ([D95](#d95)), for the integer
kernels; the largest relative error is 1.09%. The files as published are kept. What this costs in the answers and gives in speed
was not measured with this model.

**The experts stay in the file for the checks.** The service holds 38 GB in private memory after its
start, and up to about 68 GB with its kept conversations ([machines/dl360p.md](machines/dl360p.md)). A check that copies
the model too does not fit beside it: the kernel ended the service four times between 02:58 and 03:23, during such a run. So
`deploy/dl360p/local.mk` sets `INFERASM_MEM=file` for the targets that load the model. Not taken: the smaller first version
as the model of the checks (they would say nothing of the files that are served), and the copied form with the service stopped
for every run. The price is that the copied form, which the service uses, is checked with the model on that machine no more.
It was once, on this day and with these files, before the setting: T-CHAT, T-FWD against llama.cpp, T-BATCH and T-TWO passed.

**T-ISA took a difference that is none for a fault.** It asked for the same bytes of logits from the copied form and from the
experts in the file. This is the first model here whose stacks of experts are Q8_0, and those two forms add the products of a Q8_0
stack in another order, which the part of T-ISA without a model already allowed for. One product differs by 4e-7 at most
(blk.3.ffn_up_exps, 512 rows, values to 2.07; an attention matrix does not differ); over 48 tokens the logits differ by up to 3, with
the same most likely token at all 48. That the choice of the experts is what enlarges it was concluded from the design and not
measured. Neither form is nearer to llama.cpp: over the five tokens of the reference the largest difference of a logit is 0.13 to
1.36 for the copy and 0.14 to 1.39 for the file. Such a model is now compared as [testing.md](testing.md) says at T-ISA.

**Checked** on the development server on 2026-12-29 (load average 70 to 120 from other work), with these files, the experts left in the
file, and the engine of the commit before [D120](#d120): this change touches nothing under `src/`.

- *Passed*: T-ISA, T-CHAT, T-FWD against llama.cpp, T-BATCH (also with `-P`), T-TWO, T-AGAIN and T-PART; and the checks without the model, those also on the
  tree with [D120](#d120), but for T-STUB there (below).
- *T-SPEC*: every run of the first six prompts and two of the long one, then the test's limit of 600 seconds for a run. The limit is 1,800 now.
- *T-SRV*: 41 cases passed and one failed, then the client's limit of 300 seconds ended the test twice, at prompts the server read to their end in 316 and
  304 seconds (3.5 and 7.9 tokens a second). **The cases behind it did not run with this model**: the prompt cache, two requests at a time, the
  malformed requests, the return after a restart.

**`make check` had not passed as a whole with these files when this was published**, on the owner's word not to wait. T-DECIDE, the rest of
T-SPEC, T-SRV from its start, and T-STUB as corrected were still to run; what they give is added here.

- *Later the same day, passed*: T-DECIDE, with the engine named above; and on the tree of this change with [D123](#d123) T-STUB as corrected,
  T-MAKE, and T-ISA, which does not run the model on that machine.
- *T-SRV from its start*: stopped by hand after 4 hours and 25 minutes, without a result. It had read about 23,000 of some 70,000 tokens of
  prompts, the last 8,413 of them in 5,800 seconds (1.5 tokens a second, near the client's limit of 7,200), and held 9 GB of private memory
  while the machine had less than 8 GB left for the service and all else.
- *T-SRV, passed* in the night to 2026-12-30: 125 cases, none failed, in 6 hours and 26 minutes, with a load average of 92 and 125 at the two times it was
  looked at. It was run by another session's `make check` on the same machine with these files and the tests of this change. Its engine was not that of `main`: it had a
  change to where the threads run (`src/thread.s`, `src/zenv.s` and a new `src/zzroam.s`), and is otherwise the source T-STUB passed with above.
- *T-SPEC in that same run*: the first six prompts passed again; the first run of the long one, without drafts, passed the limit of 1,800 seconds.
- *T-SPEC's long prompt, passed* on 2026-12-30, on its own in 5 hours and 28 minutes with four hours allowed for a run: with every option the tokens and
  the state of plain decoding, 44 of 56 to 62 of 78 drafts accepted. The engine was the one T-STUB passed with above, not the `main` of that day.
- *So every check of `make check` that loads the model has passed with these files*, in several runs and with the engines named here. One run of `make check` as a whole has not: on
  this machine, as loaded as it was, the long prompt does not keep to the 1,800 seconds.

**The tests assumed a speed and a model.** The case of T-SRV that failed asked for a stop at `five` where this model writes `Five`; it
takes the word as the model writes it now. T-SRV's bounds on how soon the server answers beside a prompt (5 and 8 seconds) were in truth bounds on a batch,
which takes about 37 seconds at 3.5 tokens a second: they are twice the time of a batch now, measured in the test, and never less than before. T-STUB
counted at most 7 chunks for a wait of 1.5 seconds and the start of a client; the bound comes from the time that passed. With that it passed three times
on the laptop, still finds a server that sends every 150 or 170 ms, and on the development server passed once and failed once, on gaps between chunks at a load of 115;
that the load was the cause is presumed.

*T-STUB, 2026-12-31.* That bound no longer failed for a late thread, but it still counted when the thread woke, and a late one let a wrong server pass: with
300 ms in the place of 200 the whole of T-STUB passed. Each chunk is judged by its own time now: none before its time since the request, and the fifth, which comes soon
after 1 s, within 1.4 s. The gap between two chunks has no lower bound any more, since a chunk that is read late shortens the next one, and an upper one of 0.58 s in the
place of 0.45 (two chunks missing are 0.6). Found with the group alone: 100, 150, 300 and 400 ms and no chunks at all; with a thread that wakes 1.1 s late: 300 and 400 ms; in the whole of T-STUB: 150 and
300 ms. Two other checks failed now and then in whole runs, one for the lines of a decision on stderr and one for the passes of a longer answer (`prompt_cuts`): they read what
the program had written before the thread that collects it had all of it. They wait for it now. With 4 ms of delay for each line in that thread both fail as they were
and pass as they are. The whole of T-STUB passed ten times in a row on the development laptop, about 34 s each, with a second group or whole run beside some of them, and once with the
objects of `inferasm-macemu`.

**Review** by two readers who had not seen the work, before the changes to T-SRV, which nobody else has read. The first found that T-ISA as first changed
compared a run with itself on this machine; the second found no serious fault. No speed was measured.

<a id="d122"></a>**D122 - One pass for two answers (2026-12-29, on request: 125 tokens a second on the Ryzen 9 7950X).** With
[D116](#d116) the order of the service's 199 answers is written at 106 to 123 tokens a second by the sum of the
server's lines (five runs, below), not at the 121 to 133 that the middle of each kind of answer gives. Half
of that time belonged to the 60 answers whose guess was wrong: 126 ms each, of which about 90 are the pass
behind the prompt. The two answers of that service are `{"karar": "istek değil"}` (9 tokens) and
`{"karar": "istek"}` (8 tokens): the same seven tokens, then ` değil` and `"}`, or `"}` alone.

*What was built* (`src/zzwith.s`, and `am_wide` in `src/zzwhole.s`).

- *No pass behind an answer that has ended.* In 32 of the 60 the model had chosen the token that closes the
  object in the prompt's own batch, and the pass that followed only asked it for the end. With
  `response_format` nothing but the end may come behind a complete object ([D33](#d33)), so that is known
  without a pass. The same holds where the model chose the end itself while drafts were left: the batch that
  followed only wrote the answer's tokens into the sequence. Neither is made any more. The sequence then ends
  before the tokens no batch committed; a prompt that goes on from the answer reads them, 16 at the most, with
  what follows, and the same prompt again is answered from the kept logits as before (`pf_same`).
- *The longer of two answers is the draft.* Where a kept answer is the same as the expected one up to its last
  token and goes on otherwise there, by at most four tokens more, that one is put behind the prompt. If the
  model chooses the shorter one, the token where they part closes the object and the answer is there; if the
  longer one, every draft was right. So one pass brings either, whichever was expected. It is done for JSON
  answers only (elsewhere nothing says that the shorter one has ended), costs an answer one to four positions
  of about 5 ms, and where the batch has room for the shorter one only, that one is the draft.

The text is the model's own as before: a token is handed out when the model chose it at its position, and the
end that is not asked for is the only token the sampler could have given.

*Measured* on the Ryzen 9 7950X ([machines/ryzen7950x.md](machines/ryzen7950x.md#the-sixth-time-2026-12-29-d122)),
the build of D116 and this one, a server of its own each, the order of the 199 answers, the answers the same in every run.
By the sum of the server's lines, no answer left out:

| Tokens a second, 1,735 tokens | D116 | D122 |
|---|---|---|
| 05:46, D122 first | 116.5 | 118.5 (three answers over 300 ms took 3.4 s of 14.6) |
| 06:34, D116 first | 121.7 | 179.0 |
| 06:40, D122 first | 114.0 | 179.0 |
| 06:49, D116 first | 123.0 | 181.8 |

An answer that is not the draft takes 36 to 38 ms in the middle where a wrong guess took 124 to 134, as long
as one that is (35 to 37). Thirteen answers are still a round of their own, at 91 ms: the first five of a server
and those whose last batch has no room for the drafts.

**Verified.** With the build `e887fdcedc574999` on the Ryzen, one check at a time: T-PART (20 commits, no
difference), T-AGAIN, T-SPEC (95 comparisons), T-SRV but for the two checks of the idle server that fail there
with every build. On the development laptop T-PLACE, T-WHOLE, T-VERSION, T-ABS, and T-STUB but for its two
counts of chunks in 1.5 s, as before. T-STUB has new cases (an answer that has ended, two JSON answers that part at the last
token, in every order; the same requests again, as JSON and as free text); of 18 faults put into the
changed parts it finds 15, two change nothing that can be reached and one costs speed only. With
the sources of [D120](#d120), [D121](#d121) and [D123](#d123) under it (`5a8b76ac77011da3`): T-PART, T-AGAIN and T-DECIDE, and
T-SRV but for the same two checks (118 pass). With those up to [D136](#d136) (`41d3c22bf0fb44be`, 2026-12-30): T-SRV as far as the checks of the
idle server, 118 pass and none fails; T-SPEC was ended after 13 minutes for another program that waited for memory, and passes with the build of
[D125](#d125), which has this step in it. What is published has [D137](#d137) under it too (`9866ed787bed1bda`): its machine code differs from
`41d3c22bf0fb44be` in the routines of the chat templates and the tool calls only, and it did not run with the model. The files of the AArch64 port
were made again ([D117](#d117)); those of an earlier base were assembled on an ARM processor, where T-IO passes; no check with the model ran there.

**Review** by a second reader that had not seen the work, of the first form. It compared 43,800 random requests
over the stub with a program that makes no drafts (JSON and free text, the same prompt again with other
settings, conversations that go on, `stop`, `max_tokens`, streams, two and three clients at once, a restart
from the file of `-k`) and found no difference, and no fault in the code. It found, and it is corrected: a
longer draft that had no room sent the prompt the old way though the shorter one had room; a kept free text
that begins with the whole of the expected answer was taken as the longer one; no check asked for the same
prompt first as free text and then as JSON, where kept logits must not stand for the end; and four places in
the documents. Left as it is: T-WHOLE does not call `am_wide` (T-STUB does, through `pf_feed`).

**Installed** with [D125](#d125), whose build has it in it; not by itself.

<a id="d123"></a>**D123 - The models trained for decisions: the architecture `qwen35` (2026-12-29, on request: make the engine run Karar-4B and its kind).**
[D120](#d120) left the small models poor at decisions and those trained for them out of reach. Karar-4B, Deem-4B and Wähler-4B
have the same metadata, tensors and template: GGUF architecture `qwen35`, 32 blocks, every fourth with attention, the others with
linear attention, 2,560 values wide, a feed-forward part of 9,216, 262,144 tokens of context.

**The pass** (`src/zzdnlin.s`, hooks in `src/zzdense.s`; [architecture.md](architecture.md#blocks-with-linear-attention)).

- *A flag of the dense pass, not a third pass.* The attention blocks are those of `qwen3` with a gate for every value read; the
  linear ones are the operator of the language model's own (`src/model.s`), whose sizes are constants there. Its code could not be
  shared without moving what was measured, so the operator is written again with the sizes from the file. It works on the rows
  of a head's matrix, and the threads share the rows: the bits are the same for every batch and number of threads.
- *Rope* turns the pairs in three sections, which for text all have the same position. llama.cpp leaves a pair that no section
  reaches as it is; a file with such a pair is refused, since no real one was found to compare with.
- *A feed-forward part of up to 32,768 values*, for this architecture alone. The activations of the quantized products have slots
  of 8,192 values; a longer vector takes the slots behind its own (`dn_begin`). The limit of the other three stays until
  somebody checks a file that needs it.
- *The AArch64 port* reads the same table and does not define `DN_HYBRID`: to it the architecture is unknown, and it says so. (Until
  [D117](#d117), which has it.)

**What a conversation keeps.** A linear block's state cannot go back. Two are kept for each block and conversation, the live one and
one put aside: where the turn of the answer begins, or where the text of a decision begins. That is where the next prompt parts
from this one in the two cases that matter: a talk that goes on (the template writes the last answer without its marks of
reasoning), and one question asked of many texts. More would cost 53 MB each for a 4B model; a state every so many tokens, as the
language model has, was not built. A prompt that shares less is read from its start.

**Text.** The tokenizer `qwen35` has the split of `qwen4` and the merging of `qwen2`. The template trims every text, writes marks of
reasoning in every answer behind the last question, and opens the reasoning in the prompt when it is asked for: a flag in the table
of templates, which has 211 now (`tools/chat_templates.py add`).

**Checked** on the DL360p on 2026-12-29, at the lowest priority beside its service and other work (load average about 100).

- *The definition in NumPy* (`tests/dense_check.py`), itself compared with llama.cpp on two small models written for that: relative error of the
  logits 1.7e-5 at most. T-DENSE has eight models of the architecture and one whose values overflow; T-DNCHAT, T-DNDECIDE, T-EMBED and T-TOKFILE have one each.
- *The real file as floats* (Karar-4B, the `Q4_K_M` file written as F16), both programs, three passages: 210 tokens, 1 - cosine of the logits 2.5e-7
  at most, the same most likely token 210 times. So the graph is llama.cpp's.
- *The real file as it is* (`tests/dense_ref.py`): 39 of 39 texts have the same tokens; the most likely token is the same for 207 of 210 (else 0.07
  apart at most); of five texts of 48 tokens three are the same, two leave it where the two largest lie 0.02 and 0.09 apart. **One bound of
  [D110](#d110) does not hold**: by the mean of 1 - cosine to the logits of the floats inferasm is at 0.00266 and llama.cpp at 0.00158, 1.7
  times as far where 1.25 is allowed. One token makes it, a blank in the passage of Python (1 - cosine 0.245, llama.cpp 0.004): without it
  inferasm is at 0.0015. By passage the means are 0.00061 against 0.00064, 0.00146 against 0.00139 and 0.00482 against 0.00232, the medians 0.00055, 0.00117 and 0.00147 against
  0.00058, 0.00123 and 0.00172. With floats that token is right, so it is the rounding of activations, which the two programs do not do alike; why it weighs
  so much at this token was not looked into. The bound stays, and this file fails it.
- *Decisions*: the command and the server give the same answers for a question of each of two kinds.

Fifteen faults put in one at a time: thirteen were found. The zeros behind a vector were not, until a model with infinite values was added. A state put
aside that lies behind the place where a prompt begins again is dropped (`dl_sync`); without that nothing fails, since every
prompt read to its end puts another aside, so this one stays as a guard without a test.

**How good the answers are.** On `data/decide-invented.json` Karar-4B has 43 of 48 messages right by the most likely option, 47 with a threshold chosen on
the other half, and all 576 pairs in the right order; Qwen4-35B-A3B has 38, 47 and 575, Qwen3 1.7B 24, 39 and 506. Of the pairs of requests
it has 31 of 32 right in either order of the texts, and none of its answers changes with that order. [usage.md](usage.md#decisions) has the table.

**Review** by a reader who had not seen the work, then a second one for the corrections. The first found a fault that gave wrong logits: in a file
of this architecture whose blocks all have attention, the vectors were too short for the queries with their gates (`dl_widest` asked for a linear block, not
for the architecture). The test meant for such files could not show it, since its feed-forward part was wider than anything else; two
models show it now. It also asked for tests of embeddings and of prompts that a client leaves; the second reader found that the latter
left nothing in the middle from the second time on, and it now counts that it does.

**Not done.** The checks of `make check` with the language model were not run, for want of memory and time on the machine; of that model's path `src/zzsys.s`
changed (`sy_begun` also returns the place), `src/ztok.s` and `src/zhparam.s` (a tokenizer more). T-WAKE cannot run on that file system. T-STUB has
faults of timing there and on the laptop, also with the commit before this one, and passed when repeated. No times were measured. Deem-4B and
Wähler-4B were compared by their metadata, tensors and template alone. Jev's prompt, with all questions of a request in one, is not built
([plan.md](plan.md#decisions-from-the-probabilities-of-the-options)). The port has no linear attention (it has since [D117](#d117)).

<a id="d124"></a>**D124 - The chat templates of SmolLM3 and Granite (2026-12-29, on request: go on with the open topics).**
[D119](#d119) runs these models, and `serve` refused their files: their templates were none it knew.

*What was measured first.* 159 templates of the most downloaded public files of the eight architectures of D119, found by search words, with the number of
their downloads. For each the form was asked for that gives its prompts in 37 conversations, 40 since the review.

*What was built.*

- **Granite's form** (3.0 to 4.1): `<|start_of_role|>`, the role, `<|end_of_role|>`, the text, `<|end_of_text|>`. The versions differ in the system text for a
  conversation without one (none, or one of five, two of them with today's date), in the sign behind a turn, and in whether an empty system text counts
  as none. These are bits of the row in the table, not code.
- **SmolLM3's form**: ChatML behind a system turn with the date and the way of reasoning. The system text may choose: `/think`, `/no_think`,
  `/system_override`, taken out of the text in the order in which the template does it. The mode is a matter of the prompt and of the answer: with it
  changes whether what stands between the marks goes to `reasoning_content`.
- **Templates that open the reasoning themselves** (Qwen3-Thinking-2507). The server took an answer that does not begin with `<think>` for one without
  reasoning; here the mark is the end of the prompt, and all of the reasoning would have been the answer.
- **The tokenizer name `dbrx`** (Granite 4): the rules of `smaug-bpe`, as in llama.cpp.
- **36 templates more**, 247 with the 211 of [D113](#d113) and [D123](#d123). Twelve are of `qwen3moe`, Qwen3-Coder's among them, and needed no code but the row. `table` adds rows and
  keeps the ones that are there: a row was compared when it was made, and the collection of D113 no longer exists. The command `add` of D123, made for the same reason, went with that.

*Not as the template has it.* Some of Granite's begin no answer behind a system text alone; the server does. A JSON answer and a decision have no reasoning, also
where the text says `/think`.

**Review:** independent, by three readers with a part each (the assembly, the prompts against jinja2, the tests and the tool) and a second one for
their findings. One fault in the engine: where a message has its text in parts, Granite 4's template puts a line feed before a part with something
before it, and the server wrote the parts without one, as the other templates have it. The tests let five faults through that the third reader put in one at a time: two
guards without which one request ends the server (an empty system text alone; an earlier answer of nothing but line feeds), a decision that reasons when its question
says `/think`, and names of months that are not today's. The tool took a flag of Granite's for another form's, and kept a row that it had just found
wrong. All are corrected. Seven faults put in one at a time, these five and
two in the line feed between the parts, are each seen by T-DNCHAT or T-DNDECIDE now.

A second review, by two readers, was of this step and the two before it put together with [D117](#d117) and [D123](#d123). It found none in the engine
for x86-64. In the port, putting the two sides together had lost two constants of the tokenizers and the name of one
message, so that it could not be built, which T-PORT does not see and `make check-a64` does; and some
statements in the documents were those of one side alone. They are put right.

**Verified:** 71 of the 159 templates have a row now, and every prompt of them that the server wrote is jinja2's: 7,842 prompts, no difference. T-DNCHAT has twenty-five templates and 40
conversations, T-DNDECIDE the same templates, T-TOKFILE a seventh kind of tokenizer. Both chat checks run their models in four processes side by side.
By hand, files of `Q4_K_M` on the server: SmolLM3 3B, Granite 3.1 2B and 1B-A400M and the mixture of four Qwen3 0.6B answer a question, SmolLM3 with
reasoning when the request or the system text asks for it. All 36 checks of `make check-nomodel` pass on the
server, side by side, and the 28 of `make check-a64` on the port under emulation. T-KEEP, T-DNCHAT and T-STUB
had run out of time there, on a server busy with other work; they pass with the limits of time that [D117](#d117) gives them.

**Not done.** Granite 4.2, the most downloaded of the 159: a form of ChatML with an empty reasoning before every answer, and a tokenizer of its own (`granite-docling`).
The `thinking` setting of Granite 3.2 and 3.3. Granite's models for guarding and for images, whose templates are programs of another kind. Tools.

<a id="d125"></a>**D125 - The prompt's batches cut for the answer, and the closing token guessed only (2026-12-29, on request: 200 tokens a second on the Ryzen 9 7950X).**
With [D122](#d122) the order of the service's 199 answers is written at 179 to 182 tokens a second by the sum of the server's
lines. Two things were left in it. 13 answers were a round of their own at 91 ms, the first five of a server and eight whose
last batch of the prompt had no room for the drafts. And the last draft was a position that decided nothing.

*What was built* (`src/zzwith.s`).

- *The token that closes the object is guessed, but not computed.* The model chooses it behind the draft before it. When its
  choice closes the object of a `response_format` answer, only the end may follow ([D122](#d122)), so nothing is asked behind
  it, and its position would only have written it into the sequence. So for a JSON answer the last token of the guess is not
  put into the batch: about 5 ms less for each. It counts as a draft made and accepted, as it was guessed. If the model
  chooses another token there, generation goes on with that one, as with a token it chose itself.
- *The prompt cut so that the answer has room.* `gen_feed` ends a batch at every multiple of 256, where the checkpoints are. The requests of a
  service share a system message that ends anywhere, so their prompts begin behind it with a short batch, and
  the last one is as long as it happens to be. Batches of 128 from where the sequence stands are used in their place when that saves
  a pass: a batch less for the prompt, or no round behind it because the drafts have room (`pf_fit`). Where neither is saved the
  cuts stay as they were.
- *The checkpoints stay as many.* One is taken behind the batch that passes a multiple of 256, up to 127 tokens
  behind it. A later prompt that parts from this one between the two goes back to the checkpoint before, 256 tokens
  or so further; one that parts behind both goes back less far.
- *Another request ends it.* One that comes while such a prompt is read sends what is left of it through `gen_feed`, whose batches are
  smaller then ([D35](#d35)), with the drafts where they still have room.

The text is the model's own as before. The state behind the prompt does not depend on the cuts (T-BATCH).

*Measured* on the Ryzen 9 7950X with its service stopped for it ([machines/ryzen7950x.md](machines/ryzen7950x.md#the-seventh-time-2026-12-30-d125)),
the build of D122 and this one, a server of its own each, the order of the 199 answers, the answers the same in all six runs.
By the sum of the server's lines, no answer left out:

| Tokens a second, 1,735 tokens | D122 | D125 |
|---|---|---|
| 11:19, D122 first | 179.7 | 234.8 |
| 11:24, D125 first | 183.1 | 235.2 |
| 11:28, D122 first | 182.4 | 234.5 |

The answers that are a round of their own went from 13 to 4, at 87 to 91 ms each, and an answer that comes with its prompt takes 29 ms in the
middle where it took 34 to 35. The prompts take as long as before: 625 to 628 ms in the middle against 626 to 636, 122.6 to 123.0 s
for all of them against 122.3 to 125.0. This is the speed of short JSON answers that repeat; a long text is not faster by it: 34 to 52 tokens
a second when it was last measured there ([D112](#d112)).

**Verified.** On the Ryzen, its service stopped, one check at a time, with the build `4bfee6c227e1012b`: T-PART (24 commits, no difference, three of
them behind batches cut here), T-AGAIN (16), T-DECIDE (35), T-SPEC (95 comparisons), and T-SRV but for the two checks of the idle server that
fail there with every build (118 pass). T-PART's first run ended at once: its longer system message ended just below 512 tokens, so its prompts went on
from the checkpoint there and never reached the new cuts; the message is a sentence group shorter now. With the build that is published
(`2ebc0744db9b2f05`, the sources of [D137](#d137) under it: other routines for the chat templates and the tool calls, the rest of the machine code the same) T-SRV
as far as the checks of the idle server, 118 pass and none fails; the guard ended it there for another container that waited for memory.
Without the model, on the development laptop: T-PLACE, T-WHOLE, T-VERSION, T-ABS, and T-STUB but for
its two counts of chunks in 1.5 s, as before. T-STUB has new cases: prompts of 101 lengths behind a shared system message, each read in the
fewest passes of the two cuts; the checkpoints of a prompt cut here, to the token; another request, and a client that
leaves, in the middle of one; a longer answer than the expected one for the first time; text that goes on where an object would have ended, and the
other way round. Of the faults put into the changed parts it finds all that change what is computed or answered; not
found are three that cost speed or nothing. T-PART has a third kind of request, with a system message that makes `pf_feed` cut the
batches itself, one and two of them before the last.

**Review** by a second reader that had not seen the work. It compared 47,790 random requests over the stub with a program that makes
no drafts, after 34,200 of the author's own, and found no difference in the text. It found, and it is corrected: a checkpoint was lost when
another request came right behind the batch that passed a multiple of 256; T-PART never reached the new cuts; no check had a client that
leaves between two such batches; and a bound in T-STUB was looser than it had to be. Left as it is: that the draft head's state is
filled behind each of these batches cannot be seen with the stub; T-PART and T-SPEC compare it with the model.

**Installed** in the service on 2026-12-30 at 12:08:49, on the owner's word, as published (`2ebc0744db9b2f05`). The order of the 199 answers
sent to the service itself: 234.6 tokens a second by the sum of its lines, the answers those of the runs above. The service's own
requests from then to 17:18 held none of that kind: 14 answers of 5 and 6 tokens at 34.9, 45 longer ones at 54.9
([the record](machines/ryzen7950x.md#the-seventh-time-2026-12-30-d125)).

<a id="d126"></a>**D126 - Granite 4.2 (2026-12-29, on request: go on with the open topics).**
What [D124](#d124) left open: the files of Granite 4.2 were the most downloaded whose template the server did not know.

*What was built.*

- **The template of Granite 4.2.** ChatML with a system turn always, also an empty one; `<think></think>` before the answers to earlier questions, whose reasoning is left
  out; an answer behind the last question keeps the reasoning it came with; and `{reasoning effort: low}` at the end of the last question when little effort is
  asked for. The prompt opens the reasoning, or closes it with nothing behind. One bit of the row in the table (`DTB_BARE`), which leaves one free. One published
  template has the form, that of IBM's own files: 248 templates now. (249 since later that day: the one in files of Qwen3.5 with 2 billion
  weights, which has the form of the larger ones and other bytes.)
- **The tokenizer `granite-docling`**: `refact` without its cuts at every digit, which leaves the expression of GPT-2. It is the same routine, `tk_gpt2`, which asks for
  the kind in three places.
- **Limits of time**, on from [D117](#d117): those that T-DNCHAT still had fixed follow `CHECK_SLOW` too, and `make check-a64` takes the value the user gives, where it
  set 4 over it.

*Not as the template has it.* The word on a low effort is written only where the answer may reason; the template writes it with `enable_thinking` false too. The
settings `low_effort` and `truncate_history_thinking` are not read. `llama-server` sets the second to false unless told otherwise, so its prompt
keeps the reasoning of earlier answers, where the template by itself, and this server, leave it out.

**A fault that the real file showed.** Asked to reason, the model's reasoning came as the answer. The server takes an answer that does not begin with `<think>` for one
without reasoning; here the prompt has the mark already, as with Qwen3-Thinking in [D124](#d124). The test had the case and did not reach it: its model had no logit scale and was
refused at the start.

**Review:** independent, by three readers with a part each (the assembly, the prompts, the tests). They found the same fault in the engine while it was being corrected, and no other. The
prompts of more than 16,000 random conversations were jinja2's with the published template, on x86-64, and of 400 on the port; 15,946 short texts had the
tokens of the definition, 10,346 on the port. In the tests, six checks expected what a right engine does not do, and of 44 faults put in one at a time five went
through that a conversation can show. Four conversations more and a count of the marks see these five now. The tool would have given the row to a
template that says another thing at a low effort, or that has a system text of its own; it asks for both now.

**Verified:** Granite 4.2 3B as `Q4_K_M` against llama.cpp by the rule of [D110](#d110) (`tests/dense_ref.py`): 39 of 39 texts have the same tokens; from the logits of the
same weights as floats inferasm is 0.00297 away and llama.cpp 0.00310, by the mean of 1 - cosine; the most likely token is the same for 224 of 234, else
0.65 apart at most; five beginnings go on alike for 5 to 48 tokens, and where they part the two largest logits lie less than 0.85 apart. Through the server, 12 of 14 prompts were
`llama-server`'s token for token, and the other two differ in the reasoning of an earlier answer, as told above. The 72 templates of [D124](#d124)'s collection that have a row now give
jinja2's prompts, Granite 4.2's with a low effort too. T-DNCHAT and T-DNDECIDE have the form, T-TOKFILE
the tokenizer. The 36 checks of `make check-nomodel` pass on the server and the 28 of `make check-a64` on the port under emulation, side by side beside other work. Six
did not at first. T-DNCHAT on x86-64, also through `inferasm-macemu`, asked of Qwen3's templates that a mark they leave in an answer be a token: the test's error, put right.
T-KEEP on both, and T-DNCHAT and T-DENSE on the port, met a limit of time, and pass with a longer one.

**Not done.** The speed was not timed: the server was busy with other work (load 110 to 160). Tools. The `thinking` setting of Granite 3.2 and 3.3.

<a id="d127"></a>**D127 - Reasoning with Granite 3.2 and 3.3 (2026-12-29, on request: go on with the open topics).**
What [D126](#d126) left open: the templates of these models have a setting `thinking`, and the server did not read it.

*What was built.*

- **The prompt.** With `thinking` the template adds a text to its own system text that asks for the thoughts and the response between marks: `<think>` and
  `<response>` in 3.3, the headings `Here is my thought process:` and `Here is my response:` in 3.2. The server writes it when a request asks for reasoning in any of
  the known ways, or by the template's own name, `chat_template_kwargs.thinking`, which has the last word. As in the template, a conversation with a system text of its own does
  not get it. Two bits of the row in the table say which of the two texts (`DGB_TAGS`, `DGB_HEADS`); only Granite's form reads them so, and the one free bit stays free.
- **The answer.** These marks are no tokens: they are text, cut into tokens in any way. `dnc_split` looks for them byte by byte and holds back what may still become a mark. What
  stands between them goes to `reasoning_content` and `content`, in a stream too, without the marks and the white space around them. An answer that begins with no mark is
  given as it is, and what is held when an answer ends is text. For 3.2 `Here's` is taken for `Here is`. Stop strings are looked for behind every byte (`tk_text`),
  so that of several the one that is complete first ends the answer, however it was cut.
- All of it is in `src/zzchat.s`: the measured files keep their places (T-PLACE, [D90](#d90)), and only names were made global in `src/chat.s`.

*Not as the template has it.* A request that must be answered in JSON, or with `tool_choice` `"required"`, gets no reasoning, as with the other models.

**Not covered:** Granite models whose template always asks for thoughts or is made for guarding, which have no row in the table.

**Review:** independent, by three readers with a part each (the assembly, the prompts and the table, the tests). No prompt differed from jinja2's in 2,220 random requests with the six
published templates, and the other forms answered as before the change. In the engine they found four faults, all put right: with several stop strings an answer could hold one of them, when bytes that had been
held came out at once; an answer without marks lost the white space at its beginning; a stop string among the held bytes in a full context ended as `length`; and
`tool_choice` `"required"` turned the reasoning off for one of the two names only. The tool could have given a row to a template that refuses `thinking` or knows only
`enable_thinking`; it asks for both now. Of 69 faults put in one at a time the tests did not see 23, 16 of them real. The version with
these repairs was read once more, by two others: about 1.3 million cases of the splitting with the real answer loop, on both architectures, and 24,000 requests to the server showed no fault that a request can
reach, and of 82 single faults the tests did not see 16, of which six were real. The tests see them now.

**Verified:** the whole suite without the language model on the development server, all of it passed; T-KEEP ran into its limit of time under load and passed when it was repeated. T-DNCHAT: 4,487 checks, 2,432 prompts of 28 templates
as jinja2 writes them and 1,033 tokens of answers. The table: 8,766 prompts of 72 published templates, none different. The AArch64 build: T-DNCHAT on an ARM processor (Neoverse-N1), 4,485 checks; the other checks of `make check-a64` passed
under qemu, T-GGUF and T-KEEP at the second try after a limit of time, and on that processor with the next step.

**Not done.** The speed was not timed: the server was busy with other work (load 80 to 120). Tools. Two things that the review found are older than this step and as they were:
of two stop strings inside one token `stop_find` takes the first of the list, not of the text; and reasoning that ends inside a character keeps in a stream the white space
before it, which the answer in one document leaves out. Both hold for every model.

<a id="d128"></a>**D128 - Stop strings in the order of the text, and the end of a streamed reasoning (2026-12-29, on request: go on with the open topics).**
Faults that the reviews of [D127](#d127) and of this step found and that are older than both. They are in `src/chat.s`, so they concerned every model, the language model too.

- **Of two stop strings inside one token the first of the list was taken, not the first of the text.** With `["no", "END"]` and a token `stop END and no more` the answer was
  `stop END and `, which holds a stop string. Now the one that is complete first ends the answer, as if every byte were a token; of two that end at the same byte the longer
  counts (`stop_first`).
- **Reasoning that ended inside a character kept in a stream the white space before it**, which the answer in one document leaves out: the stream looked for the white space first and cut the
  character afterwards. Both now take away unfinished characters and white space until nothing is left to take (`th_ends`), also where an answer ends in its reasoning. So what a stream has
  sent is always the beginning of what one document has, also when a model writes bytes that are no text.
- **A stop string in the text of a tool call that turned out to be none stayed in the answer** when no text followed it. The text is searched now when it becomes content (`tf_text`), and the
  `finish_reason` is `stop`.

`src/chat.s` may not change its length ([D90](#d90)). The three routines there (`stop_find`, `fl_reason`, `gen_done`) are a jump each to `src/zzchat.s`, and the
rest of their place is filled; the two other places are a call each, so that T-PLACE finds everything where it was recorded.

**Review:** independent, by two readers: the callers of the routines with the request path of the language model on the stub of T-STUB, and random answers of the small models. In about 130,000 random answers, cut into tokens
at random, as a document and as a stream and on both architectures, the changed routines gave what the rules say; the build before the step failed in 3 to 8% of them. Both found the text of a call that is none and the white space
behind an unfinished character, which are repaired above. Of 30 single faults the tests did not see four that matter: a stop string across the end of the reasoning,
the fourth of the list, and long ones. There are cases for them now (that of 253 bytes was in T-STUB).

**Verified:** the whole suite without the language model on the development server: 36 checks, all passed, T-DNCHAT with 4,650. The AArch64 build: `make check-a64` as a whole on an ARM processor (Neoverse-N1, two cores), passed in 661 s. Under qemu on the
busy server two checks had failed before by their limits: T-EMBED by a request that may take 60 s, and T-STUB, where a request gave way 11 times and the test allows 8; the first passed with a longer limit, the second in three further runs.

**Not done.** The checks that load the language model: its server was not stopped for this. The two routines run once for a token, and their time was not measured.

<a id="d129"></a>**D129 - Tools with the small models (2026-12-29, on request: go on with the open topics).**
What [D113](#d113) left open: a request with tools was refused for every model but the language model. Two forms are built now, those whose calls are JSON between two marks that are tokens:
that of Qwen2.5 and Qwen3 (Hermes's) and that of Granite 4.0 and 4.1. They are 101 of the 251 templates in the table.

*What was built.*

- **The prompt** (`src/zztool.s`): the tools as JSON in the system turn between the two fixed texts of the template, the calls of earlier answers, and what tools gave in a turn of the
  user. A client sends `arguments` as a string; what it holds is written as the object it is, as `llama-server` hands it to the template. The marks in the fixed texts are tokens where the
  vocabulary has them, and those in a client's texts are letters.
- **The answer.** `chat.s` collects a call between the two tokens as it does for the language model. In `tool_finish` a call of the same length goes to `dh_find`, which reads the text
  as JSON and gives the arguments as the model wrote them. No measured file changed its length (T-PLACE).
- **`tool_choice`.** `required` and a named function open the call in the prompt. `none` keeps the tools out of the prompt and bans the mark, whatever the request before was.
- **The table.** `tools/chat_templates.py` compares every template of a known form once more, with tools, calls and results, and one more bit says that all prompts were equal. Three rows have doubled
  braces in the text behind the tools, a slip of Qwen's own files. 28 of the 101 templates have another system text for a request with tools than for one without; it is not in the
  program, so such a request must bring its own.
- Three templates more are known, the one of `unsloth/Qwen3.5-9B-GGUF` among them: 251 in place of 248.

*What a real model showed.* With the doubled braces in its prompt Qwen2.5 1.5B writes its calls so too: `{{"name": …}`. In llama.cpp a grammar keeps it from that. The first version
gave such a call as text; now a second brace before the object, and one more behind it, are passed over. No valid JSON begins with two braces.

*Left as the client or the model wrote it.* Numbers and keys in schemas and arguments keep their letters (`1e3`, `-0`, a key twice), where jinja2 or llama.cpp would write `1000.0`, `0` and one key.
A string of arguments that holds no JSON object stands in the prompt as it is.

*Not as llama.cpp has it.* There is no grammar: a call may name a tool that is not in the list. A call that `max_tokens` cut is text, not a call with half an object. With
`tool_choice` `none` llama.cpp leaves the tools in the prompt, and Qwen3 0.6B then wrote a call as text; with `required` it does not open the call, and the same model wrote none.

**Review:** independent, by three readers. One sent 5,050 random conversations, 50 for each of the 101 templates; 545 were refused for want of a system message, and the text of the others was jinja2's but for the numbers and keys named above. One compared
8,898 answers of random calls, marks and cuts with rules of its own, 468 of them in the AArch64 build under qemu. They found, all put right: a decision that names a `tool_choice` got a call opened in
its prompt when the request before it had tools; a call that was opened before the one in front was closed threw that one away, whole or not; `tool_choice` `none` banned the mark in a request without tools too;
what stood behind a byte 0 in a call was dropped; with a system turn of one certain length, 4 MiB and one byte, 16 bytes before the buffer of the prompt were read; the log spoke of a grammar these models do not have; and
`make check-dntool` as a whole always ended with an assertion, since it counted in another file. The new cases of T-DNTOOL fail with the program as it was before. The third looked at the tests: of 99 single faults they saw 61, and 13 of the others were real gaps, for which there are cases now. The tool that makes the table did not ask for everything that a template may
do otherwise when there are tools (another `eos_token` or `bos_token`, `name` in what a tool gave, blanks around a call, more than two tools or three calls); it does now, and every row stayed as it was.

**Verified:** the 37 checks of `make check-nomodel` pass on the server, side by side beside other work, and `make check-a64` as a whole on a machine with an ARM processor (Neoverse-N1): T-DNTOOL with 2,082 checks there, 960 prompts of 7 templates among them,
T-DNCHAT with 4,648.

**Not done.** The forms whose calls are XML (Qwen3.5, Granite 4.2, Qwen3-Coder) and Llama 3's; a grammar. Granite 4 was compared with its published templates, not with a real model of it. The speed was not timed.

<a id="d130"></a>**D130 - Qwen3.5's templates and those that came after it, and calls in XML (2026-12-29, on request: go on with the open topics).**
What [D129](#d129) left open first: the most fetched small models of the year have a template of the Qwen3.5 family, and their calls are the XML of the language model. So are those of Granite 4.2.

*What was built.*

- **The later versions of the template.** Four bits of the row say what they changed: earlier reasoning stays in the prompt (Ornith, Qwen3.8), several system texts at the beginning become one (Unsloth's Qwen3.6 and Qwen3.8, Ornith 1.5), the effort of the
  reasoning is a sentence in the system turn (Qwen3.8), and values that are no texts stand as JSON instead of as Python writes them. `dc_sys35` in `src/zzchat.s` writes that turn. Eight published templates more are
  known, 259 in place of 251.
- **The prompt with tools** in the forms of Qwen3.5 and Granite 4.2 (`src/zztool.s`), 13 templates more with tools, 114 now. Arguments stand as parameters one behind the other, a number as the client sent it.
- **The answer** is held to the tools of the request by the grammar that the language model has ([D37](#d37)): the name, the parameters that must be there, the types of the values, and nothing but white space and another call behind
  a call. The reader takes ids from a bound on as marks. In these vocabularies a mark may have any id, so `dnc_tgt` looks at the kind of the token.
- **`reasoning_effort`** makes a difference with Qwen3.8: `low` and `xhigh` have a sentence, `medium` has none, and `high` counts as `xhigh`, as in Unsloth's version of the template; the others refuse `high`.
- No measured file changed its length (T-PLACE): in `gen.s` two calls have another target.

*A fault that only the test of several calls showed.* Before the sampler asks the reader about a token it looks at the first byte of its text ([D63](#d63)), and it passes over that for ids from the bound on. There is no such bound for these models. So
`<tool_call>` was looked up as a text that begins with `<`, which may not stand behind a call, and no answer could have a second one. `dnc_first` gives every mark the first byte 255 now, which is always allowed, and
the reader decides.

*Real models.* Qwen3.5 2B and Granite 4.2 3B, seven requests and what follows their calls, greedy, beside llama.cpp: the prompts have the same tokens but where the server differs on purpose (`required` opens the call, `none`
leaves the tools out). Three answers of seven were the same with Qwen3.5, and the calls of three with Granite; in the others the two programs part at a near tie, and Granite once made two calls where llama.cpp made one and wrote the other as text. The review found a request that Qwen3.5 2B answered with a row of `!`: the model wanted
to give a parameter to a tool that has none, the grammar let `<parameter=` begin, and no token could go on. Such an answer is a call now, `{}`.

**Review:** independent, by three readers, and a fourth who read the corrections. About 6,700 random prompts were compared with jinja2 and 4,394 with a word for the effort, about 10,500 random answers with rules of their own, on both architectures. They found, all put right:
`<parameter=` could begin where no parameter was left, and then no token could come; `</parameter>` inside a text ended the value; a call cut inside a value that ends in `</function>` passed for a whole one; a parameter whose name the request writes with escapes was given as a
text whatever its type; an end token of the kind of a text could come inside a call; Granite 4.2 leaves out a tool that has `defer_loading`; and an unknown word for the effort hid `medium`. Of 96 single faults the tests saw 69, and 14 of the others were real gaps. There are cases for them
now, and each of the corrections, taken back, fails one. The fourth reader ran 1,919 more random checks without a fault (51 of 233 failed before the corrections) and found one more dead end, 32 blanks behind a number with no line feed among them, which is closed too.

**Verified:** the 37 checks of `make check-nomodel` on the server, side by side beside other work: T-DNGEN ran into its time limit there and passed when it was repeated alone, the others passed. On a machine with an ARM processor (Neoverse-N1)
every check of `make check-a64` passed but the last: T-DNCHAT with 6,013 checks, T-DNTOOL with 4,938, 2,640 prompts of 13 templates among them. T-STUB, the checks of the queue and the two fibers without a model, missed one that waits for two things at once,
with a second suite on the same two cores; repeated by itself it passed six times of six, as did the step before it, beside it in turn.

**Known limits.** By reading, the language model's own grammar has three of the faults that the review found here, and was left as it is since its files are measured ones and a change needs a check with that model:
`<parameter=` may be begun where no parameter is left, a `</parameter>` inside a value ends it, and a parameter whose name the request writes with escapes is taken for one without a type (the last two since [D163](#d163) not any more where the grammar holds the call). With Granite 4.2 the content before a call may be a
line feed where llama.cpp gives an empty text. An optional parameter may come twice. A tool list that does not fit the grammar's table is reported and holds nothing. A tool or parameter with `>` in its name comes back cut, as these forms end a name with that sign.
The language model's grammar also has, by reading, the dead end behind a value that the second review found.

**Not done.** Qwen3-Coder's tools (its XML has other fixed texts), Llama 3's, a grammar for calls in JSON, and templates that change more than these four things (two distilled ones with 4.3 million downloads together). The speed under the grammar was not timed.

<a id="d131"></a>**D131 - A grammar for tool calls in JSON (2026-12-29, on request: go on with the open topics).**
What [D129](#d129) and [D130](#d130) left open: the calls of Qwen2.5, Qwen3 and Granite 4.0 and 4.1 were read as they came, and nothing kept the model from a tool that is not there.

*What was built.*

- **The reader** (`src/zzcall.s`). A call is `<tool_call>`, white space, one object with `name` and then `arguments`, white space, `</tool_call>`. The name is one of the tools, the keys of the arguments are the parameters of that
  tool, each once, the required ones are there before the object ends, and a value has a type that the schema names. Other keys may come where `additionalProperties` is true or an object, or where a schema names
  no properties at all, as in llama.cpp.
- **It is made of what was there.** The tools stand in the table that `tg_build` makes for the calls in XML, and the state is the one of that reader, so a kept conversation, the sampler and the trial of a token go on as they did.
  `jc_step`, the reader of the JSON answers ([D33](#d33)), reads the JSON; the new code looks at each step it made and says whether it may be made.
- **`tool_choice`** `required` and a named function: the reader begins with what the prompt has already said of the call.
- No measured file changed its length (T-PLACE): in `gen.s` one jump has another target.

*Not as in llama.cpp.* The keys may come in any order, and a value is held to its type only, not to what the schema says of its inside (`enum`, the fields of an object; since [D162](#d162) it is, and in XML since [D163](#d163)). At most 32 bytes of white space stand in a row. With names that JSON writes with an escape
the calls of the request are held to nothing.

*Real models.* Qwen2.5 1.5B and Qwen3 0.6B, seven requests and what follows their calls, greedy, beside llama.cpp. The first five answers are llama.cpp's to the byte with both models, calls and all; with [D129](#d129) Qwen2.5 wrote `{{"name"` there. Of the nine answers behind
calls two differ by a few words. The last two requests differ on purpose: `required` opens the call, where llama.cpp let both models answer without one, and `none` leaves the tools out of the prompt, where with llama.cpp both wrote a call as text.

**Review:** independent, by three readers with a part each: the assembly, behaviour by random requests, the tests and the documents. They found no call that was wrongly refused and none let through for a list as clients send it; the faults were in odd lists. Names were looked at
as one run of text, so half a character at the end of one could be completed by the next, and then no token could come; a parameter that the list has twice could make a call that never ends; a tool with an empty name, and one that `tool_choice` leaves out, put the table out of step with the
list; `additionalProperties` as null let every key through; a key written with `\u` could be a parameter's second one; and stderr did not say that the calls are held to nothing. All are put right, and the new cases fail with the program as it was. The first enumerated
all states of 15 lists and compared 44,599 calls for 1,489 random lists with a validator of its own, the second 10.4 million questions whether a byte may come next, both without a difference otherwise. The third put 72 single faults in: 49 were seen, 15 of the others
could be noticed by a client. Above all no check saw a state from which no token can come, since the answer then has the same end as a long one; every answer is looked at for that now, and there are cases for the rest.

**Verified:** the 37 checks of `make check-nomodel` pass on the server, side by side beside other work: T-DNTOOL with 7,865 checks, 3,242 of them calls in JSON under the grammar. On a machine with an ARM processor (Neoverse-N1) every check of `make check-a64` passed
but the last, with the same counts; T-STUB missed one that sends short requests while a long one is read, with a second suite on the same two cores, and passed four times of four when it was repeated by itself.

**Not done.** Qwen3-Coder's and Llama 3's tools. The speed under the grammar was not timed.

<a id="d132"></a>**D132 - The tools of Qwen3-Coder (2026-12-30, on request: go on with the open topics).**
Seven published templates of the form of Qwen3-Coder, 2.4 million downloads together, were in the table since [D113](#d113), but not for tools: a request with some was refused.

*What was built.*

- **The list of the tools** (`src/zzcoder.s`). These templates write no JSON there but each function out: its name, its text, and for each parameter the name, the types, the text and what else the schema says, as `<key>value</key>`. What is no text
  stands there as Python's `str()` gives it: `True`, `None`, `['string', 'null']`, with the quotation marks and the escapes of `repr()`.
- **Four ways to show a schema**, by two bits of the row: Unsloth's (`enum` and `required` in a form of their own, and every other key of a parameter), the same with `-` and a blank in a key as `_`, Qwen's own (every key of the parameters and of the function too), and
  that one with lists as JSON. The last bits say which system text stands there when a request with tools has none; one template has a persona of its own, so there such a request needs a system message ([D129](#d129)).
- **All else was there**: calls are those of Qwen3.5, under the same grammar ([D130](#d130)), and results those of Granite 4.2. An argument that is an object stands as JSON or as Python writes it, by the same bits.
- **The queue.** A request that waits is promised a place when it fits whatever it holds, counted from its bytes. This list has a key twice, and `repr()` makes four bytes of one, so with this form the promise is made for a quarter of the bytes.

*Not as in the templates.* `repr()` writes a character that Python does not print as an escape; the server knows those below U+0100, the blanks, the marks of direction from U+200B on, the separators and the private ones up to U+F8FF, and writes the letters no script uses as they are.
Unsloth's templates fail on a function without `parameters`; the server writes it without any. They take an `enum` or `required` that is a text or an object apart, letter by letter or key by key; the server leaves it out. A number stands as it was sent.

**Review:** two independent readers. One found the serious fault: a `function` that is a text or a list was read as an object, so that what stands behind it in the request came into the prompt, and a request of 368 KB of such tools took 22 seconds of the processor, four times
as much for each doubling. Now it has no keys, and the same request takes 0.04 s. The blank U+1680 was missing among the escapes. That reader compared 21,400 random requests in the seven published templates with jinja2. The other put 112 faults in, one at a time: 90 were seen, 15 that a client
could notice were not, and the tests have a case for each kind of them now. With them came keys that the tool which writes the table did not try, and that tool now fails on an argument of `tojson` that it does not know.

**Verified:** the prompts of the seven published templates through the program against jinja2, 4,200 of them, with none, one, two and four tools and with a list of schemas: no difference.
The table of all templates, made again by the changed tool, is the same byte for byte. T-DNTOOL: 9,720 checks, 3,596 prompts of 17 templates among them; the program from before the review fails 128 of them. The whole suite of the processor of the server, 37 checks, and that of the ARM port
on an ARM machine passed with the code as it is here.

**Not done.** No Qwen3-Coder ran: the smallest file that was looked at is about 18 GB. Llama 3's tools. The speed was not timed.

<a id="d133"></a>**D133 - The tools of Llama 3.1 and 3.2 (2026-12-30, on request: go on with the open topics).**
Eight published templates of Llama 3.1 and 3.2, 3.7 million downloads together, were in the table since [D113](#d113), but not for tools: a request with some was refused.

*What is different.* These models write no mark before a call. The whole answer is `{"name": "NAME", "parameters": {...}}`, so the server must tell from the text alone whether an answer is a call, while a client may be reading it as a stream.

*What was built* (`src/zzllama.s`).

- **The prompt.** The system turn begins with `Environment: ipython`; the tools stand as JSON with an indent of 4 before the text of the first message behind the system text, which becomes the user's whoever sent it; an earlier call is a turn of the assistant, and what a tool gave a JSON string in a turn of `ipython`.
- **What is a call.** An answer whose first letter that is not white space is a brace is kept back. Before each token the server looks whether the text can still be the beginning of `{"name": "` or `{"type": "function", "name": "`; as soon as it cannot, it is given as text and stays text. At the end it is a call when it is one object with a name and with parameters that are an object, a text that holds one, or null for none, and else text. `<|python_tag|>`, which Llama 3.1 may write before a call, opens one as `<tool_call>` does elsewhere.
- **The grammar** of [D131](#d131), with `parameters` for `arguments` and one state before all others: until the name of the tool begins the model may say what it likes (more than 32 bytes of white space in a row there make the answer a text), and from there on the call is held to the tools of the request. With `required` or a named function there is no such choice.
- **The queue.** A line for every value makes up to sixteen times as many bytes of a list of tools, so of a request that waits the tools count sixteen times before it is promised a place, and the rest once, as with the other forms.

*Not as in the templates.* They refuse a message with more than one call; the server gives each a turn, and passes over what is no object. A list of tools with no message behind the system text is refused, as by them. An empty list of tools is none. The tools that the template of 3.1 has for `builtin_tools` are not offered.

**Review:** two independent readers. The first compared 3,322 random prompts of the eight templates with jinja2 and 880 random answers with a reader of its own: no difference, and four small faults in cases it made. `<|python_tag|>` behind a brace that was held back was lost from the text, and under the grammar it could not be said there; an earlier call that is no object
stood as an empty one, which the count of the queue did not know, so that a stream could begin and then be refused; and an ordinary request with tools was seldom promised a place. All four are mended, and the tests fail with the program from before. The second put faults in, one at a time: 20 of 45 were seen. 17 of the others change what a client gets (a stream that is held up for nothing, two calls for one, a mark in a text), two concern the queue, and for six no request was found that shows them; T-DNTOOL has a case for each of the 17 and for the queue now, and with the faults put in once more all 17 are seen, and the queue's when it counts as for the other forms. That reader also sent 20,600 random requests against a reader of its own and found the
lost mark once more. In the commit that was read T-STUB did not link, and with one of the two linkers the variables of the big model had moved; both are mended.

**Verified:** the prompts of 29 templates of Llama 3 through the program against jinja2, 7,470 of them, the eight with tools among them: no difference. T-DNTOOL: 13,692 checks, 3,914 prompts of 19 templates among them, on both processors. The whole suite of the processor of the server, 37 checks, and that of the ARM port on an ARM machine passed before the last cases came in, which changed the tests and one comment. Llama 3.2 1B in 4 bits made valid calls for a question about the weather, for a mail, with `required`, with a named
function and in a stream; it also called a tool for "Who wrote Hamlet?", and again after it had the result. That is put down to so small a model, without a comparison with llama.cpp.

*Two checks of T-STUB were a matter of the machine's speed.* How often a long prompt gives way was held to two fixed numbers, and a busy ARM machine missed both: a slice is a time, and how many tokens it reads is not. The check now follows the rule itself (`y_left`) in the log of the passes. Nine runs on that machine passed, six of them beside two loops that
took its processor, and two programs with the rule broken fail.

**Not done.** Further templates of Llama 3 with tools that say other dates or do not trim a text (about 0.5 million downloads) are not in the table. More than one call in an answer, which these templates have no form for. The speed was not timed.

<a id="d134"></a>**D134 - The kernels of the K rows for an ARM processor (2026-12-30, on request: carry out the plan of the AArch64 port).**
The port read a prompt at 0.6 to 0.7 of the speed of llama.cpp on two Neoverse-N1 cores ([D117](#d117)), and where the time goes was not known. The processor's counters say: over 90% of it in
`a64/qdotf.s`, and there most samples lay behind the loads of the activations. Two changes, both in that file:

- **The activations of a step lie side by side.** A batch has up to 32 activations, each in its own place, and a row read 256 values of each in turn. Now as many blocks of all of them as fit into 19 KiB are copied
  to the frame once, and a group of rows is multiplied with the copy. Misses of the first cache: 0.27 thousand million instead of 4.4 for a prompt of 149 tokens; 24% fewer cycles in the kernels.
- **The scales are multiplied in 16 bits.** `mla` with 32-bit lanes keeps the one unit that multiplies busy for two cycles, `smlal` for one. A sum that `sdot` leaves is at most 32,256 in magnitude with every type, so it
  fits. The sums that the smallest values and the offset need are laid so that the additions between neighbours fall away. This makes the Q6_K rows a quarter faster still; with Q4_K and Q5_K, where half as many scales are multiplied, it changes nothing that shows.

**The result:** a prompt at 29.1 to 30.8 tokens a second instead of 22.0 to 22.9 with Qwen3.5-2B, llama.cpp 31.3 to 33.5; answers at 10.1 to 10.7 instead of 8.0 to 10.0. The numbers, and three
ideas that did not pay: [arm64.md](arm64.md#the-kernels-of-the-k-rows). [D117](#d117) left open whether another form of the K rows would be faster there. The form that llama.cpp uses adds the products in other groups; with it the
float sums would lose the bits of the x86 engine, by which this port is checked. So it is not taken.

**Review:** independent, by one reader, who wrote an emulator for the instructions of the two versions: 398 comparisons with the same bits, NaN, infinities and the largest values among them; of 132 single faults it saw 123, and the
other nine change only the size of a step. It found a prefetch that had kept its old distance, and a comment that was no longer true; both are put right.

**Verified** on the ARM processor: old and new kernels linked to the same program, all three types, 1 to 128 blocks and 1 to 32 activations with the largest weights, scales and activations of either sign: 1,673,700 values with
the same bits. T-KFILE, T-LINEAR and T-DENSE find the recorded checksums of the x86 engine. `fwd` with Qwen3.5-2B: the same bytes. `make check-a64` as a whole on the sources of
this step with [D131](#d131): passed in 972 s. A run before it, with a second suite on the same two cores, had missed cases of T-STUB, a check of the server's times that does not call these kernels; by itself it passed.

**Not done.** The 9B model was not timed again. More than two cores, `i8mm` and SVE: no such machine. The x86 engine is not touched.

<a id="d135"></a>**D135 - The distillations of DeepSeek-R1 (2026-12-30, on request: go on with the open topics).**
DeepSeek-R1-Distill-Qwen, DeepSeek-R1-Distill-Llama and DeepSeek-R1-0528-Qwen3-8B are models of the architectures `qwen2`, `llama` and `qwen3`, which the engine has had since [D110](#d110). `serve` refused their files all the same: for the chat template, and those of Qwen for the name of the tokenizer as well.
Of the templates that public files have and the table lacked, those of these three were downloaded about 4.3 million times.

*What is different.* The system text has no mark: it stands behind the token that begins every text, wherever in the conversation it was sent. A turn is `<｜User｜>` or `<｜Assistant｜>` and the text, neither trimmed nor followed by a line feed, and only an answer has an end, `<｜end▁of▁sentence｜>`. Of an earlier answer only what lies behind its last `</think>` stays. There are four versions:

| | System texts | `<｜Assistant｜>` | The end of the prompt |
|---|---|---|---|
| Distill, as Unsloth has it for Qwen | the last one | before the answer | `<｜Assistant｜>`; the model opens its reasoning |
| Distill, the later one | the last one | before the answer | `<｜Assistant｜><think>` and a line feed |
| R1-0528-Qwen3-8B | all, an empty line between two | behind the question | as it stands, or `<｜Assistant｜>` when the last message is no question |
| the same, Unsloth's | the same | the same, and once more when a system text follows the question | the same |

*What was built.*

- **The form** (`.Ldc_deep` in `src/zzchat.s`), the seventh, with two of its bits for the versions. The 16 bits of a row in the table were all taken, so the form is said by two that exclude each other elsewhere, that of Llama 3 and that of Granite 4.2.
- **The end of an answer.** `<｜end▁of▁sentence｜>` is in the list of the tokens that end one, by which the grammars go too, also where the file names another (`tokenizer.ggml.eos_token_id`).
- **Decisions.** The text of a decision began at the second mark of a turn. Here the question before it has none, so it begins at the first.
- **Kept conversations.** Where the turn of an answer begins was found by the last mark that opens a turn. A question and an answer have different ones here, so the server looks for that of the answer.
- **The tokenizer** `deepseek-r1-qwen` has the rules of `qwen2`; llama.cpp gives both the same expression.

Six published templates came into the table, which knows 265 now.

**Review:** three independent readers, and for each another who tried to refute what was found. One fault stood: the place where an answer's turn begins was looked for with the mark of a question, so a new question took the place of a kept conversation although others were free. The answers were right, but two clients that took turns had nearly all of their prompts read again. It is mended; T-DNCHAT's checks of kept conversations, which knew ChatML only, run with two of these forms as well, and 18 of them fail with the program from before.
One reader compared more than 5,000 random conversations with jinja2, on the six templates and the four of the tests, and found no difference but one that was known: an earlier answer whose `content` is null is an empty answer here, and these templates leave it out. Another put 32 faults into the engine, one at a time. The tests missed two that matter, both in the list of the tokens that end an answer; the one that changes an answer has a check now, and for the other no request was found that shows it.

**Verified:** the prompts of the six templates through the program against jinja2, 900 of them: no difference. `make check-nomodel` passes on the x86 server, all 37 parts: T-DNCHAT 6,391 checks with 3,970 prompts of 37 templates, T-DNTOOL 13,702, T-DNDECIDE 3,118. The suite of the port passes on a Neoverse-N1. T-DNCHAT failed there at first, with 2 of 6,389 checks, and the fault was the test's: it read the server's log with `seek(0)`, and a file handed to a child process has one position for both, so the server wrote its next line over the first. It reads with `pread` now; that check and those behind it, which `make` had not come to, were then run on the same build.
DeepSeek-R1-Distill-Qwen 1.5B in 4 bits, through the server beside `llama-server`: the prompts of eight conversations have the same tokens. Of eight greedy answers of 40 tokens one is the same; the other seven part where llama.cpp itself gives the two tokens nearly the same chance (0.02 to 0.38 apart in the logarithm, and each time the token taken here is the second there), which is put down to rounding, as with the models compared before. The reasoning came in `reasoning_content` and the answer in `content`, at once and in a stream; a JSON answer had none.

**Not done.** Tools: three of the four templates do not show them to the model, and that of Unsloth's R1-0528, which does, has a form of its own (about 0.16 million downloads); a request with some is refused. Templates of this family that do something else (TinyR1, DeepSeek-Prover, some with a default text or without the cut at `</think>`) are not in the table. DeepSeek's own large models have another architecture. The speed was not timed.

<a id="d136"></a>**D136 - Mistral's models since Nemo (2026-12-30, on request: go on with the open topics).**
Mistral Nemo, Mistral Small 3 to 3.2, Magistral, Devstral and the text part of Voxtral are models of the architecture `llama`. Their files were refused twice: for the tokenizer, `tekken`, and by `serve` for the chat template. [Plan](plan.md) said that Mistral's files need a tokenizer of the SPM kind. That is true of Mistral 7B, Mistral Small 22B and Mixtral only.
Of 99 collected templates with `[INST]` in them 42 are known now, those of about four million downloads.

*The tokenizer.* `tekken` cuts a text as the expression of llama.cpp does: one digit in a piece, a mark is no letter, and a word ends before a capital letter that follows a small one. A piece that is a token is taken whole. `pixtral` is the same. The original expression has no such end of a word; llama.cpp's has it because of what its library can say, and the vocabulary makes up for it nearly everywhere: of the pairs of a small and a capital letter that a word can hold none differs in Latin letters without marks, Turkish, Greek and Georgian, while 22 of 1,936 differ with Vietnamese ones, 32 of 1,024 in Cyrillic and 115 of 1,444 in Armenian. There the tokens are those of llama.cpp and not those of Mistral's own library.

*The prompt.* `<s>[SYSTEM_PROMPT]TEXT[/SYSTEM_PROMPT][INST]TEXT[/INST]TEXT</s>`: no text is trimmed, nothing stands between two turns, and an answer begins behind `[/INST]`. The versions:

| | The system text |
|---|---|
| Nemo, Pixtral | without a mark, in the last question before its text; left out when the last message is an answer |
| Mistral Small 3 and after | between marks of its own, wherever it was sent |
| the same with a blank behind every mark and before an answer | as in one of the two |
| some that a fine-tuned model changed | an empty one is none; or the default text is never used |
| Unsloth's of Mistral Small 3.2 | an answer that comes before every question has no `</s>` |

*The default system text* is an expression, `"TEXT" + today + "TEXT" + yesterday + "TEXT"`, and it is what fine-tuned models change. As with ChatML's it is taken from the file and left out of the hash: a byte 1 stands for each literal with its quotes. The names between them stay in the hash, and so does the rest of the template, which says what they mean, so that a template with its date in another order is another template. An empty text has a byte of its own, 2: some templates ask whether it is empty, and leave its marks out then. The table has a row for each of these states, so the text can be changed, emptied or put in, and its dates can be left out together. A template that has one of the two bytes itself is none that is known. In memory a date is ten bytes 1 or 2; it is written at each request, so a server that runs for days does not say an old one.

*What was built.* `src/zzmist.s` with the eighth form, said in the table by the bits of Llama 3's and SmolLM3's forms together, which no other has; the kind `tekken` in `src/ztok.s`. `</s>` ends an answer also where the file names another token. A conversation for which a template writes nothing (a system text alone with Nemo's, in a file that names no token before a text) is refused with status 400. In a decision the text begins at `[INST]`; with Nemo's form the question stands behind the same mark, so it is read again for every text.

**Review:** three independent readers, and for each another who tried to refute what was found: 17 findings, all confirmed.
Four were faults of the program. The hash did not tell an empty default text from a filled one: with two published templates whose text is empty, a text that someone puts in was left out without a word, and with two others an emptied one left its two marks in the prompt. A template whose text is the byte 1 alone was taken for a known one. And a prompt of no token was answered from the memory before a buffer. All four were mended.
Eight were gaps in the tests. The readers put 69 faults into the engine, one at a time, and 14 of them changed something that no test saw: the end of an answer in a file that names another, a default text with a line feed in it, one that is not used, bytes that such a text may not have, three places of the tokenizer, the token before a text, and the date, of which the tests see the day they run on alone. Each has a test now. For the date there is a new one, T-DAY: every day until 2200, for the four forms of a date that templates have. The three faults in the date fail it.
Five were sentences in the documents and comments that were not true, or not any more.
In what they compared beside that no difference was left: 7,017 random conversations with the 42 templates and the ten of the tests against jinja2; 240,000 broken or changed templates, the assembly beside its twin in Python; 747,059 texts through the pieces of the tokenizer, 300,000 of them no UTF-8.
Another reader, who had seen none of this, looked at the corrections and found five more things. A stream without a prompt that waited in the queue got the head of an answer and only then its refusal: whether a request can still be refused is asked before its turn, and nobody had told that place of the new refusal. A template with the byte 1 or 2 itself in the place of its text, which is no template at all, was taken for a known one: now none that has such a byte is known. A text without a date in the place of one with dates, which is what somebody who changes a model would write, was refused: the table has a row for it now. A count in two documents was old, and the twin in Python looked for a second default text where the engine does not. All five are mended; the new tests of the first two fail on the program from before. After that, 1,199,275 random and broken templates gave the same in the assembly and in Python.

**Verified:** `make check-nomodel` on the server, all 38 checks: T-DNCHAT 7,332 with 4,740 prompts, T-DNTOOL 13,712, T-DNDECIDE 3,934, T-DNGEN 160, T-DAY 421,850 dates. `make check-a64` on the ARM processor passed too, with T-DNCHAT 7,330. The checks that load the large model were not run: on its path the tokenizer gained a comparison with the new kind for each piece, and T-TOKFILE finds the same tokens as before.
On the ARM processor the tokenizer was first not there at all: `a64/tok.s` is written by hand, and its rule for `tekken` had been forgotten. T-TOKFILE found it there. It is carried over, and 1,500 texts of chance give the tokens of the tokenizer in Python on both processors, 700 strings of random bytes the same on both. T-PORT, which every machine can run, now sees such a gap where it shows in the constants: one of `src/defs.inc` that a file has and its counterpart written by hand has not.
The 42 templates through the program against jinja2: 5,787 prompts, no difference; and those with a default text again with it emptied, filled, or written without its dates, 44 versions: 6,222 prompts, no difference. The vocabulary and the template of seven real files (Nemo, Mistral Small 3 and 3.2 in two versions, Cydonia, Magistral, Voxtral), taken from their first 15 MB and put before small weights of chance: 327 conversations, some 81,000 tokens, against the text of jinja2 as llama.cpp cuts it. All have the same tokens but the one with a picture, which the server leaves out with every form. The tokenizer alone: 1,406 texts of chance against the original of Nemo, no difference.

**Not done.** No file of these models was run with its own weights: the smallest is 2.4 GB, and the test server had no room for it. The pass is that of `llama`, which was compared before. Tools (`[AVAILABLE_TOOLS]`): a request with some is refused. Magistral's reasoning between `[THINK]` and `[/THINK]` is given as text. Templates that write a text of their own for `/think` (three, 0.15 million downloads) and those of the models with an SPM tokenizer are not in the table. The speed was not timed.

<a id="d137"></a>**D137 - The tools of Mistral's templates, and their reasoning (2026-12-30, on request: go on with the open topics).**
[D136](#d136) left two things open for these models: a request with `tools` was refused, and what Magistral writes between `[THINK]` and `[/THINK]` came as text. Of the 42 templates of Mistral that the server knows 21 write tools, those of about 1.7 million downloads. All 21 have them now, so 150 of the 299 templates have tools.

*The forms.* A call has a mark before it, `[TOOL_CALLS]`, and none behind it. It ends where the next one begins or the answer ends.

| | The tools | A call | What a tool gave |
|---|---|---|---|
| Nemo | before the last question; the texts of a function as they were sent, without escapes | one array for all: `[{"name": …, "arguments": …, "id": …}, …]` | `{"content": TEXT, "call_id": "ID"}` |
| Mistral Small 3.2 | before the last question | `NAME[CALL_ID]ID[ARGS]{…}` | the id, `[TOOL_CONTENT]` and the text |
| the same, Unsloth's | where a rule of its own says | the same | the same |
| Magistral, Devstral, Voxtral | behind the system text | `NAME[ARGS]{…}` | the text alone |
| three of these from other makers | the same, without brackets and commas, and the system text says how to call one | the same | the same |

*What was built.*

- **The prompt and the answer** ([`src/zzmtool.s`](../src/zzmtool.s)). Three bits of a template's row in the table say which of eight kinds it is. The table is made as before, by comparing each published template with a writer in Python, now with calls and tools too.
- **The marks.** The files of many of these models have no name for `[CALL_ID]` and `[ARGS]`: their tokenizer lost it. Such a mark is text, which the model reads and writes letter by letter, and the grammar takes it either way.
- **The grammar** of the calls in JSON ([D131](#d131)) has five states more: the name, the mark behind it, the id, and the brackets and commas of Nemo's array. A call can be nothing but one of a tool of the request, as with the other forms.
- **The ids.** These templates ask for nine letters or digits, and most of them refuse a conversation with another id. So the server's own are such ones here, and the one that the model wrote is given to the client. Of a longer one that a client sends the last nine characters are shown, or all, as the template does. One that is missing is left out where a template would refuse the request: a client that worked with another model goes on working.
- **The reasoning.** Where the vocabulary has both marks they stand in the place of `<think>` and `</think>`. The templates have no switch for it, so it is given in `reasoning_content` whenever the model writes it.

*What is not as in the templates.* The tools stand once in the prompt. Nemo's and Small 3.2's write them again before every earlier question that has the same text as the last one, and Unsloth's in other places too: a conversation of theirs that begins with an answer that has calls shows no tools between its text and those calls, and none at all unless it ends with a question, or with what a tool gave and has a question or a later answer without calls. An earlier answer with an empty list of calls counts as one without calls, where theirs count it as one with calls when they look for the place. What a client sends of earlier reasoning as a part of the type `thinking` is left out, which two of the published templates write. A tool whose name has a `[` in it or a blank at an end cannot be told from others in the two forms without quotation marks: the calls of such a request are held to nothing, and stderr says so. A conversation that a template refuses for the order of its roles is answered.

**Review:** three independent readers (the prompt, the answers and the grammar, the tests), and another for each who tried to refute what they found; then one more for the corrections. In the program they found three faults, all small: with Unsloth's templates the list of the tools was missing or in another place in conversations that begin with an answer or have no question; without tools a call at the beginning of such a conversation had an end mark that the template does not write; and a tool's name with a `[` or a blank at an end could be taken for another tool's. The rest was in the tests. As first written T-DNTOOL ended with an error of its own, before three of its older groups. The third reader put 97 faults into the program, one at a time, and 27 were not seen, 15 of them such that a client would notice. Now each of these 15 makes a check fail, and so do three of the others. The reader of the corrections compared every order of up to five messages with both of Unsloth's templates, 3,905 without tools and 3,904 with: all the same without, and with tools no difference but those named above. That reader found nothing else in the program, and five sentences in the documents that were not true.

**Verified:** `make check-nomodel` on the server, all 38 checks: T-DNTOOL 21,187 (13,712 before) with 5,859 prompts of 28 templates, T-DNCHAT 7,381, T-DNDECIDE 3,934. All 42 published templates of Mistral that the server knows gave 18,216 prompts, with tools and without, that are those of jinja2. `make check-a64` on the ARM processor passed too, with T-DNTOOL 21,187 and T-DNCHAT 7,379. The test for an id that is too long came after these runs and was run by itself. The checks that load the large model were not run.

**Not done.** No file of these models was run with its own weights, as in D136, so how well they call a tool under this grammar has not been seen. Not in the table are the templates that write a text of their own for `/think` (Magidonia, Skyfall), those with settings of their own behind the tools (Behemoth 128B v3), and Magistral Small 2506's. The speed was not timed.

<a id="d139"></a>**D139 - The architecture `mistral3`: Ministral 3 and Devstral Small 2 (2026-12-30, on request: go on with the open topics).**
Mistral's models of December 2025 up to 24 billion parameters are of the architecture `mistral3`, which the program refused. The pass is that of `llama` with two things more, both for texts longer than those the model was first made for. The GGUF files on Hugging Face that name it have some two million downloads.

*What it adds.*

| | What the files say | What it does |
|---|---|---|
| YaRN ([arXiv 2309.00071](https://arxiv.org/abs/2309.00071)) | `rope.scaling.type` = `yarn`, a factor (16 for Ministral 3, 48 for Devstral Small 2) and an original length (16,384 and 8,192 tokens) | A pair of values that rope turns often in the original length turns as before, one that turns less than once there is slowed by the factor, and a ramp goes from one to the other |
| The temperature | `attention.temperature_scale` = 0.1 | The query of the token at position p is multiplied with 1 + 0.1 ln(1 + ⌊p / original length⌋): in the first stretch by 1, in the later ones by a little more |

YaRN also multiplies the scores of the attention, by a number that `rope.scaling.yarn_log_multiplier` takes back. That is 1 in all published files, and the product is exactly 1.

*What was built.*

- **The table** ([`src/dense.inc`](../src/dense.inc)): the architecture with the flag `DN_YARN`, seven keys that ask for it, and two kinds of key: the string that is `yarn` or `none`, and a number whose 0 says that it is not there.
- **The pass** ([`src/zzdense.s`](../src/zzdense.s)): `dn_yarn` changes the frequencies once, when the model is loaded, so the first half costs nothing afterwards. `dn_qkv` scales the queries, which is one logarithm and one short loop for a token behind the original length.
- **What is refused:** YaRN without a factor or an original length, a factor below 1, a number of YaRN without YaRN, a number of turns that is 0, other kinds of scaling, and the keys `yarn_ext_factor`, `yarn_attn_factor` and `attn_factor`, which none of the published files has.
- **The templates.** 27 different ones were found in repositories of these models. Eight of them the server knew from the models before. Five more fit the form of Mistral's, all with tools. They are three rows of the table, since three of them differ in their default text alone; three rows more are for that text emptied or filled. Those 13 are the templates of 83% of the downloads. The documents counted 299 templates before, but D136 had added the rows of Mistral's templates to that number and not the templates. It is 312 now, 155 of them with tools.

**Compared with llama.cpp**, which has had this architecture since those models came out: seven models of chance, 1,711 tokens each, among them the numbers of the published files and lengths so short that every range of the ramp and several stretches of text are reached. The last logits are apart by 5.0e-06 to 1.4e-04 of their length, as with the architectures before. Without YaRN they would be apart by 0.25 to 0.87, without the temperature, in the three of them that have one and a text beyond the first stretch, by 0.10 to 0.71.
Then the metadata, the vocabulary and the template of six published files (Ministral 3 with 3, 8 and 14 billion parameters, Devstral Small 2, from four makers), taken from their first 15 MB and put before one block of small weights of chance. After 17,703 tokens, which is behind the original length of all of them, the logits are apart by 1.1e-05. 188 conversations through the server have the tokens of jinja2's text as llama.cpp cuts it, but for one with a picture for each file, which the server leaves out with every form.

**Verified:** `make check-nomodel` on the server, all 38 checks: T-DENSE with six models of this architecture among its 51, 427 runs and 153 files and command lines that must be refused; T-DNGEN 181, with one; T-DNCHAT 7,381 and T-DNDECIDE 3,934, where one of Mistral's models is of this architecture now. The logits of all models from before have the checksum from before. The 13 templates through the program against jinja2: 7,686 prompts, no difference. `make check-a64` passed on the ARM processor before the review, and T-DENSE again after it, with the bits of the x86 engine. The checks that load the large model were not run.

**Review:** two independent readers (the engine with its tests; the documents and the templates), and another for each who tried to refute what they found; then one more for the corrections. No wrong number of the engine was found. The first reader compared it with the definition in 200 settings of chance, and with the largest and smallest values a file can hold. Eleven findings, all confirmed: a 0 in the file for the multiplier or the temperature, which llama.cpp's converter can write and llama.cpp takes as not there, was refused, and is taken as not there now; no test reached the upper bound of the ramp; and nine were counts and sentences in the documents. All are mended.
28 faults were put into the new code, one at a time. T-DENSE missed four at first, all at the bounds of the ramp, and has a model for them now. One more changes nothing that a file can show.

**Not done.** No file was run with its own weights: the smallest is 2 GB and the test server had no room for it. The part of these models that reads pictures is a file of its own and is not read. Not in the table are 14 templates, most of them of models that others made of these.
`Devstral-2-123B` is a file of the architecture `llama` with the keys of YaRN, and stays refused. Its `yarn_log_multiplier` is 1, but llama.cpp reads that key for other architectures only, so its scores there are about twice those of the definition. Which of the two the model was made for has to be known before a file of 70 GB is taken. The speed was not timed.


<a id="d140"></a>**D140 - The tokenizer SPM: the files of Mistral 7B, Mixtral, TinyLlama and Yi (2026-12-30, on request: go on with the open topics).**
A GGUF file says in `tokenizer.ggml.model` how its texts become tokens. The program read `gpt2`, byte-level BPE. The other large kind is `llama`, which llama.cpp calls SPM after SentencePiece: Mistral 7B, Mixtral, Mistral Small 22B, TinyLlama, Yi, EuroLLM and many more. Their architecture was computed since [D106](#d106) and [D119](#d119), but only `fwd` took them, with ids given by hand.

*The definition,* read from llama.cpp's source:

| | BPE | SPM |
|---|---|---|
| What cuts the text | an expression, one for each family | nothing |
| Blanks | a letter that stands for the byte | U+2581, and one more before the text (`add_space_prefix`, true if the file does not say) |
| What is merged first | the pair that is first in a list of merges | the pair whose token has the highest score, the leftmost of equal ones |
| What is no token | cannot be | its bytes, each a token of its own, `<0x41>` |
| The token before a text | as the file says | the same, and there is one if the file does not say: token 1 if it does not say which, and 2 ends a text |

*What was built.*

- **The tables** ([`src/zzspm.s`](../src/zzspm.s)) are those of `tok.s`, with every token as the bytes it stands for. So all that reads a token or looks one up, the server, the grammar of the tools, stop strings, is as it was. `tok.s` lies before the kernels and has the length it had: two of its labels have another name.
- **The merging** has a queue, a heap of numbers of 64 bits: the place of the score among all scores of the file in the upper half and the symbol in the lower, so that the least number is the merge that comes next, the leftmost of equal ones. The symbols are linked. The first form of this step went over the text once for every score there is, as `tok.s` does with BPE. That is as fast for prose and ten times slower for a long text without a blank (below).
- **A token has a byte of the text at the least.** All that gives room for tokens counts on it. It holds as long as a blank is a token, and a file without that one is refused; none of those looked at is so.
- **A text is worked in pieces** that begin at a blank behind another character, when no token of the file has a blank in its middle. No merge goes over such a place.
- **Where a text stands.** The blank before a text stands behind every special token too, or at the begin of the prompt alone (`prepend_scheme` = `first`). Four callers had to say which it is: the texts of a prompt between its marks, the begin of a call that must be made, a text that goes on, and a decision, which looks for the token of `A` with a blank before it.

*Where it parts from llama.cpp, on purpose.* The name of a special token in a text is text, as with the other tokenizers of this program. llama.cpp makes the token of it where the file calls it one a user defined, and where merges lead to it. For the files looked at, that is names of marks, and in one (ALIA-40b) 31 runs of blanks: a text with such a run has other tokens here.

**Compared with llama.cpp:** its tokenizer and the definition in Python gave the same tokens for 51 texts with the vocabularies of eleven published files (names of special tokens left out), and the program those of the definition for 342 texts with each of the eleven, 0 different.

**The time.** 130,000 characters take 0.01 to 0.07 s as prose, and 0.05 to 0.3 s as random letters without a blank, with these vocabularies. A server has to read a whole request before it can say that it is too long, and answers nobody else meanwhile. With words of the vocabulary and no blank between them it took, on the server while other work used it:

| Bytes | in passes | with the queue |
|---|---|---|
| 131,072 | 3.4 s | 0.2 s |
| 1,048,576 | 29 s | 1.9 s |
| 4,000,000 | 103 s | 8.7 s |

**Checked.** On the development server every check that needs no model file, among them T-SPM (2,835 comparisons on eleven vocabularies), T-DNGEN 260, T-EMBED 271, T-DNCHAT 7,994, T-DNTOOL 21,341, T-DNDECIDE 4,553 and T-GGUF 259 files; the macOS build under its stand-in too. On the ARM machine, two Neoverse-N1 cores, the port built there passed T-SPM, T-TOKFILE, T-DNGEN, T-DNCHAT, T-DNTOOL and T-DNDECIDE with the same numbers. The other checks of the port were not run again.

93 faults were put into the code one by one. The checks saw 85. Of the other eight, seven change nothing that a result can show: a guard that another one repeats, room given more generously than needed, work done twice. One is reached only by a prompt that begins with a text and no token before it, which no template known here writes.

**Review.** Two fresh reviewers, one for the tokenizer and one for its callers, and for each another who tried to refute what they found. None of the seven findings was refuted, and all are closed:

- *The passes* made a server deaf for up to 103 s (above): a queue.
- *A file that names no token before a text* was refused; llama.cpp takes token 1, and 2 for the end. Both reviewers found it. All eleven files name them.
- *A vocabulary without U+2581* gave the token of the byte 0x20, where llama.cpp gives the three bytes of the character. It is refused now: three tokens for one byte of the text would not fit the room that callers give.
- *A begin token that only the template writes,* in a file that says `add_bos_token` = false, was taken for the begin of the prompt with the scheme `first`. No file looked at is so.
- *Tests:* the one form with `first` had a template that writes the blanks itself, so a server that ignored the scheme passed. Three more rules could be broken unseen. There are forms and cases for each now, and embeddings with this tokenizer are tested too.

A third reviewer read the queue, which was written after the first two, and compared it with an implementation of their own: about 45,000 texts on random vocabularies, 27,000 more in one process, all texts of two letters up to nine characters, and seven of 300,000 to 1,000,001 bytes, 0 different. Four comments and a count were wrong.

**Not done.** The chat server knows the templates of hardly any of these files: of 497 repositories read, one. Most of their templates only join texts, each in a way of its own, and need a form that says how; that is the next step. So these files give text with `gen` now and are refused by `serve`. No file was run with its own weights: the smallest that are useful have 600 MB and the test server has no room for them. The speed of the models was not timed; the tokenizer has no part in it.

<a id="d141"></a>**D141 - Kept conversations and the guess of short answers, by what a prompt begins with (2026-12-30, on request: the new rule for kept conversations and the correction of the guess, in the repository, not in the live service).**
The service of the Ryzen 9 7950X gave its short answers of an afternoon at 34.9 tokens a second, where the replayed order of an evening gives 235. Two causes were found by playing its log through models of the rules ([machines/ryzen7950x.md](machines/ryzen7950x.md#the-seventh-time-2026-12-30-d125)). Both have the same root: a server that does several things tells them apart in the system message, and neither rule looked at it.

- **The conversations.** All places held long conversations of one kind; the only one that begins as the short requests do was pushed out by its age, and 10 of 14 short requests were read from the start, 4.6 to 5.8 s each.
- **The guess.** A long answer in between leaves nothing known of the answer before, so the answer given most often was guessed: one that other requests had been given 33 times.

*What was built.*

- **`park_own`** ([`src/zpark.s`](../src/zpark.s)): of the kept conversations below 4,096 tokens, one of 1,024 tokens or more whose first 256 tokens no other kept one has, nor the one that is about to be kept, gives way last. It is passed over four times at the most; then its age counts again. No long one ever gives way for it, so what [D93](#d93) decided for long conversations stands.
- **`am_begins`** ([`src/zzwhole.s`](../src/zzwhole.s)): the server notes behind which beginning of a prompt, its first 64 tokens, each kept answer was given, for the 16 beginnings used last. Where some of the answers that fit were given behind the beginning of this prompt, only those compete; among them the order of [D112](#d112) holds. A prompt below 64 tokens, or one with a new beginning, gets the guess it got before. What is guessed never changes a text: the model's choice is compared with every draft.

*Why not the rule that looked best first.* Of the rules played through the log, one that puts the beginning before the length read the fewest short prompts from the start (1 of 14), but with four places it read more tokens in all (102,958 for 98,520), because it gives up long conversations that share a system message, those of an agent among them. That is what D93 keeps.

*Why four times.* Without a limit, what was asked once and never again held its place for good. T-STUB showed it: after one decision with 62 options, three other questions and a chat request in turn had three places among the four of them, and each was read from the start every time. In the log of the afternoon, three or four times are enough for nearly all of the gain:

| Passed over at most | 4 places: short requests from the start, of 14; tokens in all | 6 places | 8 places |
|---|---|---|---|
| never (the rule of D93) | 10; 98,520 | 9; 91,010 | 6; 87,938 |
| 1 | 9; 98,520 | 7; 88,962 | 4; 85,890 |
| 2 | 9; 98,520 | 6; 87,938 | 3; 84,866 |
| 3 | 7; 96,472 | 4; 85,890 | 3; 84,866 |
| **4** | **7; 96,472** | **4; 85,890** | **3; 84,866** |
| 5 or more | 7; 96,472 | 4; 85,890 | 2; 83,842 |

These are counts of a model of the rule for one afternoon with 60 requests, not measurements. The model goes back to the same kept conversation as the log in all 60 and starts, joins or continues as the log does in 59. With four places the rule saves 2 % of the prompt tokens; what it changes is which requests wait. `-c 8` saves more than the rule does, and the two together 14 %.

*The price.* The beginning of the case above still takes its place four times, so a question that comes in turn with others is found again one round later than before, and T-STUB asks for it from the third round on where it asked from the second.

**Checked** without a model file: T-KEEP, with sixteen named cases of the new rule and random orders in which beginnings are shared; T-WHOLE, whose nineteen models with one rule changed each all differ from the program; T-STUB, with a case of two kinds of requests and long answers between them. The program before this step fails the new cases of all three. All of `make check-nomodel` was run on the laptop on this build. It passes but for two things, neither of this step. In T-DENSE 14 of 1,281 runs differ between AVX2 and AVX-VNNI at infinite activations; the build before this step gives the same 14 there ([plan.md](plan.md#needs-a-decision)). In T-DNTOOL two comparisons on the macOS build under its stand-in wait for an answer to take twelve seconds, and on the idle laptop it takes six: they fail with and without this step ([plan.md](plan.md#any-machine-without-the-model)). The AArch64 port was written anew by `tools/a64/port.py` and T-PORT passes; it was not run on an ARM machine.

**Review.** An independent reviewer read the code and ran both files with broken versions of the rules. In `src/zpark.s` no defect was found. In `src/zzwhole.s` there was one: a request that ended before its answer began, because it gave way or its client had left, handed the beginning of its prompt on to the next request of the same fiber, so that one was guessed, and its answer noted, as the wrong kind. The beginning is now taken from the prompt itself and always when an answer begins; a prompt below 64 tokens whose answer had come with it no longer gets one either. T-WHOLE has such requests now. Three changes to the rule of the conversations that no case had seen were pointed out; two have cases now. The third, a sequence below 256 tokens that would be compared beyond its end, can only be kept by a decision, and T-KEEP does not make one. T-STUB asks more of the round in which a place is lost. Left as it is: `am_wide` ([D122](#d122)) looks at all kept answers for the second one it makes room for, so with two kinds of longer answers it may take the other kind's, which costs a pass. A second reviewer read the correction and found it right. They found one more thing, older than this step: such an interrupted request also makes the server forget the order of the last answers. It is in the [plan](plan.md#any-machine-without-the-model).

**With the model, the same evening.** The user had the service stopped for it. T-AGAIN, T-DECIDE, T-PART, T-SPEC, T-SRV and T-TWO pass on the Ryzen 9 7950X. The afternoon's order with invented texts: the short answers at 61 to 63 tokens a second where the build before gives 35, 8 of 14 read from the start with four places and 2 with `-c 8`, where it was 10; for the client such a request takes 1.3 s in the middle with `-c 8`, 5.1 before. Longer answers are as fast as before; their prompts take 2 to 8 % longer with `-c 8`. On the user's word the service runs this build with `-c 8` since 21:17 ([machines/ryzen7950x.md](machines/ryzen7950x.md#the-eighth-time-2026-12-30-d141)).

**Not done.** The service's own requests with this build are not measured. The orders of requests [D93](#d93) was decided on were not at hand, so the rule was not played on them; `tools/keep_sim.py` has it as `begin`.

<a id="d143"></a>**D143 - Plain chat templates: Zephyr, Vicuna, Alpaca, Mistral 7B and 200 more (2026-12-30, on request: go on with the open topics).**
With [D140](#d140) the program read the files of Mistral 7B, Mixtral, TinyLlama and Yi, and the server refused nearly all of them for their chat templates. The eight forms of the prompt that the server had are each a routine in assembly for a family whose templates are long and nearly alike. What was left is the other way round: many short templates, each a little different, that do no more than put texts around the messages.

*The choice.* An interpreter for Jinja would take every template. It would also be a language with filters, macros and namespaces, written in assembly and fed with programs out of downloaded files. So a plain form is **data**: thirteen texts and eight flags.

| | |
|---|---|
| The texts | before everything; where a conversation begins without a system text; before a first question, before any other, behind each; around an answer; around a system text that is the first message, and behind it where a question follows; around a later one; where the answer begins |
| The flags | the texts of a role are trimmed (four: later system texts are one of their own); an empty system text is none; there is no place for a system text; a later one is a question, or is left out |

*What was built.*

- **The finder** ([`tools/plain_templates.py`](../tools/plain_templates.py)) runs a template with jinja2 on messages of a word each, cuts the prompt at the words and so has the texts. It takes the template if the form then writes what jinja2 writes: for every conversation of T-DNCHAT, on two other days and hours, with every literal of the template and the names of its two tokens inside the messages, and with more messages and longer texts than the numbers in it say, up to 1,000 messages and 131,072 characters. A template that looks at more than that is left out. It is no proof: a template that puts together the word it looks for gets through.
- **The table** ([`src/zzplain.inc`](../src/zzplain.inc)): 225 templates in 195 forms, 205 of them published ones with 500 downloads or more, 8.0 million together; the rest are those of the tests. Three templates that fit were left out by hand, since their default texts are about a person.
- **The prompt** ([`src/zzplain.s`](../src/zzplain.s)). The hash is of every byte of the template, the default text too, since that is one of the thirteen. The marks in the texts are looked up at the start and are tokens where the vocabulary has them; in a message they are text.
- **A template that never reads a system text** refuses one or leaves it out. The server does what llama.cpp does: the text stands at the beginning of the first other message, with a line feed between.
- **The end of an answer** is the first mark that the template writes behind one, else the token the file names. Reasoning is looked for wherever the vocabulary has both of its marks. Where the template opens it, an answer that must be JSON gets it closed at once, and so does a decision.

*Two things for every form, not only for these.*

- **A blank that is not of the answer.** SPM puts one before a text behind a mark, and Vicuna's template has one between `ASSISTANT:` and the text. The model writes it as the first token of its answer. It is left out of the answer, once: the client sends the text back without it, the template puts it there again, and the next prompt goes on behind the kept tokens. Before, the answers of Mistral's form with SPM began with a blank.
- **The token before a text, once.** Where the tokenizer puts it there and the template begins with a mark that is the same token, a prompt had it twice. It is there once now, unless the template asks for it by name.

*What surely fits.* A stream that waits for its turn gets the head of its answer after ten seconds, with status 200, and only if nothing can refuse it any more. Whether its prompt fits the context is told from the bytes of the request, which rested on a message costing more bytes than tokens. A template can put 4,096 bytes before and behind an empty message, so that bound is lowered at the start by what the texts of the form can add.

*Where it parts from the template.* A conversation that a template refuses for the order of its roles is answered, as with the other forms. So is a system text alone, for which nine of the templates write something else. Tools are refused with status 400.

*Checks.* Every published template of the table was compared with jinja2 by hand (`tools/plain_templates.py check`): 205 templates, 10,104 prompts, none different. T-DNCHAT (9,755 comparisons) and T-DNDECIDE (6,052) have 22 forms more on small models, six of them with SPM; T-DNTOOL has 21,341. All 39 checks without the large model passed on the development machine, with the tree as it is here. On an AArch64 machine T-DNCHAT, T-DNDECIDE and T-DNTOOL passed. T-STUB did not: in a unit held to one processor it missed limits of time (how often a long prompt gives way, the time between two chunks). The version before ([D140](#d140)) missed the same ones in four of four runs in turn with this one, so they say nothing of this change, and T-STUB counts as not checked there. The checks with the large model were not run.

87 wrong versions of the assembly were built, one fault each, and the tests see 82. Of the other five, three take away a guard that a second one repeats, one looks for the end of an answer in another way that finds the same token, and one is off by a token at most when the server chooses the place for a prompt that had the first token twice; no answer changes by it.

**Review.** Two fresh reviewers, one for the assembly and one for the finder, the table and the tests, and a third for the corrections. What the first found is closed, each with a test that fails without it:

- *A conversation with a short question lost its place.* The server keeps the beginning of a conversation for the next request, and a new prompt may take a place over if it shares as much with it as the next turn would. For these forms that was guessed from the bytes of the texts, too low for a short question, so that another conversation overwrote it with places free (9 of 126 tokens kept with Zephyr's form). The text before the answer is made tokens a second time now, after the prompt has been found to fit, and the place is where the two agree.
- *A queued stream got status 200 and then an error* where 400 is due, with a template that writes nothing where an answer begins, an empty system text alone and a file without a begin token.
- *The names of the two tokens had no limit.* A file whose `eos_token` has 8 MB made the start take 288 s. One of more than 64 bytes is refused, since no mark of that length is found.

The reviewer sent up to 600,000 empty messages, 400,000 joined system texts and 5,808 random requests, and no prompt was wrong and no buffer overrun.

The second looked for templates that the finder takes and should not, and for wrong versions of the assembly that the tests let pass:

- *Five templates read the system text and use it for something else:* one takes the languages of a translation from it. The finder saw only that the text was not in the prompt, and the server would have put it into the question. A template that reads it and does not write it is no plain one now.
- *Two trim a later system text but not the first,* which no conversation of the test showed. That is the eighth flag.
- *One takes `eos_token` out of the messages.* The finder did not try that. The template is out, with 81,000 downloads.
- *20 of 25 templates made up for the purpose* were taken, though they look at the length of a text, the hour or the number of messages. No published one did. They are in T-DNCHAT now, with others, and none is taken.
- *14 of 16 wrong versions passed the tests,* since the forms there had several texts alike. There is a form with thirteen different ones now, and one for each other rule that was not seen.

The third found the assembly and the table right: 3,300 random conversations over the forms of the test and 500 for each published template, with no difference but for a system text alone. The finder still took templates that look at the day of the week (both days tried were a Wednesday), at an effort of `medium`, at a word in a first question, at more than 400 messages, or at a system text through a copy of the message. None is published. They are 15 further cases of T-DNCHAT, and the table came out the same. Two parts of the bound for the queue had no test and have one now.

**Not done.** 377 of the 889 templates collected are still unknown, with 13.9 million downloads of 195 million. The largest need a form of their own: MiniCPM5, a distillation of MiMo, Mistral Small 2409, those that cut the reasoning out of earlier answers. No file was run with its own weights: that a prompt is right is shown by its tokens, not by what a model makes of it. Nothing was timed.

<a id="d144"></a>**D144 - Threads leave a crowded cpu (2026-12-29, on request: optimise for the development server as far as it goes).**
Every thread was bound to one cpu from its start to its end. That was measured on a quiet machine and is right there. The
development server is not quiet any more, and on it this binding was what cost most.

**Found.** At a load of 75 to 110 the live service gave 1.4 to 4.7 tokens a second, with 13,567 of 16,747 drafts accepted, so the
drafts were not it. By `/proc/<pid>/task/<tid>/schedstat` its main thread ran 7% of the time and waited 92% for a cpu, 16 ms at a time, while
the workers slept three quarters of it. Every inferasm binds its thread 0 to the first cpu of the machine, and checks and servers of
several sessions ran at once: 6.3 threads wanted cpu 0, 0.8 to 1.6 each of the cpus 1 to 23, and 0.5 to 0.9 their siblings. In a row job a worker that is kept waiting
loses its share to the others; what the main thread does nobody can take over.

**Measured first**, in one running engine whose threads were moved from outside, in turn (24 threads, Llama 3.2 3B as Q4_K_M, plain
decoding, loads of 80 to 100, median tokens a second):

| Where the threads may run | 7 rounds | 14 rounds | 14 rounds | with 5 engines more under the same rule: this one / those together |
|---|---|---|---|---|
| each on its cpu, as before | 1.50 | 1.25 | 1.25 | 0.40 / 0.73 |
| each on its core, both hardware threads | 6.00 | 8.12 | 11.62 | 1.90 / 2.08 |
| each on its memory node | 7.50 | 5.50 | 8.24 | **5.40 / 12.90** |
| the main thread on its node, the others on their cores | 7.50 | 5.87 | | 3.20 / 4.40 |

The core alone is as good while the crowd is on one cpu, and falls behind when several engines do the same, since thread 0 of all of them then has the same two
cpus. So it is the node, where the thread's weights lie. The main thread alone on its node, or on its core, gave 2.50 and 3.25: the workers have to go too.

**What it does** (`src/zzroam.s`). At most every 100 ms, from the call that starts a job, the main thread reads the `schedstat` of all threads.
(Since [D171](#d171) the limit is another one.) When the main thread, or the threads on average, waited more than 1/16 of the time, every thread may run on all cpus of its
half of the threads. When the main thread was not seen waiting like that for 2 seconds, each is bound again (the workers do not count then: they sleep and wake for
nearly every job, and every wake-up counts a little as waiting, on an idle machine too); if that goes wrong within twice the time, the next try waits twice as long,
up to 64 seconds. Time here is what the main thread ran and waited, so a server that sleeps between two requests neither
seems well placed for it nor loses what it learned. While the threads are free, a worker without a job sleeps after 2,000 looks at
the job word instead of 200,000. It runs with two memory nodes; `INFERASM_CPUS=follow` asks for it
elsewhere, `fixed` turns it off. The macOS builds and the port to AArch64 do not have it. No kernel moved ([D89](#d89)): three calls and a jump of
`src/thread.s` and a call of `src/zenv.s` go to other places.

**Gives**, the build before (`887cf87decdc708f`) and the build with it (`a34d998d024b8a3f`) in turn, the order drawn anew every round, other
work on the machine as it came, Llama 3.2 3B as Q4_K_M with 24 threads and without drafts, median tokens a second:

| Load | What | Before | Now |
|---|---|---|---|
| 87 to 104 | `gen`, 8 rounds of 10 s | 1.15 (1.0 to 1.5) | **13.40** (10.7 to 21.2) |
| 76 to 96 | through the server, 18 requests of 24 tokens with pauses of 4 s, the client's clock | 1.01 (0.8 to 1.3) | **10.64** (5.0 to 17.8) |

On the way there, each beside the same build before (1.0 to 1.4):

| Load | Form | Tokens a second |
|---|---|---|
| 66 to 89, 74 to 82 | the placement alone, `gen` | 3.92; 12.50 |
| 101 to 118 | the placement as corrected after the first review | 4.00; with `INFERASM_CPUS=fixed` 1.30 |
| 94 to 99 | the same through the server | 6.94 |
| 118 to 131 | with the shorter spinning, below | 7.75, and 3.50 without it |
| 100 to 104 | Qwen4-35B-A3B as UD-Q4_K_XL, the experts in the file, the placement alone, 5 rounds of 25 s | 0.80 (0.4 to 1.4) where the build before gave 0.44 |

The last line does not say what the change gives with that model: 2.5 of the 24.7 GB of its first file were in memory, and the disk was the limit. The main
thread's waiting fell there from 70 to 27%. The first 91 to 143 bytes of text were the same in all runs that were compared.

**The workers' spinning** was found afterwards. With the threads free the main thread still waited 46% of the time, and the workers ran 30% of it, much of
that looking for a job. The length was changed in one running engine, in turn (14 rounds of 4 s, load about 110, median tokens a second): 200,000 looks 4.12;
6,000 6.87; 2,000 8.37; 600 7.50; 200 8.00; 50 7.75. In another 12 rounds 3.37 and, with 2,000, 7.00, faster in every one. So the engine's own idle
threads took the cpus its main thread waited for. A bound worker keeps the long spinning, which is what a quiet machine was measured with. The price: a worker
that sleeps does not fetch the next weights ahead and does not help with the short calls of `pool_pair`.
What did not help is the same for the main thread: giving its cpu away (`sched_yield`) or sleeping 20 microseconds while the last rows are computed
gave 3.75 where 3.37 was the rule, and with short spinning of the workers 6.12 and 5.87 where that alone gave 7.00.

**Not taken.** *Short slices* (`sched_setattr`, 0.1 and 0.5 ms): nothing that stands out of the noise, bound or free. *Fewer threads on a crowded
machine*: in the second measurement 18 threads gave 15.0, 12 gave 16.6 and 8 gave 13.1; with the shorter spinning 16 gave 9.62 and 12 gave 9.25 where
24 gave 7.75; with the 35B model 12 gave 0.52 where 24 gave 0.80, the disk being the limit. `-t` is there for it;
the engine does not change the number itself. *A higher weight for the service* in its control group is a matter of the machine's setup.

**Not measured.** The quiet machine: it was never quiet on this day. There it adds one count a job, a question for the time every 64 jobs and, every
100 ms, 24 reads, which took 64 microseconds together (the median of 3,000, on the loaded server). Whether a quiet machine ever sets the threads free, and how soon they are bound again when a
crowd has gone, is not known. The served
model in the form the service uses was not measured either.

**Installed** in the service of the development server on 2026-12-30, 14:16, the build `a34d998d024b8a3f`, together with another model ([D145](#d145)). At a load
of 27 its main thread waited for a cpu 0 to 2% of the time. Since 2026-12-31, 21:08, it runs the build `02c35d862b8c0d17`: this change with
[D139](#d139) to [D143](#d143), installed on the user's word after T-SRV had passed on it.

**Review:** independent, three times. The first found two faults that mattered, the second six small ones, the third none in the code, but a gap in the test
and points in these documents. All are corrected; the last correction was looked at by T-ROAM and the faults below only.

**Verified:** T-ROAM (new): 741 cases of when the threads leave and come back, without the model; 20 of 20 faults put in one at a time are seen by it. T-PLACE: no kernel
moved. The build `a34d998d024b8a3f`, this change on the state of [D121](#d121), went through `make check` on the server beside everything else that ran there, with the
model of D121 and its experts in the file: all checks but two had no failure, T-SRV, T-AGAIN, T-PART, T-DECIDE and T-TWO among them. The two had no result, neither a wrong
one: T-BATCH was ended by the kernel for want of memory before its last comparison, that with `-P`, and T-SPEC reached its limit of 1,800 seconds in the first run of its
last and longest prompt, after 77 comparisons of the other six without a failure. Both were made up for on 2026-12-30 with the same
build and the same model in UD-Q4_K_XL, the experts in the file: T-BATCH, all six comparisons, `-P` with a limit of 17 GB of memory for it
alone (3.6 GB beside the tables), and the long prompt of T-SPEC with a limit of 14,400 seconds, twelve comparisons of tokens and state.
With that file T-TOK, T-CHAT and T-TWO have no failure either, and T-FWD has two, which the build before gives too, byte for byte (looked at
for the free runs of one and of five tokens). In block 23 `attn_v` is 0.143 from the reference where 0.10 is allowed, with the
experts of llama.cpp: the difference arises in the mix of the streams before it, whose two inputs are 1.7% apart and whose exact results,
computed in double precision, are 10.3% apart; the engine is 1.2% from the exact result of its input, llama.cpp 2.1%. And in blocks 36 and 37
`moe_out` and `ffn_out` are up to 0.093 where 0.05 is allowed, because experts that are nearly tied in blocks 26 and 27 were chosen otherwise; with
llama.cpp's choice the same token is within 0.033. The limits were left as they are, so `make check` with this file stops at T-FWD.
Put together with what had come to `main` by [D139](#d139) (the build `a32ad7cdcd2fc694`), the change passes all checks of `make check-nomodel`, and with the 4-bit files every
check with the model but T-FWD: T-TOK, T-CHAT, T-BATCH, T-TWO, T-AGAIN, T-PART, T-DECIDE, T-SRV with its restarts and T-SPEC with all seven prompts, 30 minutes at a load of about 40. T-FWD has the two
places above, and the same bytes as `a34d998d024b8a3f` for one token and for five. Put together with
[D140](#d140) (the build `1d5847bb286be2a8`) it passes `make check-nomodel`, T-TOK, T-CHAT, T-TWO, T-DECIDE and T-SRV, and with [D143](#d143) (the build `b1f528df9e380403`)
and then [D141](#d141) (the build `02c35d862b8c0d17`, the one of this commit) `make check-nomodel`, T-TOK, T-CHAT and T-DECIDE each time; T-FWD has the same bytes in all three. The last build passes T-TWO as well, and
T-SRV at the fourth run (125 cases, none failed, 58 minutes, 2026-12-31). The three before failed on limits of time, on a server whose other work left 11 to 24 GB of page
cache for a model of 36 GB: twice /health and the clients that leave were held to limits taken from one early batch (4.6 and 8.3 s, where a batch after other
work took up to 25 s), and once a prompt of about 50 batches met the 7,200 s of the client, the batches taking 108 to 381 s each. No answer was wrong in them. The model
lay on three spinning disks, 135 to 149 MB/s; the fourth run read a copy from the NVMe pool, and there /health was answered within 7 s. The build before (`1d5847bb286be2a8`), run in turn with it on
the disks, was not faster at the same three places (medians of nine: 77.6 against 45.7 s, 122.3 against 104.6, 42.4 against 25.9, at a load that varied). T-SRV was corrected
for it: /health is counted (five answers before the prompt is done), later limits follow the slowest batch seen, a start has ten minutes, and the case of the short
request that goes first fails when the long one does; it had passed in the third run although that one had timed out. T-PART (18 cases), T-AGAIN (16),
T-SPEC (95, all seven prompts, 57 minutes) and T-BATCH (all six comparisons, with a limit of 17 GB of memory for it alone) were run after the installation, in the
evening of 2026-12-31, on the program the service runs, byte for byte, from such a copy and in [`checks.slice`](machines/dl360p.md#checks-in-their-slice): none failed. So the installed
build has had the checks with the model there, and T-FWD alone is not clean, at the two places above. Of T-ISA only the part without the model was run: the processor
has one level of kernels, and the copy of the experts that is left to compare does not fit in memory beside the service. T-WAKE has not run in any of these: the file system there does not show its pages. The port to AArch64 leaves
the change out by a passage of `tools/a64/hand/zenv.s`: its instructions are the same as before, and `make check-a64` was not run for it.

<a id="d145"></a>**D145 - The development server serves Heretic v3 in 4 bits (2026-12-30, on request).**
The service of the development server changed from UD-Q8_K_XL ([D121](#d121)) to UD-Q4_K_XL of the same model. The user asked for a more reasonable
size than 8 bits and chose this one. What runs, where the files are and the way back are in
[the machine's record](machines/dl360p.md#the-served-model-since-2026-12-30).

**Why.** With the 8-bit files the service held about 60 GB of private memory after a day of requests, on a machine whose other work left 6 to 20 GB, and its lookup
tables, 20.8 GiB, stayed in a file on ZFS, where text not seen before waits for the disk. In 4 bits the private copy of the weights and both
tables are 35.3 GiB together, so `-P` is back.

**The model of `make check` stays the 8-bit one.** With the 4-bit files T-FWD is over its limits at two places, which are explained in [D144](#d144) and are
in the build before too; every other check with the model passed with them on the change put together with [D139](#d139) (`a32ad7cdcd2fc694`); which of them the build that is served since
2026-12-31 has passed is in [D144](#d144). The limits of T-FWD were not widened for this file.

**Not measured.** What 4 bits cost in the answers against 8, and the speed of the one against the other: build, quantization and tables changed at once,
at another load. Four short questions after the start were answered rightly, 239 tokens at 43.5 tokens a second.

<a id="d146"></a>**D146 - Plain chat templates that have a place for reasoning: MiniCPM5, QwQ, MiMo's distillation and 78 more (2026-12-30, on request: go on with the open topics).**
After [D143](#d143) 377 of the 889 templates collected were still unknown. Many of them are plain but for one thing: they do something with the reasoning of an earlier answer. They cut it out, keep it behind the last question only, or write it between marks of their own spacing. And many know `enable_thinking`, so that one template writes two kinds of prompt.

*The choice.* A form of its own for each family, as Qwen3's is, would have been a dozen routines for templates that differ in a line feed. The form of D143 grew instead: sixteen texts in the place of thirteen, and twenty-two flags in the place of eight. A template has **two forms**, one for a prompt with reasoning and one without, which are the same where it has no switch.

| | |
|---|---|
| The new texts | before and behind the reasoning of an earlier answer; what stands there when it has none to show |
| Where the reasoning is | before `</think>` in the text of the answer; in `reasoning_content`; reasoning of nothing counts as some, or not |
| Which is written | all; that behind the last question; that of the last message, also when it is empty. What a tool gave is no question, with some |
| How | without the line feeds around it, or without all white space; the text behind it with or without its first line feeds; the last message untouched; a text with one mark alone left as it is |
| Two other habits | the system text stands in the last question (Mistral Small 2409); an answer that is the last message has no line feed behind it (Tulu 3, Falcon 3) |

*What a request gets.* Reasoning is off unless the request asks for it, as with every other form of the server. Of the 26 templates with a switch 17 would ask for reasoning when nobody says anything, and 8 would leave it to the model; the server takes the form without for them too. A JSON answer, a call that must be made and a decision have the form without. Where the vocabulary lacks one of the two marks as a token there is no reasoning to tell apart, and the form without is the only one used.

*What was built.*

- **The finder** ([`tools/plain_templates.py`](../tools/plain_templates.py)) renders a template with the switch on and off, tries every combination of the flags that the words in the prompt allow, and takes what then writes the prompts of jinja2, with the switch each way. The tries of `faithful` have reasoning in them too: literals of the template inside it, long ones, and up to 1,000 answers that have some.
- **The table** ([`src/zzplain.inc`](../src/zzplain.inc)): 317 templates in 292 forms, 286 of them published, 81 more than before, with 6.5 million downloads together. 41 of the 81 have none: they are the templates of models themselves, not of a GGUF file, and whoever converts such a model gets them.
- **The prompt** ([`src/zzplain.s`](../src/zzplain.s)). `pl_pick` takes the form of the request, `pl_scan` looks for the last question and the last message, and `pl_said` writes an earlier answer. The bound for what surely fits the context is that of the form that adds more.

*Checks.* Every published template of the table was compared with jinja2 by hand (`tools/plain_templates.py check`): 286 templates, 31,932 prompts with the reasoning on and off, none different. T-DNCHAT (11,880 comparisons) has eight forms more, one for each new flag and four with two forms, seven conversations more, which go through every other form of the server too, and nine templates more that must not be taken; T-DNDECIDE has 6,597. T-ABS takes the table for data now: two of the hashes read as an instruction that it looks for. All 40 checks of `make check-nomodel` passed on the development server; no check with the weights of the big model was run for this change, whose code only a file with a plain template reaches. The AArch64 port is written from the same source and T-PORT holds it to that; its checks were **not run** for this change, since the machine for them was in use.

60 wrong versions of the assembly were built, one fault each, and the tests see 59. The other takes away the limit of 12 MB for one message, which no test reaches.

**Review.** Five fresh reviewers in two rounds, and a second reader who tried to refute each finding. Closed, each with a test or a try of the finder that fails without it:

- *Four templates were in the table that their form does not write exactly.* One writes the reasoning of every answer where a conversation has no question, two read it from a field of another name, and one writes it for a question that has some. They are out.
- *The end of the last answer lost a byte of a token* where the vocabulary has the line feed as a mark. The text is cut before its marks are looked up now. No published file with such a vocabulary was found.
- *The finder took templates that it should not,* none of them published: with a mark cut out of the reasoning, a date beside it, two questions in a row that are joined, a system text at both ends.

The reviewers sent 238,800 random conversations of the table through `written` and jinja2, 83,700 through the program, 25,758 decisions before and behind conversations with reasoning, and 22,000 mixed requests with the reasoning on, off and not named, some two at a time. Nothing was wrong but what is above, and no request got the head of a stream and then an error that it does not fit.

**Not taken**, each for a habit of its own: a distillation of Qwen3.8 with words in the text that switch the reasoning (1.9 million downloads), a template of 222 KB (1.4 million; the table takes 64 KB), SmolVLM, the harmony family of llm-jp-4, Behemoth and Skyfall, which look for a word in the system text, Hermes 4, which refuses an earlier answer without reasoning, and Reka Flash 3. Two more that fitted at first are out again, beside the four of the review, since a conversation added to the test told them from their form: one writes an empty reasoning before an answer that begins with a line feed, one takes an empty `reasoning_content` for none.

**Not done.** Tools are refused with every plain template, also where the template has them (MiniCPM5's own XML, the JSON of QwQ, Mistral Small 2409). No file was run with its own weights: that a prompt is right is shown by its tokens, not by what a model makes of it. Nothing was timed.

<a id="d147"></a>**D147 - Tools with the plain chat templates: QwQ, MiroThinker, MiniCPM-V 4.5 and 24 more (2026-12-30, on request: go on with the open topics).**
A plain template ([D143](#d143), [D146](#d146)) refused tools with status 400, also where the template has a place for them. Of the 286 published ones 204 have none. The others were put in groups by how the model has to write a call:

| | Templates | Downloads |
|---|---:|---:|
| JSON between `<tool_call>` and `</tool_call>`, as Qwen2.5 and Qwen3 write it | 30 | 1.2 million |
| XML of their own: MiMo's, MiniCPM5's, Nanbeige's | few | 4.4 million |
| Llama 3's, the tools in the first question | 19 | 1.0 million |
| others (Mistral Small 2409, Falcon 3, functionary, Nemotron, xLAM) | the rest | 0.5 million and little |

*The choice.* The first group. Everything behind the prompt is there for it: the reader of a call, the grammar that holds it to the tools of the request ([D131](#d131)), the call that the prompt opens. Only the texts around the tools differ, and those can be data as the rest of a plain form is. The XML of the second group has more downloads, but needs a reader and a grammar of its own, and is a step by itself.

*What was built.*

- **A row of tools** that a form may name: eight texts (around the list with a system text and without one, and around what the tools gave) and three flags. One says that the list stands before the system text; no published template of this group has it, but MiMo's does, whose calls come next. Two say on what the line feed before the first call depends: these templates write it when the answer has a text, but some look at the text that the client sent, some at what is left when the reasoning is cut out, and some at what they wrote.
- **The finder** cuts the eight texts out of three prompts that jinja2 wrote, tries the three ways, and takes the row if every conversation of T-DNTOOL with each list comes out right, and then those with each literal of the template in a name, a description, an argument, a result and an identifier, with long ones, with every order of up to four messages of the five kinds, and with more tools, calls and results than any number in the template up to 1,000. A template that fails keeps its form and refuses tools, as before.
- **The table**: 27 published templates in 16 rows, 1.18 million downloads. Three of the group are out: one joins several system texts, one writes the results as JSON of its own, one has a list of another form.
- **The prompt** (`pl_list`, `pl_calls` in [`src/zzplain.s`](../src/zzplain.s)). Everything else is the code of [D129](#d129) to [D131](#d131) as it was. The bound for what surely fits the context counts the new texts too.

*Checks.* Every published template of the table was compared with jinja2 by hand (`tools/plain_templates.py check`), with the tools where it has them: 286 templates, 38,628 prompts with the reasoning on and off, none different. T-DNTOOL (22,469 comparisons) has five plain templates more, whose eight texts are all different, one for each flag and two without any; calls behind reasoning that the prompt opens, calls that must be made, decisions behind a request with tools, four streams in the queue that will not fit and one that will, and 31 templates that are plain and must not get tools. The 40 checks of `make check-nomodel` passed on the x86 server, two of them in a second run: T-DNTOOL after one of its new templates, which was not plain, was put right, and T-STUB, which measures times, alone when it had failed beside the others on a busy machine. The AArch64 port is written from the same source and T-PORT holds it to that; its checks were **not run** for this change, since the machine for them was in use.

42 wrong versions of the assembly were built, one fault each. The first round saw 33 of 42, and what the others showed were gaps of the test, which had no form with tools whose first question begins in its own way, none that trims the text behind its reasoning, no token's name in a text about tools, and two streams in the queue that could not see what they were for. The tests see all now but one, which reads the row before the first where a form has no tools and finds nothing there.

**Review.** Two fresh reviewers. They sent 13,640 and 21,276 random conversations of the published templates with tools through the program and found none that differs from jinja2, 1,860 prompts behind other requests, with nothing of those in them, and 1,118 requests of many small things, none longer than the bound of the queue says. What they found, each closed with a test or a try of the finder:

- *The bound was too careful.* It counted all three texts around results for every message, where no result has more than two. For QwQ's template that halved the length up to which a waiting stream gets its head after ten seconds, also in a request without tools.
- *The finder's model of the program was wrong in one case:* where the reasoning is cut from an answer that has no other text, it took the answer for one with a text. A template could have got the wrong row; none of the published did. The fifth template of the test had shown the same.
- *The finder did not try* a tool with exactly the name that a template looks for, a parameter that must be there, the names of the two tokens in a result, every effort, and every order of messages. It does now, and the 27 keep their rows.

**Not done.** The calls in XML of MiMo and MiniCPM5, Llama 3's templates with the tools in the question, Mistral Small 2409. No file was run with its own weights: that a prompt is right is shown by its tokens, not by what a model makes of it. Nothing was timed.

<a id="d148"></a>**D148 - Rows go out in guided chunks on a machine with AVX-512 and one memory node (2026-12-31, on request: the 1% too).**
A product is handed out in chunks of one size from 4 MB on and in fixed shares below (`mv_static`, [D22](#d22)); only those of a prompt batch are guided ([D60](#d60)). Both were chosen on the development server. On the
Ryzen 9 7950X the main thread waits 7% of a plain run for the last rows of the others, and nine builds were measured there with the service stopped
([the record](machines/ryzen7950x.md#later-that-evening-the-trained-draft-block-and-what-idle-threads-fetch)). One was faster than the build as it was in every round, plain and with drafts: every chunked product
guided, as the products of a prompt batch are since [D60](#d60), and fixed shares only below 1 MB. 1.3% fewer cycles without drafts and 1.0% with them, medians of three; the text the same.

**What it does** (`src/zzrows.s`). `rows_out` stands in the place of the call of `pool_rows` in `mv_run` (`src/blas.s`), of the same length, so no measured code moves. With the kernels of `zk_zen4.s` and one
memory node, the cpus being known, it sets `mv_static` to 1 MB and marks every chunk as guided; on any other machine, in the macOS builds and in the port, it only goes on to `pool_rows`. There is no option for it: it changes no result.

**Why only there.** It was measured on that machine alone. On the development server limits of 2 and 8 MB were not better than 4 ([D22](#d22)) and guided chunks for every job of a prompt batch showed
nothing ([D61](#d61)); 1 MB, and guided chunks for single tokens, were not measured there, and a rule that is not measured there is not set there.

**Verified:** T-ROWS (new, without the model): 288 combinations of kernels, known cpus, memory nodes, limit and chunk against the rule written again in Python, the registers it has to keep, and the call in `src/blas.s`; 15 of
15 faults put into the file are found. T-PLACE: no code moved. `make check-nomodel` on the laptop, whose processor has no AVX-512, so that the rule is off there: everything passes but T-DENSE (the 14 runs that [plan.md](plan.md) has as a
known defect, the same lines with the code before) and T-DNTOOL with `inferasm-macemu`, where the head of a stream comes too late in 6 of 22,469 checks (4 when repeated, 5 with the code before). T-WAKE does not
run on that file system.

**Review.** One fresh reviewer, who looked at the correction again. One finding in the code: the number of memory nodes is 1 too where the system does not say which cpus there are, so the rule was on in the macOS builds;
it asks for that now, and T-ROWS has the case. T-ROWS did not see a register lost; it does. No row lost or computed twice in 6,000 guided jobs each with 1, 2, 3, 5 and 8 threads of the real pool. What an idle thread fetches ahead
assumes chunks of one size, which does not fit with half the threads: left, it is only a prefetch.

**With the model (the same night, [the record](machines/ryzen7950x.md#later-that-evening-the-trained-draft-block-and-what-idle-threads-fetch)).** The numbers above are those of a trial build that had the same two changes in
`src/blas.s` itself. The build as committed takes 1.1% fewer cycles without drafts and 0.2% with them, ahead in all six pairs; for fourteen longer requests on a server, as the service runs, no gain is shown: 35.8 and 36.7 tokens
a second before, 36.5 and 36.6 with it. Prompts, whose experts' product is guided too now, are not slower. The texts are the same; T-AGAIN and T-SPEC pass.

**Not done.** It is not in the service. T-SRV was not run with it.

<a id="d149"></a>**D149 - Tools whose calls are XML of their own: MiMo, MiniCPM5 and Nanbeige (2026-12-31, on request: go on with the open topics).**
[D147](#d147) left the second group of its table for a step by itself: templates with more downloads than all others without tools together, whose calls are XML, but not that of Qwen3.5. jinja2 shows what each writes for a call:

| | Templates | Downloads | A call |
|---|---:|---:|---|
| MiMo-V2.6-Distill-Qwen-9B | 1 | 2.4 million | `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`, with nothing between two parts |
| MiniCPM5 | 7 | 1.7 million | `<function name="NAME"><param name="KEY">VALUE</param></function>` |
| Nanbeige4.3-33B | 1 | 0.26 million | Qwen3.5's, each part on a line of its own |

Three of IQuest-Coder's and two more fit none of these and stay without tools (0.15 million).

*The choice.* One reader for the first two, in a file of its own (`src/zzxcall.s`), where what a form writes is a list of twelve texts and everything else is shared. Its grammar is not that of Qwen3.5's XML: there a line feed stands around every value, so a value cannot hold what ends it, and the required parameters come first. Here a line feed beside a value belongs to it, and the order is the model's. So it is the grammar of the calls in JSON ([D131](#d131)) with other states: the table of the tools, what was given already, and the reader of a JSON value are the ones that were there. Nanbeige's calls are those of Qwen3.5 and needed no code but for one thing: a result that is the first message opens no turn.

*What was built.*

- **Two forms of a call**, 10 and 11 of `dh_form`, and the form in the flags of a row of tools, so that a plain template names it. In MiniCPM5's vocabulary `<function`, `</function>`, `<param` and `</param>` are tokens. The first two open and close a call as `<tool_call>` does elsewhere, and the inner two are read as their letters, so a vocabulary without them works too.
- **The grammar.** The name is one of the list, a parameter is one of that tool and comes once, in any order, what is required is there before the end, and a value is any text where the schema allows a string and otherwise JSON of a type it allows. White space may stand between two parts, 32 bytes at most.
- **The values.** MiniCPM5's template puts a text with `<`, `&` or a line feed in `<![CDATA[` and `]]>` and writes any other value as Python does; both are read back. An object or an array may have `</param>` inside one of its strings, so where the schema allows no text the value ends where its JSON does. A value with a byte 0 in it is a text.
- **The finder** knows four ways to write a call and takes the one that the template's answer shows. The fixed parts of the calls of the forms before (Qwen3.5's, Granite 4.2's) are texts of the same table now, in the place of three constants.
- **The tokenizer `minicpm5`.** The review found that the files of MiniCPM5 did not load at all: they name a tokenizer that the engine did not have. It is `llama-bpe` with one difference, that the text is cut before and behind every three digits first, so white space before a number is one piece. On the vocabulary of a published file 6,353 texts gave the 845,024 tokens that llama.cpp gives.
- **A mark is no piece of a text.** The tokenizers that take a whole piece as one token (`llama-bpe`, `tekken`, and this one) took a control token too, if its name happened to be one piece. `<function` and `/think` are such in MiniCPM5's vocabulary, so a client's text could have opened a call in the prompt. Tokens of the kinds 3 and 4 are left out there now, and their names are merged from their bytes. llama.cpp makes the mark of eight texts that were tried; that difference is meant.
- **The table**: nine templates more have tools, 4.4 million downloads. Of the 329 plain templates in the table 48 have them now, in 32 forms, and with those of the other forms the server knows 191 templates with tools.

*Two words that stay text.* MiniCPM5's templates look for `<tool_def_sep>` in the system text and put the tools in its place, and for `<tool_sep>` in an answer that has calls, whose text they end there. No client of a chat server is known to send either. Here they are letters, the tools stand behind the system text, and the finder leaves the two out of its trials. A third difference is smaller: in a list or an object of an earlier call Python's `str()` writes the number of a character that Unicode has not assigned, and here it stands as it is. [docs/usage.md](usage.md#with-another-model) says so.

*Checks.* Every published template of the table was compared with jinja2 (`tools/plain_templates.py check`), with the tools where it has them: 286 templates, 41,132 prompts, none different. T-DNTOOL (39,193 comparisons) has three plain templates more, one for each way of a call, and runs MiMo's and MiniCPM5's calls through a reader and a second grammar of the test. All 41 checks of `make check-nomodel` passed on the server, on this change together with [D148](#d148). The AArch64 port is written from the same source and T-PORT holds it to that; its checks were **not run** for this change, since the machine for them was in use. The tokenizer of the port is written by hand (`a64/tok.s`): a reviewer assembled it and read it beside the x86 routines, instruction by instruction, and found no difference. It has not run.

The first runs found two faults. The reader cut an object at a `</parameter>` inside one of its strings, which the grammar lets through. And the finder took a template that leaves an `&` unmarked for MiniCPM5's, since no conversation had one alone; it tries every sign alone in a value now.

92 wrong versions of the assembly were built, one fault each, in two rounds. The first round left ten unseen, and the second, with the corrections of the review, one of these and five more. Two were of code that did nothing and is gone, and one takes a way that is only shorter. The others were gaps of the tests, each closed by a case: every sign alone in a value, white space before a function of MiMo's, `<![CDATA[` in one of its values, a text that begins as an object which would end behind it, a parameter with a name of 6,000 bytes, a line feed and a blank before a number. One gap was older: the test of the queue wrote the byte 7F as an escape, for which the server counts more than for the byte, so the lower bound for prompts that grow by `repr()` was never what refused them, here and with Qwen3-Coder's templates ([D132](#d132)). It sends the byte itself now and sees both.

**Review.** Two fresh reviewers for the change and one more for its corrections, each with programs of its own beside llama.cpp and jinja2: about 6,000 prompts and calls, 1,944 texts for the tokenizer, 826 with fewer kinds than tokens, none different but where this record says so. What they found, each closed:

- *The files of MiniCPM5 did not load*, for want of their tokenizer, and *a client's text could give a mark*. Both are above. The comparison of the published templates had not shown either, since it used the test's own vocabulary; it knows the marks now.
- *A byte 0* in what the model wrote ended the search for the end of a call too early.
- *The second grammar of the test guessed* where a JSON value ends. It reads strictly now, in both directions: what may still become a call, and what may not.
- *Kinds for fewer tokens than the file has* were not tested: a planted read behind the end passed. A file of that kind is in T-TOKFILE now, with something behind the end that would make marks, and the fault gives 704 failures.
- *A sentence said too much.* With `qwen4` a piece is still taken whole, and where the merges of a file make the text of a mark, the mark comes out. None of the 510 marks of MiniCPM5's vocabulary is made so.

In that vocabulary `/think` and `/no_think` are marks, too, so they are letters where a client types them.

**Not done.** Llama 3's templates with the tools in the question, Mistral Small 2409, IQuest-Coder's. No file was run with its own weights: that a prompt is right is shown by its tokens, not by what a model makes of it. Nothing was timed.

<a id="d150"></a>**D150 - The tokenizers of SmolLM2, Falcon 3, Seed-Coder and five more names (2026-12-31, on request: go on with the open topics).**
[D149](#d149) found that a file whose chat template the server knows need not load: its tokenizer may be one the engine does not have. So for each of the 602 known templates the head of one published file was read. 29 of them, with 0.9 million downloads, stand in files that failed for a name in `tokenizer.ggml.pre` that is a tokenizer of the engine or nearly one:

| `tokenizer.ggml.pre` | Templates | Downloads | What it is |
|---|---:|---:|---|
| `smollm` (SmolLM2, SmolVLM2) | 9 | 645,000 | `refact` |
| `falcon3` | 2 | 139,000 | `llama-bpe`, and a tab is a piece by itself |
| `seed-coder` | 2 | 70,000 | `qwen2`, and line feeds behind other characters are no part of their piece |
| `gpt-2` | 13 | 35,000 | `granite-docling` |
| `trillion` | 1 | 7,600 | `granite-docling` |
| `megrez` | 1 | 3,900 | `qwen2` |
| `llama3`, `llama-v3` | 1 | 0 | `llama-bpe`; llama.cpp takes both names |

*What was built.* Eight names in the table of `hp_tok` and two rules in `tk_len`. In llama.cpp Falcon 3 has the expression of Llama 3, but its files have the tab and the line feed as added tokens, and llama.cpp cuts a text at those before anything else. A line feed is alone in either case, since no merge of the file has one. A tab is not: with Llama 3's expression it belongs to the word behind it. A file that says nothing of a begin token gets one with `falcon3`, `llama3` and `llama-v3`, as in llama.cpp.

*A vocabulary may lack control characters.* The files of SmolLM2 have no token for six of them and none for F2, those of Falcon 3 none for three; the engine refused both. Now any of the bytes below the blank may be missing but tab, line feed and carriage return, and F2, which begins characters of planes without any. A text loses such a byte, as in llama.cpp. (Falcon 3 has its tab and its line feed as the added tokens.) A file with the tokenizer SPM is held to every byte as before, for there llama.cpp ends at one that has no token.

*Compared with llama.cpp*, 1,673 or 1,675 texts for each (the repository's own files in parts, and 1,500 random mixtures of white space, digits, letters of many scripts and marks), every token:

| Vocabulary of | Tokens | Different |
|---|---:|---:|
| SmolLM2 135M | 407,728 | 0 |
| Falcon 3 10B | 418,328 | 0 |
| Seed-Coder 8B | 370,602 | 0 |
| a file with `gpt-2` | 334,965 | 0 |
| a file with `trillion` | 351,996 | 0 |
| Megrez 3B | 365,909 | 0 |

`llama3` and `llama-v3` are held by T-TOKFILE only, which has the two as other names of `llama-bpe`.

SmolLM2 135M Instruct was run with its own weights. The F16 file as floats beside llama.cpp: 39 of 39 texts have the same tokens, 253 tokens have the same most likely next one with a cosine of at least 0.9999995, and five texts go on alike for 48 tokens. The Q8_0 file answered over the server.

*Checks.* T-TOKFILE runs the eight names against its tokenizer in Python and leaves the control characters out of a vocabulary. One model of T-DNCHAT has `falcon3`. T-DNGEN has five models more, which hold whether a file that does not say so gets a begin token. T-SPM leaves out three bytes more. All 41 checks of `make check-nomodel` passed on the server. The AArch64 port has the same change, written by hand (`a64/tok.s`). It was neither assembled nor run, since the machine for it was in use.

**Faults put in on purpose.** 33 wrong versions of the changed code, one at a time. 29 were seen at first. The others let a tab, a carriage return or a blank be missing, and gave Falcon 3 no begin token; each is seen with the cases added since.

**Review.** One fresh reviewer, who compared some 2,200 random texts with llama.cpp over again and found no other token. One finding in the code, a fault this change had made: `tok_ready` serves SPM files too, so one without a control character or F2 was read, and a text lost the byte without a word. T-SPM saw it; it had not been run yet. The rest were the gaps above, the begin token of the names that have none by default, and sentences that said too little of F1, F2 and SPM. All are closed.

**Not done.** 51,000 downloads of files without `tokenizer.ggml.pre`, and those with `chatglm-bpe`, `deepseek-llm`, `deepseek-coder` and two made for Turkish models (24,000 together). For 24 templates (2,900 downloads) no file could be read. Falcon 3, Seed-Coder and the others were compared by their vocabulary only. Nothing was timed.

<a id="d151"></a>**D151 - Llama 3's tools in plain templates (2026-12-31, on request: go on with the open topics).**
Of the known templates without tools, 16 with 987,000 downloads have in their file the tools and the calls of Llama 3.1 or 3.2 ([D133](#d133)), and differ from those two in what stands around them: another date line or none, texts that are not trimmed, another text without a system message, a header of another name. They were among the plain ones ([D143](#d143)), whose tools could so far be Hermes's or one of the forms in XML ([D147](#d147), [D149](#d149)).

*What was built.* The two are joined. The texts are found by `tools/plain_templates.py` as for the other plain templates; the list, the turn of a call and the results are written by `src/zzllama.s`, which `pl_prompt` calls (`l3_list`, `l3_turn`, `l3_content`). Three things are other than with the tools the plain templates had: the first message behind the system text stands in the turn of the tools, whoever sent it; a call is a turn of its own, without the text beside it, and several calls get a turn each, where the template refuses the message; and what a tool gave is a JSON string. The answers needed nothing: what reads them and the grammar go by the form of the calls.

*A request in the queue* gets the head of its stream early only when it fits whatever it holds. With these templates the shortest call costs the request 67 bytes and the prompt 30 and the two texts around an answer, so the limit is lowered by those texts too. Without that, 450 of the shortest calls in one message, with 44 letters around each, were promised a place they did not have.

*Compared with jinja2.* 286 published plain templates, 44,620 prompts, none different. Tools now work with 207 of the 598 templates.

*Checks.* T-DNTOOL has three such templates: one with texts that are not trimmed, one in which the texts differ, and one with reasoning behind the last question and an end of an answer of its own. A fourth stands in the queue. All 41 checks of `make check-nomodel` passed on the server. The AArch64 port has the same change. It was neither assembled nor run, since the machine for it was in use.

**Faults put in on purpose.** 12 wrong versions of the changed code, one at a time; T-DNTOOL saw each. The limit of the queue was seen only after its trial had been put at the edge: with longer texts around an answer, or a call that has a name, other parts of the count hide it.

**Review.** One fresh reviewer, who sent 9,500 random conversations through 19 of these templates and found no prompt other than jinja2's, and no fault in the program. Two gaps in the finder, neither of which a published template reaches: no long conversation with Llama's calls was compared, since the trial had two calls in a message, which these templates refuse; and the tool took another question for the last one than the program when that stands in the turn of the tools. Both are closed, and T-DNTOOL has a template for each that must not get tools. Three comments were corrected.

**Not done.** None of the 16 was run with its own weights. Llama templates with other calls (an indent of 2 and `<|python_tag|>`; xLAM's) stay without tools. Nothing was timed.

<a id="d152"></a>**D152 - The tools of Mistral Small 2409's template (2026-12-31, on request: go on with the open topics).**
Of the known templates without tools this was the one with the most downloads: 476,745 in 60 repositories, Mistral Small 2409, Mistral Large 2407 and the models made from them. The server knew it as a plain one ([D143](#d143)), with 400 for a request with `tools`.

*Why it was no row of Mistral's.* It is Nemo's form of [D137](#d137) with two differences: a blank stands behind each mark that opens, and the text of an earlier answer is trimmed. The first is a bit of Mistral's rows, the second is not, and as data of a plain template it was there already.

*What was built.* The way of [D151](#d151) once more: the template stays a plain one and names a form of `zztool.s` for its calls, here 7. `zzmtool.s` has one more kind for it, `MT_SPACED`; `pl_prompt` asks it where the tools stand (before the last question) and lets it write the calls and the results. The eight texts that other plain templates have around their tools are empty. The grammar needed nothing: it lets white space through before the array. As with Nemo's, the tools stand once where the template writes them again before an equal question, and of an id longer than nine characters the last nine stand.

*The finder* takes a plain template for one of these when its system text stands in the last question every prompt with tools is this form's, and it refuses an id longer than nine characters, of which the server would write the last nine. The conversations are those of T-DNTOOL and those made up for the other forms, with ids of nine letters. A template may write the tools once or before every question that is the same as the last.

*Compared with jinja2.* 286 published plain templates, 44,852 prompts, none different, 232 of them this one's with tools or calls. Tools now work with 208 of the 598 templates. The published files have the tokenizer SPM: the prompts of the test were compared with one that puts a blank behind every mark and one that does not.

*A fault found by the test.* An earlier answer whose `tool_calls` hold no object, `[1]`, got `{}` on a line of its own: the plain writer took it for its own kind of call. It leaves these to `mt_turn` now.

*Beside it.* `tools/chat_templates.py table` stopped at the plain templates of the tests, for which it has no form, since [D143](#d143); it passes them over now.

*Checks.* T-DNTOOL has a template of this kind, with a BPE vocabulary and with an SPM one, through all that Nemo's goes through: prompts, answers cut in every place, the grammar. The finder has 16 more templates that must not get tools. All 41 checks of `make check-nomodel` passed on the server. The AArch64 port has the same change, neither assembled nor run: the machine for it was in use.

**Faults put in on purpose.** 8 wrong versions of the changed code, one at a time; T-DNTOOL saw each.

**Review.** One fresh reviewer: some 4,440 random conversations with this template on three kinds of tokenizer, none other than jinja2's; 1,800 requests with 45 other templates, the same tokens as before the change; the bound of the queue held by at least 116 tokens in 400 of the worst bodies for each vocabulary. No fault in the program. Three in the finder: it took a template with ids of any length, one that writes the tools before every question, and it ended with an exception at one with a second list. No published template is any of these. All three are closed, each with a template that must be refused, and the test of the grammar now runs for this form too.

*Not as the template has it.* The template also takes the role `tool_results`, which the server answers with status 400 as with every other model; and `tools: []` is no tools here, where the template writes a broken list.

**Not done.** No file with this template was run with its own weights. Nothing was timed.

<a id="d153"></a>**D153 - The published chat templates looked for once more: 69 more, most of Qwen3.5 to 3.8 and others (2026-12-31, on request: go on with the open topics).**
A template is known by its hash, so a file whose template has one letter changed is refused though its prompt is the same. The table was last filled from a list of public files in the steps from [D117](#d117) to [D146](#d146), and since then many files of Qwen3.5's successors have come.

*What was measured first.* The 15,000 most downloaded public GGUF repositories, on 2026-12-31. Of those whose architecture the program runs:

| | Repositories | Downloads |
|---|---:|---:|
| The template is known | 5,036 | 195,512,976 |
| It is not | 789 | 23,083,406 |
| The file has none | 754 | 11,015,983 |

The 789 have 345 templates.

*What was done.* `tools/chat_templates.py table` tried the 345 with every form the server has. 46 fit one without any change of the program: 225 repositories with 8,991,589 downloads, among them ggml-org's Qwen3.8-27B and Qwen3.6-27B and Unsloth's Qwen3.5-27B, which the server refused until now. 39 of them have tools. `tools/plain_templates.py table` took 23 more, 8 of them with tools, with 1,225,868 downloads (OBLITERATUS's Qwen3.8-27B and surya-ocr-2 the most). The server knows 667 published templates now, and tools work with 255.

*Compared with jinja2.* The 46 gave 15,180 prompts through the built program, the plain ones 6,420 with seven that the table had, none different.

*What is left:* 276 templates with 12.9 million downloads. Six are DavidAU's, of 220,000 to 243,000 characters each, choose among some forty system texts by a word in the question, and have some 4.2 million downloads together; Dirk-Qwen3.8's has 2.1 million, takes signs for the reasoning out of the texts and adds warnings to what a tool gave. Most others are Qwen3.5's with one difference each: a sentence about who the model is, a reasoning that is always closed, several system texts at the begin that are joined. A flag for each would not come to an end; this speaks for an interpreter, against which [D143](#d143) decided.

*Checks.* All 41 checks of `make check-nomodel` passed on the server.

**Not done.** None of these files was run with its own weights. Repositories behind the 15,000 most downloaded were not looked at.

<a id="d154"></a>**D154 - An interpreter for chat templates (2026-12-31, on request: go on with the open topics).**
[D143](#d143) decided against one: a language with filters, macros and namespaces, in assembly, fed with programs out of downloaded files. [D153](#d153) counted what that leaves: 276 published templates with 12.9 million downloads, nearly each with a difference of its own, and more every week, since a changed letter makes a new hash. A flag for each does not come to an end.

*What was measured first.* The 953 published templates that jinja2 reads use 229 kinds of nodes, filters, tests, methods and functions, a part of them the names of their own macros. So the language is closed, and what it must do can be compared with jinja2 on real programs.

*What was done.* `src/zzzjread.s` reads a template into nodes and refuses, with the line, what the language here does not have. `src/zzzjwalk.s` reads a request into values, walks the nodes and gives the prompt, or the words of the refusal. The command `template` does this for a file of requests, without a model. `serve` does it for a template in neither table (below); the known ones keep their forms.

- *Whose each byte is.* A client may type `<|im_end|>`. In the forms of the server the text of a message is never looked at for marks. Out of an interpreter comes one text, in which the two look alike. So every text has a second one beside it with a byte for each byte, 0 the template's, 1 the client's, and each operation that copies, cuts, joins or changes a text takes both along. The other ways were looked at and left: marks replaced by other characters before the template runs would be seen by it (`'</think>' in content` decides things), and to look for the texts of the client in the prompt afterwards is a guess.
- *Limits.* A template is a program that somebody else wrote. The nodes walked and the bytes moved, in pieces of 16, are counted together, at most 67 million for a prompt; the published ones took 687,000 at most in the comparison, for a conversation of the test. Calls and values inside one another: 1,000. Memory is taken once and emptied in front of each prompt.
- *A request is read once, whole.* The design had values that stay in the text of the request until they are asked for. A reviewer of the design found that this makes the origin of a text, a key that comes twice, and the cost of a loop hard to state, and the texts are the larger part anyway.

*Compared with jinja2.* All 276 unknown templates with 166,866 prompts: the texts and the refusals are the same (five that jinja2 cannot read are refused here too). The 810 known ones with 221,079 prompts: the same; four are not read, for a filter or a method that no unknown template has. Templates changed at random and random programs: what is left are the differences that [usage.md](usage.md#what-a-chat-template-writes) names.

*Time.* 10 to 20 ns a step: a typical template takes 1 to 2 ms for a conversation of 80 messages, the slowest published one 19 ms, and 96 ms for 320 messages.

*What the reviews found.* The first version passed all of this but for one known template, and had faults that no published template shows. `[1, 2, 3][1::2**63-1]`, spelled so that the language takes it, wrapped around and read in front of the list: a crash, or addresses of the program in the prompt. A template of 9 KB that filled the reader's room to the last node ended the program. Bytes that are not UTF-8 let a text be read past its end. A number of a million letters was converted at each use, and other loops were not counted at all, while a search in an honest text of 8,000 lines was counted for all that lay behind each line and refused. Numbers of the client, and texts that went through `strftime_now`, stood in the map as the template's. `break` inside `{% set %}…{% endset %}` was lost, and an empty `select` was false. The answers:

- *Whole numbers have 62 bits and a sign.* Each result is looked at in one place, so a sum of two, a step of a slice and an index never leave 64. jinja2 has numbers of any length; no published template came near the bound in the comparison.
- *A number that is no whole one keeps its letters, and its double in front of them.* It is converted once, when it is read.
- *A generator is a kind of value of its own.* As a list it was wrong in what a template can ask: whether it is true, how long it is, whether it can be gone through twice.
- *A template that is not UTF-8 is refused* when it is read, so that the walker may look at whole characters. `'\ud800'` in a text of the template makes such bytes behind that look, and is refused, too.
- *What a step costs* was measured for the slowest loops, and the counts were set so that no kind of loop is far from the others: 67 million steps are 0.3 to 3 seconds.

The fixes were reviewed again, and had a fault of their own: the mark that says that a number is the client's stands where a text has its length, and `namespace` of an object took each key for a text. With the client's number as a key, it was the address that was read: a crash. T-JINJA had seen none of all this. It has the cases now, and looks at the map in random programs too.

A third look found no crash. A name with a thousand dots in a filter was looked up a thousand times without being counted: 12 seconds. `int` made 0 of a number in the digits of another script, and `'\N{BULLET}'` stayed as it is written: both are refused now, since a wrong text is worse than none. One crash was found after it, by the trial of the server that is to use the interpreter: the empty text that `default` gives when nothing is named had no address, and a search in it (`in`, `split`, `replace`, `count`) read there.

*In the server.* `src/zzzjserve.s` is the form for a template that no table knows. A file with one was refused at the start before; now the template is read there and run for each request. The decisions in it:

- *The template gets no request but what the server makes of one*: messages with a role of the closed list, a text, and reasoning. What a client can send is then what the known forms take, and none of it is the template's.
- *System texts are never lost.* Many templates drop a system text that is not the first message, or stop there. Whether this one does is tried at the start, with small conversations; if so, all of them stand as one in front. Only a conversation that needs it is changed. The known forms leave such a text out where the template does.
- *The blank before an answer is measured.* Whether the answer begins with a blank that the template will put there again decides where a kept conversation can go on, and what the first letter of a decision is. The first version guessed it from the tokenizer, and the logits of the decisions with Vicuna's template were those of another letter.
- *An effort is said in a word that the template has.* Qwen3.8's refuses `high`, which most clients send.
- *No early head for a stream that waits*: status 200 would be out before the template has refused.
- *The form of the calls is tried, not looked up.* A template says only what a call looks like in an earlier answer; what the model writes is that, since it was trained with it. So the server has the template write one, with an invented tool, and looks for the text of each form that its answer side reads. Letters have to be the same: a call that differs in a blank is another form to the grammar and to the reader. The first version looked for nothing but the call, and a reviewer found what that lets through: a template with `<tool_calls>` around its calls, whose mark came to the client as a text and stood twice in the next prompt (what stands in front of a call is compared with what stands in front of an answer now, so any such mark is seen); one that loses the tools when there is a system text; and a call without line feeds, which the server opened with one. And the arguments that a template takes as a text went there with the client's own bytes: a 0xff in them, which begins a mark in the server's prompt, took the end of the turn away. A file may give the token that ends an answer the kind of a text: it was no mark then, and an answer did not end behind a call; what ends a text is a mark now whatever its kind. Without such a call, or without the tool in the prompt, a request with tools is refused, since a tool that the model does not see, or a call that nobody reads, is worse than status 400.
- *What the prompt says of a tool is the template's matter.* The known forms correct a few things that their templates do (a tool without parameters that ends the template, a list that stands there twice). Here it is what jinja2 writes, or the refusal.
- *Llama 3's calls are not among them.* They have no mark, and the code for them goes by where the tools stand in the first question, which nobody knows of such a template.

*Compared.* The 276 unknown templates in the server with small models: about 7,000 prompts of 271 of them, each jinja2's or refused by both, no crash. 150 of them have tools if the vocabulary has the marks of their calls, as the small models here had, those with 10.2 of the 12.8 million downloads; 2,400 prompts with tools, calls and results: 2,268 are jinja2's, 118 are refused by both, and 14, of one template with a long text of its own, did not fit the context of the small model. Of the other 121, 92 do not have the word `tools`, 21 write calls in other forms (harmony's is the one with the most downloads, 0.46 million in 5 templates), one puts a mark around them, and 7 write no call. The known templates with a comment behind them, so that they are run: prompts, answers, decisions and kept conversations are those of their forms, but for what is named above. That is T-JSERVE.

*On an ARM processor* the interpreter was wrong when it first ran there ([D155](#d155), *Found on the way*). `src/` was right; `tools/a64/port.py` translated two things wrongly, and both were in no other file:

- *A routine that is called and is also a case of a table of jumps.* On x86-64 a routine that is jumped to finds the return address where a called one does. Here it is in `x30`, and a routine that calls others begins with `PUSH x30`. A jump to such a routine's name, from code that has pushed `x30` already, was always led behind that `PUSH`, or took the address off the stack first; an entry of a table (`.long label - table`) did neither. So the address was pushed twice and came off once, and what ran next found the stack one place off. Two of the 139 cases of the seven tables are such routines. `.Le_list`, a list in a template: the end of `jj_ev`, which had called for it, ran twice and counted `jj_deep` down twice, and below 0 that is a very large number without a sign, "calls itself too often". It is seen only at a later look at the depth, so `{{ [1] }}` alone was right and twenty of them were refused. `jj_str`, the filter `string`: signal 11, at each use. Entries of tables are led behind the `PUSH` now, and where that is not enough (the routine has none, or two jumps with different stacks share the table) the port reports it.
- *`.word`* has two bytes for the x86-64 assembler and four for the AArch64 one. The capitals and the digits of other scripts stand in such tables, so every second number read was the upper half of one, 0 for nearly all: `'ǎ'|upper` left the letter as it is, `'ħello'.title()` gave `ħEllo`, and `'୯1'|int` was 0 instead of refused. The port writes `.hword` now, and `.balign` for `.align`, which differs too and is not used.

Which fault gives which symptom was tried on the ARM processor with builds that have one of them each. `.word` was seen only when T-JINJA no longer ended at the crashes. `make check-a64` had not run on a complete port since the interpreter came in, because the port did not assemble.

<a id="d155"></a>**D155 - Fewer experts a token, as an option that is off (2026-12-31, on request).**
A pass reads the weights that all its positions share once, and the experts of each position for itself. So the more drafts a pass has, the more of what it reads are experts: a single token reads 3.74 GB, 0.68 GB of it for its experts (8 in each of 40 blocks, 2.14 MB each in the file of the service on the Ryzen 9 7950X); with 7 positions in a pass, which is about what that service has, it is up to 4.8 GB of 7.9 (an expert that two positions choose is read once). Fewer experts a token were set aside in [D112](#d112), because they change the text. Asked whether another project had an idea that is not here ([sparecore](https://github.com/AvichalKhanna/sparecore)), this was the one; it has it from a paper (Chen and Yao, [arXiv 2609.04575](https://arxiv.org/abs/2609.04575)).

*The idea.* The router gives 256 probabilities, the eight largest are taken, and their weights are these divided by their sum. Who takes only the four largest and divides by the sum of the four makes each of them louder than the model ever saw it. The paper divides by the sum of the `K2` largest while only `K1` are computed. Its figures for Qwen3.6-35B-A3B, which has the experts of this model (256, eight a token, 40 blocks), on 2,000 questions of MMLU: four experts divided by four lose 4.65 points, four divided by 16 lose 0.35, which its test cannot tell from nothing (p = 0.66). For GSM8K it is 0.60 points (p = 0.68).

*What was done.* `-e K1` and `-E K2` (`src/zzfew.s`). Without `-E`, `K2` is 16 when `K1` is below 8. The experts that are left out are not fetched, not read and not summed.

- *Off, and nothing changes when off.* `ffn` with the code before and with this one, for one, three and eight tokens and every level of kernels of the laptop: the same bytes. In `ffn` and the two bodies behind it eight places became calls of the same length; no code symbol of the 22 files of T-PLACE moved (those linked behind `src/zzfew.s` did, as that check allows), and the variables moved by whole pages. The list of T-PLACE was renewed for the inside of `ffn` and `ffn_sum`. With 2.46 and 2.47 of GNU ld the longer usage text put `.data` at another place in its page; the filler in `src/zzchat.s` is larger for it.
- *The draft block keeps its eight.* It decides only what is proposed, and it is one block of 41.
- *It is said, and refused where it would be left out.* The program names the setting on stderr when it starts. `fwd-route`, which takes the experts from a file, and the models of another architecture refuse the options (`-e 8`, which changes nothing, is taken with `fwd-route`); `-q` is passed over in silence there, which was not taken as the example.
- *The kept sequences.* A state computed with fewer experts is not the one the whole model has, so the file of `-k` carries another id for each setting, as with `-q`.
- *The installer has no word for it.*

*Not measured: neither the speed nor the quality.* By the bytes, a pass with 7 positions would read up to 15% less with six experts and up to 30% less with four, and a single token 5% and 9%. That is a bound, not a result: positions share experts, the time has parts that are not reading, and a draft that is wrong more often takes some of it back. The paper has no Turkish, no long prompt and not this model, and it shows that perplexity picks another `K2` (8) than the answers do (16), so perplexity alone must not decide here. Until this is measured nobody should serve with it. (It was measured later the same day: [D158](#d158).)

*Verified.* T-FEW, new: the step from the router to the output of the block against NumPy with 21 settings, on x86-64 with the kernels for AVX, AVX2 and AVX-VNNI and on the ARM processor. It is also the first check of `ffn`, the experts of this model's pass, that needs no model. Twenty versions with a fault each (the draft block limited too, block 39 not, the divisor over `K1`, one expert more, the id as it was and others) all fail it. An independent review found no fault in the code and one in the first form of this check: with loops that still computed all eight it passed, since the weights of the experts left out are 0 anyway, so the saving itself was not seen. It counts now which experts are computed and looks at the rows of the others. What it does not see is how many experts the two loops fetch ahead and how many activations the one in front of the last product quantizes. T-GGUF has 16 cases for what is said and refused, T-ARGS the values. Of the 44 checks of `make check-nomodel` 42 pass on the laptop. The other two fail there with the code before this, too: T-DENSE with its 14 runs of AVX-VNNI ([plan.md](plan.md)), and in the macOS build under Linux the three tests of T-DNTOOL for a stream that waits in the queue: they expect three long answers to take more than ten seconds, and on that machine they take six to ten. T-PLACE holds with GNU ld 2.46 and 2.47. On the ARM server T-FEW, T-GGUF, T-ARGS, T-PORT, T-HC, T-KEEP and T-DNCHAT pass. No check that needs the model was run.

*Found on the way:* the AArch64 build did not assemble since [D154](#d154): `src/zzzjinja.inc` has comments behind its lines, and there `#` begins none. `tools/a64/port.py` writes `a64/zzzjinja.inc` now, as it does `a64/zztpl.inc`. With that the build is complete again, and the interpreter ran on an ARM processor for the first time: it is not right there. Of the 171 small templates of T-JINJA ten are refused ("calls itself too often") and five end the program with a signal; each of their parts alone is right. It is the same without the options of this decision. The known templates do not go through it: T-DNCHAT passes there. The cause was found the same day: [D154](#d154), *On an ARM processor*.

<a id="d156"></a>**D156 - Calls whose texts stand in quotation marks (2026-12-31, on request: go on with the open topics).**

Of the 121 published templates that the server runs without tools ([D154](#d154)), two write the calls of Qwen3.5 with one difference: `<parameter=city>` is followed by `"Ankara"` and not by `Ankara`. They ask `args_value is sequence` where they mean a list, and to Jinja a text is one, so that `tojson` puts the quotation marks there. 0.13 million downloads, 15 of the 16 repositories have the first of the two.

*What was built.* The form is one more line of `jv_forms` (`src/zzzjserve.s`). The prompt needs nothing: the template writes the earlier calls, with its quotation marks. In an answer both are read, since the model was trained without them, before somebody changed the template, and sees them in the calls of the conversation: a value that is a whole text of JSON is that text (`dh_type`, `src/zztool.s`), and any other is what it is with Qwen3.5's form. The grammar takes both already, a value being any text where the schema allows a string.

*What it costs.* A text that has quotation marks of its own around it loses them, if the model writes it without the others. With every other template it keeps them, as before.

<a id="d157"></a>**D157 - Answers with channels (2026-12-31, on request: go on with the open topics).**

Five of the templates that are run since [D154](#d154), 0.46 million downloads, all of llm-jp's models and what was made from them, are of the kind that gpt-oss has (harmony). An answer has parts there, each behind a header that names its channel: `<|channel|>analysis<|message|>` and the reasoning, `<|end|>`, then `<|start|>assistant<|channel|>final<|message|>` and the text. The server took what the template writes behind an earlier answer for the end of one. That is `<|end|>` here, which closes the reasoning, too: a client would have got the reasoning with its marks, and never the text.

*What was built.* At the start the server looks at what the template writes in front of an earlier answer (`hy_begin`, `src/zzzjserve.s`). Where that is the header of the channel `final`, and its marks are tokens, each token of an answer goes through `hy_take` before anybody asks whether it is an end. `analysis` is reasoning, `final` and `commentary` are text, headers and marks go to nobody, and `<|end|>` ends the answer, but not behind `analysis` and `commentary`. llm-jp's models write a blank behind every mark (`<|channel|> analysis`), as llama.cpp's reader for them says: blanks in front of a word of a header are left out, and one in front of a text where the tokenizer puts one there or the header had one. An answer that begins with no mark, nor with `to=` as a header may, is text, without the white space in front of it. The prompt ends with `<|start|>assistant`, so the model chooses the channel; for an answer that must be JSON and for a decision the prompt goes on to the text of `final`, since neither has reasoning.

*Not built.* The calls of these templates (`to=functions.NAME`): a request with `tools` is refused as before. Of three files whose first bytes were read one has the tokenizer SPM (`llm-jp-4-33b-thinking`), one has `t5`, which the server does not have, and one does not name it in front of its tokens. A prompt that opens a channel itself is read as one that opens `final`; no such template was found. No model with such a template was run.

<a id="d158"></a>**D158 - Fewer experts a token, measured: six or four with `-E 8` (2026-12-31, on request: "stop it and measure").**

[D155](#d155) built the options `-e` and `-E` and measured neither what they give nor what they cost. Both were measured on the Ryzen 9 7950X, with its service stopped for 70 minutes, with six and with four experts, each with the divisors 16 and 8. The runs are in [the record](machines/ryzen7950x.md#fewer-experts-a-token).

| | Eight experts | `-e 6 -E 8` | `-e 6 -E 16` | `-e 4 -E 8` | `-e 4 -E 16` |
|---|---|---|---|---|---|
| Written, tokens/s (two runs) | 33.2, 33.3 | 37.3, 37.1 | 37.2, 37.5 | 38.9, 38.8 | 39.6, 39.5 |
| Against eight | | **+12%** | +12% | **+17%** | +19% |
| Right, of 210 questions | 201 | 202 | 196 | 201 | 186 |
| Of these, arithmetic in steps (90) | 84 | 84 | 77 | 85 | 70 |
| Became wrong, became right | | 4, 5 | 11, 6 | 6, 6 | 18, 3 (p = 0.0015) |

*The divisor decides the quality, and the paper's is the wrong one here.* With four experts, `-E 16` gets 15 answers fewer right than `-E 8`: of the questions on which the two differ, 4 go to 16 and 19 to 8 (p = 0.003). With six it is 3 and 9 (p = 0.15), the same way. The model was trained with weights that add up to 1 over its eight. Divided by the sum of eight they are the ones it knows, less those that are left out; divided by the sum of sixteen every one of them is quieter than it ever was. That is an explanation and was not tested. The paper found 16 best with multiple choice questions in English; here the harm shows in arithmetic in steps, in Turkish, where one wrong step makes the answer wrong, and hardly in the short answers (117 of 120 with eight experts, 116 to 119 with the others).

*What it does not say.* 210 questions cannot see a small loss. For `-e 6 -E 8` the 95% interval of the difference is -2.3 to +3.3 points, for `-e 4 -E 8` -3.2 to +3.2, and for the arithmetic alone about 6 points either way. Another 40 questions were left out of the table, because their limit of 10 tokens cut most answers off: of these, eight experts get 12 right, `-e 6 -E 8` 12 and `-e 4 -E 8` 6 (8 lost, 2 gained, p = 0.11), so four experts may still cost something where the answer has to come at once. Long conversations, program text, calls of tools and answers of more than 160 tokens were timed at most, not judged. The text is another one in any case: none of the 14 long answers is the one of the whole model.

*The gain is below the bound of D155.* That counted bytes for passes of 7 positions: up to 15% less to read with six experts and 30% with four, which would be 18% and 43% more tokens. Single tokens, shared experts and what is not reading take their part. The draft block, which learned from the whole model, guesses as well as before: 63% of its drafts are right with eight experts, 64% with `-E 8`, 65% and 66% with `-E 16`.

*What follows.* Both options stay off. Who wants the speed should write `-e 6 -E 8`, both of them: without `-E` the program still takes 16. To make 8 the default is a change of the program and was not part of this measurement ([plan.md](plan.md#needs-the-model)). Nothing was put into the service.

*Added the same day: `-e 6 -E 8` is not for the service.* The checks with the model were to pass before it went there. T-AGAIN, T-DECIDE and T-PART do; T-SRV fails in one case, and the cause is the model with six experts: "Say the word yes." is answered with "I cannot say that word. As an AI assistant ...", with or without another request beside it. Of 42 commands of one line it gets 38 right where eight experts get 40, the two lost ones both short orders in English, and none is gained ([the record](machines/ryzen7950x.md#fewer-experts-a-token)). The 210 questions above did not show this: they ask for knowledge, sums and classes, and none is a bare order. The case of T-SRV stays as it is; the service stays with eight experts.

*And `-e 7 -E 8` neither.* Measured the same day in a window of its own: 37.2 and 37.6 tokens/s against 36.5 and 36.5 with eight experts between them, 2 to 3% more. It gets 199 of the 210 questions right (201), and of 102 short commands, 60 of them new, it follows 68 to the letter where eight experts follow 71 and six 64; in every one of these differences eight experts are the better ones. That is too little speed for answers that get worse. In that window eight experts wrote 10% more than in the one of the table above; the numbers of two windows are not to be compared, and the 12% of six experts hold for the first.

<a id="d159"></a>**D159 - An option that keeps the weights in memory: `-w` (2026-12-31, on request: "add it to the repository, off").**

The service on the Ryzen 9 7950X loses more time to its memory than any setting measured there gives ([the record](machines/ryzen7950x.md#where-the-service-loses-its-time)): while the processors waited for the disk for more than 30% of the time, its requests took ten times as long as usual. The experts, 21.9 GB, are pages of the mapped model file. The system may drop them whenever another program asks for memory, and a pass reads them from the disk again. [D111](#d111) asks for them early, once they are gone. This option does not let them go.

*What was done.* `-w` (`src/zzlock.s`). Behind the loading the program calls `mlock` for every matrix, the copied ones and those in the mapped files, in both passes.

- *Off, and nothing changes when off.* One comparison behind the loading. No code symbol of T-PLACE moved.
- *Not the lookup tables.* They are 11.8 GB, and a token reads 17 of their rows. With `-P` their copy is locked, since whoever asks for both wants no read from the disk. The states of the conversations are not weights and stay as they were; a container without swap keeps them.
- *A refusal does not end the program.* The option makes a server steadier, it does not make it right, and a server that does not start is worse than one that is slow at times. The program says on stderr what is missing, gives back what it had locked, and runs as without the option. So whoever turns it on has to read the first lines of the log: "weights that stay in memory: 23,000 MiB" or so is what it says when it holds.
- *It looks before it takes.* What is locked cannot be taken back by the system, which then ends a program. Past the limit of a container `mlock` returns no error: the program itself is ended, without a word. So `lk_fits` asks first, with 1 GiB to spare, whether the machine has what is read from the file (`MemAvailable`), and whether every limit of the control group of the program and of those around it holds that beside what the group has by then, of this program and of all others in it: `memory.current` less what the system can drop (`active_file`, `inactive_file`, `slab_reclaimable`), and what is in the swap. The first version used the look of [D111](#d111) (`wk_room`), which was made for reading ahead. The independent review showed that it is too weak for this: it does not see the limit of a systemd service, nor the copies of `-P`, and a driver with 7 MiB under a limit of 4 was killed. The second counted the memory of this program alone, which is wrong where others share the limit; the review found that too.
- *What it does not see.* It is a look at one moment. The conversations of a server grow afterwards, up to 15.7 GB of private memory with `-c 8` on that machine, and they are not in the sum. Nor is what the other programs need later. Limits of control groups of version 1 are not read. Under a limit with swap a page that was written out and is still in memory counts twice, so the program may refuse where there is room; it does not lock where there is none for that reason.
- *Asked for as a whole first.* `mlock` alone brings a matrix in a piece at a time; `wk_ask` asks for all of it before.
- *Not in the macOS build,* which says so. *The installer has no word for it.*

*The other way.* `INFERASM_MEM=copy` puts all matrices, 24.4 GB, into private memory. In a container without swap the system cannot drop that either, without a new option and without the right to lock. The limit of the container has to hold it and the conversations as well. With swap it does not hold, and the file's pages are read once more beside it at the start. It was not tried on that machine.

*With the whole model*, on 2027-01-01 on the Ryzen 9 7950X with its service stopped ([the record](machines/ryzen7950x.md#option--w-with-the-whole-model-2027-01-01)). It holds: 23,651 MiB locked with the service's options, the same texts, and T-AGAIN, T-SPEC and T-SRV pass with it. In a quiet hour it gives nothing, as expected: 39.9 tokens/s with it and 39.8 without, five runs each, and no run read a page from the disk again. The start takes 2.7 s and not 0.6. The other programs are left 9.6 GiB of memory and not 30.3.

*Not measured: what it gives in busy hours.* What it should save are the 3 to 10 times as long requests of those hours, and that has to show in the service itself. So has what it costs the other programs then. Both are decisions of the machine's owner. With the owner's word the service had the option twice as a trial, on 2027-01-01 and on 2027-01-02, 27 hours together. One request came in that time, in a quiet hour, so this is still not measured ([the record](machines/ryzen7950x.md#the-ninth-time-2027-01-02-d192-d193)).

*Verified.* T-LOCK, new, asks the system which pages are locked and not the program: the routine on seven tensors in 28 settings, ten of them under a limit of the memory (`systemd-run --user`) and seven with files of a control group that the check writes, and the program with three small models, on x86-64 and, but for those seven, on the ARM processor. Thirty-six versions with a fault each fail it: nothing given back after a refusal, the lookup tables locked too, a call forgotten, a limit not read, the memory of others not counted and so on. Several passed an earlier form of the check, three of these found by the review, and the check got a part for each. One such part found a fault that was no trial: `active_file ` was found inside `inactive_file`, and one of the two was taken off twice.
<a id="d160"></a>**D160 - Tool calls in channels (2026-12-31, on request: go on with the open topics).**

[D157](#d157) read the answers of the templates with channels and still refused their tools. Five published ones, 0.46 million downloads, all of llm-jp's models and what was made from them, write a call as a message of its own: `<|start|>assistant to=functions.NAME<|channel|>commentary <|constrain|> json<|message|>{…}<|call|>`.

*What was built* (`src/zzzjserve.s`).

- *The form* is not in `jv_forms` but learned from the template's own words (`hy_learn`): the header around the name of the invented tool, from the role to `<|message|>`. That covers the name behind the role and behind the channel, with `<|constrain|>`, with a word alone and with neither. `<|call|>` has to be a token, and the prompt has to end in a header, since a call begins there.
- *An answer* (`hy_take`): a header that says `to=functions.NAME`, behind the role or behind the channel, makes the message a call. It goes to the reader of Mistral's form 9 as `NAME[ARGS]{…}`, so everything behind it, the ids but for their shape, the check of the arguments and the stream, is what it was. A call that is cut or whose arguments are no object is text, with `to=functions.NAME<|message|>` in front. A header for anybody else is that of a text.
- *The grammar* (`hy_tok`, `hy_feed`, `hy_byte`) follows the header while the model writes it: the names of the list, `commentary` or `analysis`, `<|constrain|>` once or not at all, and words of 32 bytes at most with their blanks. What stands in front of ` to=` in the header of a first call is not held. Behind the arguments `<|call|>` may come or `<|end|>` with another call, which may name its tool in either place again.
- *A call that must be made* (`tool_choice`): the prompt goes on with the header as the template writes it, up to `to=functions`, or up to the arguments where the tool is named.
- *One call.* The templates of llm-jp write the first call of a message and drop the others. The server tries that at the start with two (`hy_single`), and an answer ends behind its first call then: a second one would be missing in the next prompt, and its result would stand there without it.
- *The reasoning* of an earlier message goes to such a template as `thinking`, too, which is the name it asks for. Not beside a text in a message with calls: there these templates refuse both together. The text is what they keep, as the reasoning.

*Compared with jinja2.* The five templates in the server with small models, 256 prompts each, with tools and calls of every kind of T-DNTOOL: 240 the same, 16 refused by both (a result with no call in front). With tools that have no description, which all five templates ask for without looking, both refuse. With the 152 of [D156](#d156) 157 of the 276 templates have tools.

*Review.* Two fresh reviewers. In the code: behind a first call the grammar did not allow the name behind the channel; `<|constrain|>` could come again without an end; a text that followed the arguments with no header of its own was read as a second call when nothing holds the calls to the list; and a template whose prompt opens a text would have got tools it can never call. All four are corrected. In the tests: most rows for what the grammar refuses would have passed without it, because they asked only that what comes out is a call. They now ask for one answer, token by token, of a model that wants the wrong token most, and the same model without the grammar has to give another (but for one of the 37, where the named function leaves the grammar on). Of 48 versions with a fault each the rows see all but two: without the check for a request without tools in `hy_whom` nothing changes that a client could see, and a grammar that takes any letter in the place of the `a` of `analysis` has no row.

*A page of variables.* The linker puts `.data` where the variables behind it end, so their number decides in which place of a page it begins. With 600 bytes for the header `.data` moved by 2,976 bytes, and T-PLACE failed. With 1,024 it lies where it did ([agent-engineering.md](agent-engineering.md#verification)).

*Not built, and not known.* With `tool_choice` `none` a model that calls all the same is not kept from it (its mark `<|call|>` ends an answer, too): the arguments come as text. A tool whose name has a blank, a `[` or a `<` cannot be written in a header: the calls of such a request are not held to the list. No model with such a template was run, only small ones made for the checks.

<a id="d161"></a>**D161 - An answer is held to its JSON schema (2026-12-31, on request: go on with the open topics).**

Since [D33](#d33) a request with `json_schema` got an object, any object. Clients that send a schema build on it, and the answer looked as if it had been kept to. It concerns every model, the one in the service too.

*What was built* (`src/zzzschema.s`; [architecture.md](architecture.md) has how it works, [usage.md](usage.md#limits) which words are kept to).

- *Asked at the time, not compiled.* llama.cpp writes a grammar from the schema and holds the answer to that. Here the schema stays what it is, as nodes, and one byte is a question to the places the text can be at. So properties may come in any order without a rule for each order, and a schema that refers to itself needs nothing.
- *Every way that is kept has an end.* The sampler gives one token after the other and takes none back. If a byte is let through behind which nothing can come, the answer hangs there. So a comma needs something that may follow it, a digit needs a number within the bounds that begins so, and a container needs a value that fits into the 32 levels JSON is read with. A schema that no value fits is refused before the prompt is read.
- *What is not kept to is not refused.* `pattern`, `format` and a few more are passed over in silence, as a client expects of a server that does not know them; the list is in the documents. A schema that is broken, or whose parts cannot be put together, is status 400.
- *Closed objects.* With `properties` and no word about `additionalProperties`, JSON Schema allows any others. llama.cpp allows none, which is what most authors of such a schema expect. The same here, and with `"properties": {}`, too, where only `{}` comes.

*Two requests at a time.* The big model's server runs two, and all that belongs to a request is exchanged when they take turns (`fbss`, `src/fiber.s`). The first form had its variables with those of the other new files, which serve one request at a time: two answers with a schema each would have been mixed up. No check with one request can see that. T-STUB now has pairs with different schemas, each compared with the answer it has alone.

*Found by the check.* Of the faults of the first form, all found by T-SCHEMA before anything else ran: a listed value that is an array ended behind its first number; a bound of 0.3 was read one bit too high, so 0.3 itself was refused (`js_num` is not exact there; bounds are now read as digits and divided once); `"type": "integer"` let a listed 7.125 through; `items` in one part of an `allOf` and `prefixItems` in another counted as one list; and a property that two parts describe let a comma through behind which no name could come.

*Found by the review.* An independent review of the first form found what the check had not asked for.

- *The server could be stopped.* A schema of 18 KB that used up the room for nodes linked a property to itself, and the server went round in it for ever. One of 243 KB, a tree of references to one large object, took 30 to 47 s before the answer began; one of 7 KB with 1,000 choices beside 1,000 listed values took 18 to 20 s for the first token. Nobody else is served meanwhile. Now nothing is linked once the room is out, the bytes looked at and the listed values have limits, and the bytes that may come next are looked up once instead of for each token of the vocabulary.
- *Numbers without an end.* Whether a number can still get within its bounds was asked of the interval between them, not of the numbers with at most 15 digits in it. With `minimum` 0.999999999999995 an answer could begin with 0 and find no end. It is now asked of whole numbers. Bounds beyond 10^14 were dropped in silence; those that no number of 15 digits meets are now refused. A bound such as 1e-7 was one bit off.
- *`additionalProperties` in one part.* It was applied to what all parts of an `allOf` describe together, which lets through what JSON Schema does not. It now speaks of the properties its own object does not describe.
- *Smaller ones.* A property that three parts describe was refused. `exclusiveMinimum: true` and counts that are no numbers were read as something else. An integer list lost 1.0 and 2e0. `patternProperties` with `additionalProperties: false` allowed no name. One character written as two `\u` counted as two. A stream that waited was told 200 before its schema was refused. A schema with bytes that are no UTF-8 left an answer no byte to go on with.

For each there is a test now, and with each correction taken back T-SCHEMA or T-STUB fails, but for two guards that stand twice. The filter by first bytes had a fault of its own, found when the check began to ask each token both ways: in a listed `[1, "a"]` the blank is text, and what comes behind it need not have been possible before it.

*Found by the second review.* It looked at the corrections, and found that the server could still be held up, in other places than before.

- *What was not counted.* `additionalItems`, or `exclusiveMinimum: true`, thousands of times in one object looked the object through each time: 9 to 29 s for a schema of 34 to 240 KB. One property thousands of times in an object made thousands of entries, 15 s. The records of other properties were gone through for each property of each member of a choice, 5 s. Each is now done once or counted.
- *One token in the middle of an answer.* Each byte compared all that was there with every name or value, in each of 64 readings, and tried each member of a choice: 7 to 16 s for one token. Counting does not help there, since an answer cannot be refused halfway. Names that begin alike are bits now, listed values are sorted, a member says with which bytes it begins, and the state behind the first byte is kept.
- *The first token.* The filter by first bytes never worked for it, since the state was made anew with each question: 2 to 3 s. T-SCHEMA now asks that the filter is reached there too.
- *Wrong answers.* A recursive definition of which two parts describe the property it is in was refused. A pattern and a schema in `additionalProperties` were both asked of each name. Bounds with 16 to 18 digits were rounded twice, so 9.2 passed for a minimum of 9.200000000000001; now 15 digits are read and whether there was more.

*Found by the third review.* What was done for one token was small for each schema tried, but it had no bound, and other schemas were found.

- *Tokens again.* 3,900 listed values as members of a choice, in 64 readings, took 28 s for one token; names that begin alike 7 to 13 s; the same with 30 arrays around it 2 s. The steps for the tokens at one place are counted now. An answer cannot be refused halfway, but it can go on: when too much was done, only the tokens of one byte are taken of those that are left. Which bytes may come is known by then, so this costs nothing, and as every byte that may come has an end behind it, so has the answer. It is the choice of the model that suffers, at such a place only: of 150 schemas made at random, asked about with the vocabulary of T-SCHEMA (below) at 417 places, half of the places need no more than 11,000 steps and the worst one 10 million, of 24.
- *The nodes again.* Blanks inside `additionalProperties`, read once for each property of each member of a choice, 42 to 46 s; the comparison of what is the same in two parts, 1 to 2 s; a count written as 1e-400, a thousand times, 1 s. Whether a schema says anything is asked once now, the comparison is counted, and counts are read as bounds are.
- *Definitions that lead to each other.* From 31 to 127 of them, by how they were linked, were taken for one that never ends, because each was made inside the one before. Now what is still to be made stands in a list, and only references and choices without a value between are inside each other (256 of them).
- *Smaller ones.* `items` in two parts of an `allOf` were refused, and hold together now. A `$ref` with `%00` in it found a name that ends there. Two faults put into the code on purpose went unseen by T-SCHEMA; it has a schema for each now.

*A last look* by a fresh reader at these corrections found one wrong answer: `items`, then an `allOf` with `items` of its own, then `prefixItems` was taken, and the first items were not held to the `items` of the other part. In another order of the keys it was refused, as it is now in each. A `$ref` found a name of the schema that goes on behind a `\u0000`, too.

All schemas made for the three reviews are ready or refused within 0.1 s, and a token takes at most 0.11 s (30 arrays in each other around an object with 64 readings; most take below 0.01 s). Measured on a laptop with vocabularies of 150,000 and 248,000 tokens, with nothing but the sampler. These are the schemas that were tried; what holds for others is the number of steps. T-SCHEMA has the worst of them with a limit on the time, and asks about a vocabulary of its own, of 328,000 tokens, whether the tokens taken are the right ones on both sides of the limit. Of the versions with one counter taken out, it does not see those where another counter ends the same schema: for the order of listed values, for what holds together, for the least depth, and for the members of an object that a comma may lead to.

*Not built.* The words above. The values of tool calls are still held to their type only ([plan.md](plan.md)). The cost for a token was not measured on a model.

<a id="d162"></a>**D162 - The arguments of a call in JSON are held to the schema of the tool (2026-12-31, on request: go on with the open topics).**

[D131](#d131) held a call to the names and the types of its tool. An `enum`, a bound or the fields of an object inside were the model's own matter, and a client that builds on its schema got a call it had to refuse. llama.cpp holds the arguments to all of it. With the nodes of [D161](#d161) that was mostly a matter of asking them.

*What was built.* The `parameters` of each tool become nodes when the request begins, and from the brace that opens the arguments to the one that closes them each byte is asked of these ([architecture.md](architecture.md)). What is kept to, and what is not, is what holds for an answer with a schema. So an object inside with `properties` and no word about others is closed, and `"type": "integer"` no longer lets `-3.5e+2` through.

- *A schema that cannot be kept to is no error.* For an answer it is status 400. A tool list comes from programs that did not write it for this server, and one odd tool of thirty should not end the request. The arguments of that tool alone are held to the names and types, as before. A tool that no arguments fit is treated in the same way.
- *One room.* All tools of a request share the room and the steps that one schema has, so a long list cannot hold the server up for longer than one schema can. A tool that finds no room falls back to the types.

*Found by the check.* T-SCHEMA asks every schema and every text it has a second and a third time, as the arguments of a tool and as its one parameter. No wrong byte was let through or refused in the first form. It took more steps, though: thousands of tokens begin with the same byte, and each worked out the state behind it again. That state is kept now, as in D161.

*Changed for clients.* A model that wants to write what the schema of a tool does not allow cannot. Before, the call came and the tool refused it. T-DNTOOL has a tool with an `enum` behind a `$ref`, an object with a bound and an array with a length of its own, for every form of calls in JSON.

*Found by the review.* No fault in the program, two in the checks. The random answers of T-DNTOOL never called one of the tools, since they seldom wrote both of its keys. No list had a tool whose schema cannot be kept to beside one whose can: without the line that forgets the first one's error all behind it fell back to the types, and nothing said so.

*Not built.* The calls in XML, and with them those of the language model: a text stands there without quotation marks, and its end is another one. They are held to the types, as before (since [D163](#d163) to the schema). The keys may still come in any order. The cost for a token was not measured on a model.

<a id="d163"></a>**D163 - The values of a call in XML are held to the schema of their parameter (2026-12-31, on request: go on with the open topics).**

[D162](#d162) left out the calls in XML, which are those of the language model, of Qwen3.5, Qwen3-Coder, MiMo, MiniCPM5 and Granite 4.2. There a value was held to its type ([D37](#d37)), so `<parameter=days>` took -4 where the schema said `"minimum": 1`.

*What was built.* Each parameter has a node of its own, made from its part of the schema, and each byte of its value is asked of that ([architecture.md](architecture.md)). Around the values nothing changed: names, order and `required` are the reader's.

- *A text is asked about as JSON would write it.* It stands without quotation marks and may have line feeds in it. The nodes know texts of JSON only, and the values of an `enum` are kept in that form, so the reader puts the quotation marks and escapes in between.
- *What may be the end waits.* `</par` may be text or the end of the parameter. These bytes are held back, and may come only while one of the two is possible.
- *A text that is too short is not ended in vain.* A model that writes less than `minLength` writes the end behind it. That would be text, and the model would go on as if the parameter were over. So from `</param` on it does not come before the text may end. No listed value is lost by that, since those with `/param` in them are not held.
- *One parameter falls back, not its tool.* In XML the values stand apart, so one with a schema that cannot be kept to is held to its types alone.
- *What a type says is not made twice.* Most parameters name a type and a description. The reader held those already, so they get no node and cost nothing more. `"integer"` gets one: `-3.5e+2` and `7.0` do not come any more.
- *The types come from the node.* A `$ref` to an object had every type before, and was sent to the client as a text. It is read as JSON now.

*Held to the types, as before:* a value that may be a text or something else than a text or null, since only its end says which it was; every text when the schema has `/param` or `]]>` in it, or an escape that could hide them, since a listed value with that in it could not be ended; and every text with a template that writes it in quotation marks ([D156](#d156)). What `parameters` says of several values together is not looked at.

*Found by the check.* T-SCHEMA asks every schema and text in four ways more. In `<![CDATA[` a text such as `a]]` could not be ended when just one more character was due: the two brackets waited for a third, and the case that the first is text and the second begins the end was missing. T-JSERVE showed a fault of [D161](#d161): with `"properties": {}` any property came, where llama.cpp and [usage.md](usage.md#limits) let none. It is corrected there.

*Found by the review.* A fresh reviewer, with a fuzz of its own (178,000 questions for each of 6 seeds, none answered wrongly) and the program of T-STUB with the grammar of the language model. No check had run that way, and two faults were in it. A request with tools behind one with a schema for its answer was held to the types only, for a flag of the one before was still set. And what the client got ended at the first `</parameter>`, not where the grammar had ended it: a text with that in it came cut, and the parameter behind it twice. Three more were smaller: `null` and a byte 0 could not be ended; a name written with an escape (`"g\u00fcn"`, as Python writes it) fell back to the types; and the search for `/param` was made for each parameter, 6 s for a request of 15.5 MB, where it is once for a tool now, 0.7 s. T-STUB has the group `tool_values` for all of this, and finds each of these faults in the version before, but for the time. A number whose parameter has a name with an escape came as a text with the language model ([D130](#d130), known limits); it is a number now.

*Found by a later review.* A list that has a parameter twice moved the schemas of those behind it by one with MiMo and MiniCPM5: there the table of the grammar has one entry for both, and the schemas were given out by position. They are given out by name now, and the last of the two holds, as its types do. T-DNTOOL has six requests with such lists.

*Changed for clients.* A value that the schema does not allow does not come. With the language model a text may have `</parameter>` in it where the call is held to the grammar, as with the small models since [D130](#d130); before it was cut there. With a tool list that does not fit the grammar it still is.

*With the language model*, on 2027-01-01 on the Ryzen 9 7950X (`194b42d6642f728c`): four tools, each asked for what its schema does not allow (-4 days where 1 to 7 may be, twelve pens where ten may be, a colour that is not listed behind a `$ref`, a title of one letter where five are the least). Every call fits its schema, and four at a time are those each gives alone. Three are what one would want. The fourth shows the price of holding a text that the model wants to end: it may not write `</parameter>` behind `x`, so it wrote `</ parameter>` and what follows as text, and the title is `x`, a line feed, and that. It is as long as the schema asks, and no title. A client that gives a `minLength` should know it ([plan.md](plan.md)).

*Not measured.* The cost for a token. The checks are without the model. In `gen.s` a few instructions of `tg_byte` begin elsewhere, and no file changed its length, so `tests/place.txt` was written again.

<a id="d164"></a>**D164 - A tool that is held to its types only is reported on stderr (2026-12-31, on request: go on with the open topics).**

With [D162](#d162) and [D163](#d163) a tool or parameter whose schema cannot be kept to falls back to the names and types, so that one odd tool does not end the request. Nobody was told. Who runs the server and sees a call that breaks its schema could not know whether that is a fault or this.

*What was built.* One line a request, with how many fell back, which is the first and why ([usage.md](usage.md)).

- *No names in it.* They are the client's. The log of the server has had numbers only, and a name could be long or have anything in it. The place in the request's list says as much to who has the request.
- *Only the first with its reason.* A long list behind a full room falls back tool by tool for the same reason, and a line for each would hide what is new.
- *Not in the answer.* A field that the protocol does not know helps no client that exists, and a request that worked before still works.

*Found by the check.* Of five faults put in by hand four were found. The fifth, the line for a list that does not fit the grammar, could not come at all: those requests turn off before the schemas are looked at. The question about it was taken out.

*Found by the review.* A fresh reviewer found nothing wrong with the line where it came, and one kind of parameter for which it did not come. A schema with a type that JSON does not have (`"type": "float"`, as lists written by hand have it) counted as one that only names a type, for which nothing is to be done, and was held to nothing at all. So were `false` and what is no schema. They are reported now. The reason "too large" named the wrong tool when those before it had filled the room, so it says that, too. The reviewer also saw that a parameter given twice moved the schemas of the others ([D163](#d163)).

*Changed for clients.* Nothing. A client that sends the same list with each request gets the server a line for each.

<a id="d165"></a>**D165 - Four requests at a time (2026-12-31, on request: "let it answer four chat requests at the same time").**

Since [D35](#d35) the server computed two requests at a time, and a third waited until one of them had ended. Now it computes up to four, `-R` says fewer, and the queue of eight stands behind them. Each request gets the text it gets alone.

*What was built.* Two of everything became as many as there are requests.

- *The statics of a request* lay in their place or in the one copy there was. They lie in slots now, one less than there are fibers, and `fb_switch` exchanges the ones in place with those of the fiber that goes on (`src/fiber.s`). What a sequence has in the model is a block of its own for each (`seq_slot`, `src/zzzseq.s`), and `model_swap` exchanges with the one `mc_at` names.
- *One pass for all that generate.* The layout of a batch says of every token which block it belongs to since [D34](#d34), so nothing in the forward pass had to change for more than two: `fwd_join` lays out up to four sequences of at most 16 tokens each, and a batch has room for 128.
- *Who goes on* was spread over `fwd_run` as a choice between this one and the other. It is one rule in one place now (`fb_pick`, `src/zzzturn.s`). First a fiber whose pass was run, because the next pass writes over its logits; then a free fiber when a request waits; then the prompts in rounds, 32 tokens for each, with eight passes of those that generate between two rounds. With two requests that is what D35 did. With more, one that generates never waits for more than one round, at most three batches, however many prompts are read.
- *The same beginning* ([D92](#d92)): a request looks at all other fibers. It waits for one that reads what it needs, or copies from the one that has the most of it. Of four requests with the same long beginning one reads it and three wait; when the reader's client leaves, one of the three reads on from there and the others wait for that one.
- *The memory of the kept conversations* gives way as before ([D104](#d104)), for what all requests that run have beyond 262,144 tokens together. That holds the caches of all, running and kept, within their former bound while the running ones have no more than 131,072 tokens times one more than `-c` together, 655,360 with the four places of the default. Four conversations near the limit of 262,144 tokens go beyond it, by up to 9.4 GB. The state sets and checkpoints of the third and the fourth request come on top of that former bound in any case, 4.4 GB for both.

*What it costs in memory.* Each further request that runs has its state sets (1.1 GB), its checkpoints (up to 1.1 GB) and its caches (23.9 KB a token). They are address space at the start, but for one state set each, and memory once so many requests have run at the same time; the states and checkpoints are then kept. A server that never has more than two requests at once pays 0.13 GB. `deploy/install` counts it: `--requests`, and without it four where they fit beside what is chosen with two, else three or two. Neither the copy of the lookup tables nor one of the four kept conversations is given up for it.

*What stays.* The models of other architectures compute one request at a time: their pass knows one sequence. A prompt batch and the tokens of others still do not share a pass.

*Code placement.* The new code is in two files behind the others, and `fiber.s`, `model.s`, `http.s`, `chat.s` and `main.s` keep their sizes with fillers. Within `fiber.s` four routines moved; `fwd_batch2` is gone from `model.s`, a filler stands in its place, and no kernel moved. The list of T-PLACE was renewed for that.

*Verified without the model.* T-STUB, which runs the real server with a model whose answer shows every token before it and every byte of its state: its cases for two requests as before (with `-R 2`), and new ones for four ([testing.md](testing.md)). T-KEEP with four fibers, T-WHOLE with four, T-INSTALL for the choice. The other checks without the model pass on the laptop too, but for two that fail there with the build before as well: T-DENSE (14 runs, infinite activations with AVX-VNNI) and the queue cases of T-DNTOOL, which need a machine that writes an answer more slowly ([plan.md](plan.md)). On an ARM machine the port was assembled, and T-KEEP, T-WHOLE, T-ARGS and the cases of T-STUB for four requests pass.

*Verified with the model*, the same day on the Ryzen 9 7950X, with its service stopped for it twice. With the build that has option `-w` too: T-SRV (two, four and five requests at once give the texts they give alone, four new ones are written at the same time), T-AGAIN, T-TWO (the ids and state checksums of two and of four sequences that share passes are those of each alone), T-PART, T-DECIDE, T-BATCH, T-SPEC and T-ISA pass. After that T-SRV was given one case more, that the four new texts are those each gives alone. It passed, but the new lines gave a name of the script another value, so that two later cases asked another question than they meant and failed; that is corrected. The run was ended before its last part, for another program that waited for memory. T-TOK, T-FWD and T-CHAT did not run: llama.cpp is not on that machine. The answers held to a schema ([D161](#d161)) and the calls in channels ([D160](#d160)) came to `main` after these runs. The build with them (`0cacf65f56faaf4c`) ran the same evening, the service stopped a third time: T-AGAIN, T-TWO, T-PART, T-DECIDE, T-BATCH, T-SPEC and T-ISA pass, and T-SRV as it stands now but for its two checks of the idle server's file, which was not written within the two minutes allowed. The code that writes it is that of the build before, which passed; in these ten minutes the machine moved twice as many pages into its swap as in those of the run that passed, which fits what [plan.md](plan.md) says of that machine but does not prove it. What T-SRV does after that file (the conversation back after a restart, the sampler with `-G`) did not run with this build. By a script outside the repository, four requests at a time with a schema each, and two with a schema beside a tool call and a plain text, get the answers they have alone, and those with a schema fit it. Without the model T-STUB has four requests at a time, each with a schema of its own: they share passes, and each answer is the one it has alone. On 2027-01-01 `main` with [D162](#d162) to [D170](#d170) ran there, the service stopped a fourth time: all eight pass, T-SRV to its end, and the file was written in some 89 s ([record](machines/ryzen7950x.md)).

*A defect that only the model showed.* The first build ended with SIGTRAP in its first pass for more than one sequence. Where `fwd_batch` gave each of two sequences its part, there stood filler now, and the code ran into it. No check without the model runs a pass for several sequences: the stub has its own. The review by reading had passed over it. `make check-place` looks for code in front of filler that goes on (`tests/fall_check.py`); it finds that place in the build of then and nothing in the one before.

*Speed*, eight requests of 200 tokens each (English, Turkish, code; temperature 0, `-s gain`, the draft block of [D85](#d85)), a fresh server for each run, tokens a second of all together with the prompts:

| At a time | Build before | This build | Each request |
|---|---|---|---|
| 1 | 34.8, 34.8 | 34.1, 34.7 | 36 to 37 |
| 2 | 44.2, 44.2 | 45.5, 46.0 | 25 to 26 |
| 4 | | 57.7, 55.5 | 18 |

Four together give 24% more than two and 65% more than one after the other (this build); each has half the speed it has alone. All eight texts are the same in every run. The process had 5.7 GB of memory of its own with four, 4.5 with two and 3.9 with one. With long contexts it was not measured.

<a id="d166"></a>**D166 - `logprobs` and `top_logprobs` of a chat completion (2026-12-31, on request: go on with the open topics).**

`logprobs` was a field that nobody read: a client that asked for it got an answer without it and no word why. Decisions had theirs since POST /v1/systemone.

*What was built.* With `logprobs: true` the choice has `logprobs.content`, for each token of the content its text, bytes and log-probability, and with `top_logprobs` the up to 20 most probable tokens in its place; in a stream they come with the delta that has the first byte of the token. `src/zzlogp.s` has all of it.

- *Where a token is chosen, once.* `sample` gives every token of an answer once and in order, those that verify drafts too, so the record is made there and the drafts need no case of their own. In `gen.s` and `chat.s`, whose layout is measured, only the targets of calls changed.
- *The numbers of the model.* They are taken from the logits before the temperature, the grammar and a forbidden call. So a token the grammar forced may have a very low one, which is what a client wants to see. A probability of 0 is written as -9999.
- *Among the tokens there are.* A matrix may have more rows than the file has tokens; those are never chosen and do not count.
- *By the distance from the largest logit.* The logarithm of a probability that a float cannot hold is right, too.
- *Only content, and found by its text.* Reasoning, calls and the marks have none. Which token became content is known in no one place: a text that may be a mark or a call is held back, and is content later or never, in ten ways of writing it. So the bytes of the tokens stand one behind the other, and what is new in the content is looked for there. It ends where they end, less what is held and what of the last token was not looked at yet; else it follows what was found last; else it is found token by token from the end on. A likeness of one byte behind a gap is no proof, and such a token is left out: better none than the number of another.
- *What the server writes has none.* The empty line between two parts of an answer in channels, the begin of a call that `tool_choice` asks for, and the mark or the name that is written in front of a call that turned out to be none are not from a token of the model, or not from one that says so.
- *Without the guess.* An answer that is read together with its prompt because it is expected (`src/zzwith.s`) chooses tokens that nobody may get. That is off for these requests.
- *16,384 tokens.* So long an answer with `logprobs` may be; it then ends with `length`. The records have a fixed room, taken with the first such request.

*Found by the check.* The first version read what the request says of `logprobs` in front of the schema of the answer and left other values in two registers, so that no schema was seen and every one was accepted. T-STUB's groups about schemas showed it. Of 13 faults put in by hand seven were found at first; the six others showed what was not asked: a forbidden call, tokens of equal probability, a stop string of two tokens, a stream with reasoning, and the two ways of the guess.

*Found by the review.* A fresh reviewer asked groups of the other checks again with `logprobs` in every request. Text that had been held had no entries, or those of other tokens: 881 of 1,982 answers with the form of Llama 3 did not have the tokens of their content. The first version looked for the next record with the same token when `take_token` got one, which a held token never reaches. It is done as above now, and T-LOGP asks thirteen such groups with every run. The version before failed 577 of the 12,569 checks there were then.

*Found by the second review.* With the form of Granite 3.2 a stream whose answer begins with an H had an entry too many in front: that of the token with which the mark "Here is my response:" begins. The bytes of a token are looked at one by one there, and a stream sends each as soon as it is text, so the text of the tokens does not end where the token does. `dnc_split` says now how many bytes it has not looked at (`lp_rest`), and where a mark ends nothing in it is looked for any more (`lp_mark`). In the same way the mark that has just opened a call is not text yet. The reviewer's random answers are in T-LOGP now (`by_chance`): the same seed in a request that holds nothing back gives every token and its numbers. The reviewed version failed 85 of the 35,295 checks there were then.

*Found by the third review.* Nothing more in the program, and three gaps in the random answers. A part of them ends with a stop string now, some have a mark and text in one token, and the place of the content is reckoned from the marks and not from the end of the text.

*Found by more random answers.* With faults put in by hand the wider random part ran 15,364 checks for each, and one of them failed without any fault, too. Two more seeds later there was another. Both gave a token of the content the numbers of an equal text in front of it. A call that is ended by the mark of the next one is made in the same step in which that mark, the last token of the answer, becomes text; it got the number of the first mark. And white space behind a call is left out, but one that a stop string had left of the token behind it was looked for there. What is not held after a token is content by now or comes no more, so nothing is looked for in it again (`lp_match`). Five runs of 15,364 checks with different seeds have found none since. T-LOGP asks for both answers now. Of 40 faults put in by hand T-LOGP or T-STUB finds 31. For the other nine no answer was found that shows them: where one way of looking misses the text the next one finds it, and two are guards against a likeness by accident.

*Known and left.* Where a token of one byte stands directly in front of a mark that is left out, the tokens in front of it in the same delta may have no entry: a likeness of one byte is no proof, and the search does not go past it. It was seen with Qwen3 where a call was never closed and a stray `</think>` followed. The content is right, and the entries there are belong to their tokens.

*An older fault, found by the first review.* With `tool_choice: "none"` the sampler writes over the logit of the token that opens a call. When the same prompt comes again, these logits are the ones that were kept behind it. So the first token of the second answer had numbers in which the model cannot open a call. The logit is put back after each choice now, in `lp_sample`, for every request. No template is known with which a request that may call has the same prompt as one that may not, so no call was lost by it.

*Left out without a word.* Behind 96 MB of a response that is no stream no more entries are written. That takes tokens of thousands of bytes. An answer whose tokens have more than 32 MB of text has none from there on.

*Changed for clients.* `logprobs` that is neither true nor false, and `top_logprobs` without it or outside 0 to 20, are status 400; they were ignored. `n` still is.

*Not measured.* The time this takes with the language model: a pass over its vocabulary for each token, only for requests that ask.

*With the language model*, on 2027-01-01 on the Ryzen 9 7950X (`194b42d6642f728c`), four answers of up to 100 tokens at temperature 0 with `top_logprobs` 5: the text is the one without the wish, the entries are its bytes, the token chosen is the most probable one, and four at a time have the entries and numbers that each has alone.

<a id="d167"></a>**D167 - Three small defects of the open list (2027-01-01, on request: go on with the open topics).**

All three were found earlier, by reviews or by a new check, and stood in [plan.md](plan.md#any-machine-without-the-model).

- **A pin that was none.** A checkpoint is pinned where a new conversation parts from the one before it, so that the next one with the same system text goes back there ([D50](#d50), [D53](#d53)). A slot that was emptied kept the bit of its pin, and `ck_pin` read it as a pin one token before the start of the sequence. Where the system text ended within the first 1,023 tokens, nothing was pinned then. With the stub the second conversation with a system text of 300 or 900 bytes began at token 0 again; it goes back to 351 and 951 now. It needs a pin in another slot than the first ones, which a conversation that parts inside a long text leaves. The loop that [D108](#d108) had for decisions moved to `ck_pin0` in `src/zzsys.s`, which every request passes that pins something. `chat.s` keeps its length: a call took the place of a call.
- **A client that leaves while its prompt is read says nothing about the answers.** A short answer that is expected comes with the last batch of its prompt when the answers were kept ones two times in three lately ([D114](#d114)). A request that ended while its prompt was read (its client left, or it gave way) counted as an answer that was none, and made the server forget which one came before. After six such requests an answer was a round of its own again. `pf_feed` sees now that the answer before was counted already. Speed only; the text was right. The same held for one that left in the moment between its prompt and its first token: an answer of one token, or of none, is passed over now, where nothing was known of the answer before behind it. With that `am_begin` needs no look at whether the answer was counted already, and T-WHOLE has the rule. Passed over does not mean usual: an answer of one token still counts as one that was not guessed (`am_said`), so a server that goes over to such answers stops guessing the old one. The first version did not, which a second review found: 20 of 20 prompts carried a guess there, 12 tokens each for nothing.
- **`dequant` with fewer than 256 elements** said "out of memory", because it asks for whole blocks and there was none. It says so now (`dq_mem`; in the AArch64 port in its own `util.s`).

*Checks.* T-STUB has the groups `pins` and `left_unread`, T-DEQUANT two counts below a block. Each of the two groups fails with the build before. The group `with_prompt` has answers of one token.

*T-SCHEMA.* The jumps of `src/zzzschema.s` that no check had seen when they were turned round ([D161](#d161) to [D164](#d164)) were gone through to the end, with T-STUB beside T-SCHEMA. T-STUB sees those that read the request. One of the others was a gap: nothing asked for three parts of an `allOf` and then for two of the same, where a mistake would hold the second to the parts of the first. That is a case now. Five stay that change no answer in any case tried: two that only keep something twice, one in how a bound is rounded, which both sides of a comparison share, one that takes out properties that can have no value, which are not offered anyway, and one inside `true`, `false` and `null`, which the reader of JSON holds by itself.

*Documents.* [SPEC.md](../SPEC.md), section 14, said that nothing in it was checked by running the model, and [machines/dl360p.md](machines/dl360p.md) named the old places of the processor map and of the number of threads. Both are corrected.

*Reviewed* by an agent that had not written it. It found nothing wrong in the engine. A case of T-STUB gave a client little more than a second to leave, which a busy machine could miss; it has some nine now. Nothing noticed when the beginning of the new request was not looked at behind one that left: two system texts with an answer each are a case now. The rest were sentences here.

*Not run on an ARM processor.* With the big model the checks of the Ryzen 9 7950X pass since 2027-01-01 ([record](machines/ryzen7950x.md)); none of them asks for these three in particular.

<a id="d168"></a>**D168 - A long piece of text without a break in time that grows with its length (2027-01-01, on request: go on with the open topics).**

Since [D90](#d90) a piece of text without a break is merged as one, whatever its length. `bpe_piece` in `src/tok.s` looks at every symbol of the piece once for each rank that it merges. That is fast for a word. A million random letters have thousands of ranks, and 16 MiB, the most a request may have, took one to two minutes on the laptop and five on the first server, in which the server did nothing else.

*What was done.* A piece of more than 8,192 bytes goes to `bpe_long` (new, `src/zzlong.s`). Every pair of neighbours waits in the list of its rank. The lists are gone through from the lowest rank, which a map of bits gives in 128 steps at most, and a merge looks only at the two pairs beside it. The lists are in no order. That matters only where two pairs of a rank share a symbol, which is so in a run of the same symbol, and a run is merged from its left end in one go. The ids are those of before for every vocabulary, also for one in which a merge makes a pair of a lower rank than its own.

| One piece of random lower-case letters | Before | Now |
|---|---|---|
| 64 KiB | 0.19 s | 0.07 s |
| 256 KiB | 0.93 s | 0.09 s |
| 1 MiB | 5.24 s | 0.19 s |
| 4 MiB | 55.7 s | 0.79 s |
| 16 MiB | 314 s | 3.5 s |

Measured on the first server beside its service and the checks (load 30 to 55), one thread, with the vocabulary of a Qwen3.5 file: the whole time of a program that reads the vocabulary and the piece. The last two of the column "Before" were taken half an hour earlier than the rest. In a run of one letter both take the same, 1.2 s for 16 MiB.

*The limit.* The tables of `tok.s` hold 65,536 symbols, and the new way began there at first. Pieces of 8,193 bytes took 5.2 ms each before and 2.5 ms now, those of 65,536 bytes 125 and 7 ms. So it begins at 8,192.

*Memory.* 12 bytes for each byte of the piece and at most 2.4 MB, where it was 9 bytes. They go back when the piece is done. As before the program ends when the system refuses them.

*Placement.* In `tok.s` a call became a jump of the same length and a call that is not needed any more became five bytes that do nothing. T-PLACE passes with its list as it was.

*Checks.* T-LONG (new, without a model) gives some 4,000 pieces to both ways and compares the ids, holds 300,000 bytes to the definition, asks that 4 MiB take less than six seconds, and that the memory of a piece goes back. It sees each of the 34 conditional jumps of the file turned round. T-TOKFILE has its long texts around the new limit now; its recorded checksum changed for that.

*Reviewed* by an agent that had not written it. It found no wrong id. The time part of T-LONG had a vocabulary whose merges hardly occurred in its text, so the old way would have passed too: it takes 29 s now where the limit is six. The lowest rank was looked for in a table of 524,288 places, and a file with its merges in an order that no trained one has made that search start again and again: 487,000 bytes took 9.2 s there, 0.08 s with the map of bits. Nothing noticed when the memory of a piece was kept. Some comments and a number were wrong.

*Not run.* A long piece with the big model (its checks pass with this build, but have none), and on an ARM processor: `a64/zzlong.s` is written by `port.py`, and the call in `a64/tok.s` by hand.

<a id="d169"></a>**D169 - The sampler against its definition (2027-01-01, on request: go on with the open topics).**

Until now only greedy choices were compared with anything. What a request with a temperature gets depends on `sample` in `src/gen.s`, with its scan of eight logits at a time, its list of the k largest, three cuts and a draw, and no check looked at it by itself. T-SAMPLE does, without a model: it links `gen.o` and `math.o` with a driver that hands over logits and settings, and holds every draw to the definition, written again with a sort and in double precision. The random state is known, so each draw has one right token and no statistics are needed.

A grammar is a table of tokens there. So the short cuts are checked too: the sampler asks the grammar only about a token that it would take, and inside a tool call looks at the first byte before. The test counts the questions.

*Found.* Nothing wrong: some 390,000 draws with four seeds are those of the definition. Two things it does were not written down. Of equal logits the lower token wins, also at the end of the list of k. And with `top_p` 1 the tail whose share is lost in the sum in single precision (less than one in ten million) is left out.

*Sensitivity.* Each of the 50 conditional jumps was turned round. 45 give another token or another number of questions. The other five choose between a short cut and the plain way, which give the same.

*Reviewed* by an agent that had not written it. At the borders of `top_p` and `min_p` the check allowed for rounding also where the sums are exact, so `>` in the place of `>=` passed. Two cases have no such allowance now, and both changes are seen.

*A check that was too slow for a fast machine.* "in the queue: the head of a stream after ten seconds" of T-DNCHAT and T-DNTOOL needs answers that are still being written after twelve seconds. A fast machine had written them by then. The clients read slowly now, 4,000 bytes in 8 ms with a small buffer, and the server waits for them: one answer alone takes 13 seconds or more on any machine. With the case as it was a single answer failed on the development laptop after 1.7 seconds; it passes now.

*Not run.* On an ARM processor; the driver goes through `port.py` like the others.

<a id="d170"></a>**D170 - Activations as bytes, with the values no model has (2027-01-01, on request: go on with the open topics).**

A product with a quantized matrix begins with `act_q8`, `act_q8k` or `act_q8kp` in `src/qdot.s`. What they do with a block of zeros, a NaN, an infinity or numbers so small that 127 divided by them overflows had been looked at when the AArch64 port was written, and no check that is kept did so: faults there passed all of them. T-ACT links `qdot.o` with a driver and compares every byte, scale and sum with the same arithmetic in NumPy.

*Found.* Nothing wrong. The reference had to learn one rule that was nowhere written: a block whose maximum is a NaN is treated like one of zeros, because the comparison with 0 calls a NaN equal. Its ordinary values become 0, its NaN and infinities -128, and its scale is a NaN. The port says the same with an instruction of its own.

*Sensitivity.* 29 changes, two operands exchanged, another rounding, a comparison that does not see a NaN, are all seen.

*Reviewed* by an agent that had not written it. The values between two bytes were none for the blocks of 256: their largest was 127.5, not 127, and rounding away from zero passed. They are now, and it fails.

*Not run.* On an ARM processor.

<a id="d171"></a>**D171 - Threads leave their cpus when one of them waits a quarter of the time, not when all wait a sixteenth (2027-01-01, on request: optimise for the development server as far as measurements support).**
The rule of [D144](#d144) set the threads free when the main thread, or the threads on average, waited for a cpu for more than 1/16 of the time, and bound them again when the main thread had not been seen waiting like that for 2 to 64
seconds. The crowd it was made for kept the main thread waiting 92% of the time. The limit itself was never measured.

**Found.** On 2026-12-31 the live service of the development server had all 24 threads free, although its main thread had waited 1.8% of its time since the start. In a measurement beside the checks of another session, which ran in
[`checks.slice`](machines/dl360p.md#checks-in-their-slice), `INFERASM_CPUS=fixed` was ahead of the rule in each of seven rounds (medians 13.9 and 15.2 s). Read ten times a second, a *bound* main thread waits 4.2% of the time there (the median;
5.6% in one look of ten), and 1 to 12% of the looks of a run are above 6.25%. One such look set the threads free, and to be bound again they needed up to 64 seconds without one. Being free costs: two threads can
get the same core, and an idle worker sleeps after 2,000 looks.

The average is the wrong measure as well. Busy programs on four cpus of workers keep those four waiting half of the time, which is 8% on average, no more than a light crowd that harms little; on one cpu it is 2%, and the old rule mostly did not see it. That one makes
a run a third to a half longer, because every product waits for its last rows (19.9 s against 13.4, two rounds each, bound).

**Now** the threads are set free when one thread, any of them, waited more than 1/4 of the time in two looks that count, one behind the other. They stay free while the main thread is over 1/4 in any look; the time to hold is as before. The counts that
decided it, bound threads, share of the looks with at least one worker over 1/4: 0 to 2% beside nothing, beside checks, beside three engines at `nice 19` and beside an engine in the slice; 8 and 12% beside 48 loops in the slice; 100% with one, two or four cpus taken. Two looks, because
single ones happen everywhere. Only `src/zzroam.s` changed, and nothing outside it moved.

**Gives**, the build before and the build with it in turn, the order drawn anew every round, Qwen3 1.7B as Q8_0, 24 threads, a prompt of 110 short sentences and 120 tokens, as a unit of the user manager as the service is; seconds for the whole run, medians and range:

| Beside it | Rounds | Before | Now |
|---|---|---|---|
| what else ran (0 to 11 processors, most of it checks in the slice) | 7 | 13.4 (12.1 to 16.3) | 13.5 (12.3 to 14.6) |
| an engine with 24 threads in `checks.slice` | 5 | 19.0 (18.3 to 19.9) | **14.4** (14.0 to 17.0) |
| 48 busy loops in `checks.slice` | 7 | 26.6 (24.9 to 28.0) | **22.3** (21.6 to 23.3) |
| three engines, bound, `nice 19` | 7 | 23.3 (13.6 to 25.5) | **15.5** (13.4 to 17.2) |
| a busy loop on the cpu of one worker | 7 | 19.2 (16.5 to 19.4) | **16.7** (14.4 to 18.3) |
| busy loops on the cpus of four workers | 7 | 17.8 (15.3 to 18.8) | 16.6 (15.4 to 21.0) |
| three engines, bound, the same priority: a bound main thread waits 76%; 40 tokens | 7 | **22.5** (20.7 to 25.7) | 26.1 (22.9 to 27.7) |
| the same, 240 tokens | 5 | **35.3** (33.6 to 38.1) | 38.0 (35.2 to 42.3) |

With little beside the engine nothing is gained in runs this short: the threads were free for a part of them only. The gain is beside work that does not deserve that they leave.

The last two lines are the crowd of D144, and they are the price: about 3 s, in the short run as in the long one, with ranges that overlap. The threads were free for 82 to 86% of the looks there, 93 to 94% before. Two causes are likely and were not told apart: a try to be bound again now takes two
looks to be seen as wrong, and the threads are bound again sooner, since a free main thread that waits 6 to 25% no longer keeps them free. The tries go on, at most one in 64 s once each has gone wrong. A run of more than 42 s was not measured. Bound
throughout, the short run takes 91.5 s (six rounds).

**Tried and not taken**, the same model and place:

- *A higher limit for the old rule.* 1/4 for the main thread and for the average gave 14.9 s where 1/16 gave 17.7 beside another session's checks, and 13.3 against 21.2 beside three engines at `nice 19` (seven rounds). But with four cpus of workers taken it was not set free, and took 24.7 and 24.8 s
  against 17.9 and 19.1 (two rounds, then stopped). An independent review of that form had pointed at this gap. 1/8 has it too, 23.4 and 22.9.
- *A lower limit for staying free than for leaving*, for that price. In the same crowd of equal priority, 40 tokens, seven rounds later the same night: 26.1 s before (22.9 to 28.3), 29.2 now (25.7 to 31.2), 27.0 with 1/8 (25.4 to 30.6) and 28.4 with 1/16 (24.7 to 29.9). With a loop on
  the cpu of one worker 17.8, 17.4 and 17.7. The ranges lie in each other and 1/16 is not better than 1/8, so this is not a gain that was shown.
- *Fewer threads.* 24, 20, 16 and 12: 15.2, 16.4, 17.6 and 20.1 s, seven rounds. D144 found 12 to 18 faster in a crowd of the same priority; since the checks run in their slice there is none most of the time.
- *No core shared with the checks* (`coresched new`, a cookie of core scheduling on what runs in `checks.slice`; no privilege needed). Beside a second engine 19.3 s against 19.5, beside 48 loops 23.2 against 25.9 (five rounds, the old rule), and the checks got 4.4 processors where
  they had 10.2, and 13.5 where they had 23.8. Too little for that price.
- *Another frequency governor.* The cores under the engine's threads run at 2,993 MHz; the processor gives no more with all cores at work.

**By reading:** a worker's waiting is compared with the time of the main thread, which stands still while that thread sleeps or waits for the disk. A worker that waits meanwhile counts for more than its share, as it did with the average before.

**With the served model** on this server, whose live service has this rule since 2027-01-01, 07:08. Its log showed 15% more for long prompts and 20% more for answers than the night before, for requests that were not the same. The measurement did not find that. The service was stopped for it for 40 minutes the same afternoon, on the owner's word, and the build before and
the one in service answered the same six requests, two runs each in turn, beside another session's checks that kept all processors busy: prompts 52.3 and 54.5 tokens a second (51.6 and 52.9 against 54.5 and 54.4), answers 23.5 and 23.2, the whole 430 and 418 s, every text the same ([all of it](machines/dl360p.md#the-served-model-before-and-after-d171)).
The threads were free in 90 to 100% of the looks with the build before and in 0 to 33% with this one. So the rule keeps the threads bound as it was made to, and with this model that shows little: 4% for prompts, nothing for answers. How much of the 4% is the rule is not known, since the builds differ in more than D171. It stays: no request got slower by more than two runs of one build differ.

**Not measured:** the served model on a quiet machine or with prompts of 70,000 tokens and more. Another machine with two memory nodes.

**With the served model on a machine with one memory node (the Ryzen, the same day, later).** The rule does not run there unless `INFERASM_CPUS=follow` asks for it, so the build alone changes nothing. Its service was stopped and three forms compared, each run a new server in the
service's slice with the service's options: bound (`fixed`, as the service was), `follow` with the rule of D144, and `follow` with this one. Seconds for a prompt with an answer, four requests at once and six short ones, medians of three or four runs
([all of it](machines/ryzen7950x.md#threads-that-leave-their-cpus-2027-01-01)):

| Beside it | Bound | The rule of D144 | This rule |
|---|---|---|---|
| nothing | 10.1 | 10.1 | 10.1 |
| a loop bound to the cpu of one worker | 35.9 | 17.5 | **10.9** |
| 16 loops that may run anywhere | 13.3 | **12.1** | 12.8 |
| 24 programs that run and sleep by turns | 14.1 | **13.0** | 14.0 |
| 32 loops that may run anywhere | 126.5 | 65.9 | 66.5 |

So `follow` with this rule is in no case slower than bound threads there, by the medians, and 3.3 and 1.9 times as fast in two; the service has had it since, at the user's word. It is not the better rule everywhere: beside programs the system can move, the lower limit of D144 took 6 and 8% less time,
in every run. What being free costs on this server it does not cost there. Whether the rule should run on machines with one node without being asked, and with which limit, is open.

**Verified:** T-ROAM, whose rule is written anew with loads above and below 1/4 and with single threads: 741 cases, none failed, and eleven faults put in one at a time (both sides of the limit, one look, no worker, the last worker, what is kept between looks) are all seen. An independent review of this form found no fault in the code, one that the check could not see (what the first look keeps; it sees it now) and several points in these documents, which are corrected. `make check-nomodel` on the development server without a failure, before D167 to D174 were brought in; with them T-PLACE, T-ROAM, T-THREAD, T-LINEAR, T-ARGS, T-JSON and T-MAKE there.
Where a thread runs changes no result. With the served model on the development server, and D167 to D174 in the build, T-PART, T-AGAIN, T-BATCH, T-SPEC, T-SRV, T-TOK, T-CHAT, T-TWO and T-DECIDE pass, T-FWD has the two places of [D144](#d144) above its limits and no other, and the logits of 300 tokens are those of the build before, byte for byte.

<a id="d173"></a>**D173 - The thread pool checked by itself, and a hang that it had (2027-01-01, on request: go on with the open topics).**

`src/thread.s` had no check of its own, and T-LINEAR passes when no worker computes anything. T-THREAD links `thread.o` with a driver that gives the pool jobs of every kind in an order made at random and looks whether every row, index and call was done exactly once, whether every thread took part, and whether the two helpers of `pool_pair` did.

*Found: a run that never ends.* `pool_pair` hands a few short calls to the calling thread and its two helpers. It wrote the new number of calls before the new claim. A helper on its way back from the last call of the hand-out before could read the old claim beside the new number in between. If the new number was the larger one, it took one index more and counted it. The main thread waits until the count is equal to the number, so it waited for ever once the count had passed it. The claim is written first now, and the sequence that calls the helpers last. The driver hung in one of three to six runs of 3,000 jobs with five threads, and in none of the runs after the change.

*Could it happen in use?* It is not known to have. The window is a few instructions wide, and it takes a hand-out that follows closely on one of fewer calls. The hand-outs of one pass have one size each, the tokens of the round; larger ones come in the next pass, or between the products with an adapter (`--lora`). A server that met it would have stopped answering without a message. The AArch64 port is not concerned: its `pool_pair` runs the calls on the calling thread.

*Placement.* The instructions of the beginning of `pool_pair` have another order and the same length, so no symbol moved and the loop behind them begins where it did. `tests/place.txt` has the new checksum of that one symbol; three others in it, which D163, D166 and D168 had made global, are listed as such now.

*Also written down.* With one thread `pool_rows` must not be asked for fixed shares: nobody would do the rows of node 1. No caller does; the comment of the routine says so now.

*Two gaps in other checks closed.* T-MATH has a fifth file, with every kind of NaN, infinities, zeros of both signs, subnormal and the largest numbers. `expf` and `vexp8` take a NaN as their upper bound, which was written nowhere. T-LINEAR and T-KFILE had no row longer than 1,024 values; they have rows of up to 8,192, the most that `test-linear` takes. Longer ones are in T-DENSE ([D118](#d118)). Nothing was wrong in either. The recorded checksums of the three changed for that.

*What an option stores.* T-ARGS looked only at whether a line is taken. It reads the variables now: `test-math` waits for a file when that is a FIFO nobody writes to, all options are read by then, and a program may read the memory of one it started. Each option has to set its own variable to the value and leave those of the others, alone and with all options in one line. Numbers of more than 64 bits are among the refused ones that an unnoticed carry of the multiplication or of the addition would make small. Nothing was wrong; ten faults put into the reading of the options are seen.

*The Mach-O file.* T-MACHO let six faults pass that had been put into copies of the file: another processor subtype, a size of the load commands 8 too large, a byte behind the commands, a renamed segment, version 10.14.7 and a header without flags. Of the registers at the start it read `rip` only, though `rsp` matters: with a value there the kernel makes no stack and starts the program with that one (`load_unixthread` in `mach_loader.c`, `thread_userstack` in `bsd_i386.c`, both of xnu-4903.270.47). It asks for all of these now. Thirty copies with one fault each, a value in each of the 21 registers among them, are refused, and one that names 10.14.6 passes. The file itself was right and is unchanged.

*Sensitivity of T-THREAD.* The first form of the check passed when no helper ever took part in `pool_pair`: the main thread then makes all calls itself. The driver counts those calls by thread now. After that, 71 changes were put into `src/thread.s` one at a time, every conditional jump turned round and every `lock` left out, but for the part that only fetches ahead: 52 are seen. None of the other 19 changes what is computed. Eight are about fetching ahead (when a helper stops for a hand-out, what the main thread fetches), four about how long a thread looks before it sleeps or before the main thread takes the parts of a thread that is held back, two about the size of a part and who takes the next one. Five leave out a `lock` where only the main thread writes or where two threads have to meet within a few instructions; a worker could then miss its wake-up, and the check does not show it.

*The hang itself is a matter of chance.* With the old order of the writes the check failed in one of three to six runs on a processor with 8 threads and in one of two passes on the server. A single pass that ends well does not prove that such a race is absent. In the review the window was made wider with pauses between the writes and around the helper's look at the number: the old order then did not end in the first run with two of three lengths of the pauses, and the new order ended in all five runs of 3,000 jobs at each length.

*Products of several segments.* The plan said that no saved check runs one. T-DENSE does, with its models of experts: it fails with the pairs of the first segment used for all, with the pairs of every segment counted from 0, and with a row too many counted before the later segments. Two other changes pass, because they change no result: the segments of one product have the same rows everywhere in the engine, so the split of the first is that of all, and every row is still done once when the rows before a segment are not counted at all. The first shares then do all the work, which costs time only.

*After the review.* T-THREAD asks for the processors it may use, not for those of the machine and allows ten runs instead of three where there are more threads than those. T-ARGS reads a word that lies across the border of a page. T-MATH refuses a NaN as the sine of a number.

*Not run.* With the big model, and on an ARM processor.

<a id="d174"></a>**D174 - The JSON reader checked by itself, and a request that ended the server (2027-01-01, on request: go on with the open topics).**

Every request goes through `src/json.s` first, and no check called it by itself. T-JSON links `json.o` with a driver and gives it whole documents, damaged ones and bytes at random, each in front of a page that must not be touched. Python's `json` says what is right.

*Found: one request could end the server.* `js_obj_next` gives the next key of an object, or 0. Where something else than a key stood behind a comma it gave neither, but the character `js_ws` had left in `rax`, as a pointer. Its caller read there and the program ended with SIGSEGV. The comment of `js_first` names this trap and clears the register a second time; `js_obj_next` did not.

*Who could reach it.* The body of a request passes `js_valid` before anything walks through it, so a damaged body is refused as before. But a client sends the arguments of an earlier tool call as a text that holds JSON. `render_prompt` in `src/chat.s`, which writes the prompt of the big model, decodes that text and walks through it without a check. A conversation whose earlier call has the arguments `{"a":1,}` was enough. No bad intent is needed: a model may write such arguments, and the client sends them back with its next request. The prompts of the other models (`dh_args` and `dh_params` in `zztool.s`, `zzzjserve.s`) look with `js_valid` first, and so does what reads the calls a model has just written. The fault is as old as the routine, and the AArch64 port had it too.

*Now.* `js_obj_next` has one way out for "no key", which gives 0. The members then end where no key follows; what is wrong inside a member is copied or passed over, as before. Nothing changes for arguments that are JSON. The routine is as long as before, so no symbol moved. T-STUB sends eleven kinds of damaged arguments to the server and asks for the same answer as with what is left of them; with the code before, the first of them ends it.

*Sensitivity.* 419 changes were put into `src/json.s` one at a time: each conditional jump turned round, each number and each character in a comparison one larger and one smaller, each mask and shift one larger. T-JSON sees 412. Five of the others give the same result: 399 or 401 in place of the largest exponent 400, and three borders where both ways do the same. Two take a `!` for white space behind a number, which only a text that is no JSON has. An independent review found what the first form of the check missed: where a value ends inside an object or an array, a request for a member of nothing, and a fault of the driver that a repetition with half of the calls does not show.

*Nothing else was wrong* in the reader: what is JSON, strings, numbers, copies and escapes are as Python has them, and no routine reads or writes beyond its end, damaged texts included.

*Not run.* With the big model, and on an ARM processor.

<a id="d175"></a>**D175 - The comments that say which registers a routine changes are held against the code (2027-01-01, on request: go on with the open topics).**

R3 asks every exported routine to say which registers it clobbers. Nothing compared that with the code. T-CLOBBER reads the objects with `objdump`, follows what is pushed, popped and kept in the frame, goes through the routines that are called and the tables that are jumped through, and finds for each of some 1,300 routines which general registers can differ at its return. It fails when

- an exported routine says nothing, or never returns and does not say so;
- a routine changes a register that its comment does not allow;
- code reads a register after a call that changed it, also in the next routine it calls or goes on in, or in a system call, and the comment does not give that register as a result; a routine that says nothing hands on what the ones it calls leave;
- a routine returns with something left on the stack on any way through it, takes more off than it put there, or sets `rsp` in a way that cannot be followed.

*One defect of the engine was found.* `jt_feed` (`src/zzcall.s`) asks for a token once more after it has called `tok_piece`, which uses `rdi`. So behind a call in Llama 3's form a token that ends the answer was compared as an address and refused, if it has no text and is not one of the control tokens, which go another way. `rdi` is kept now. It was found by reading the code; no model is known that showed it.

*The rest were comments.* With the sources before this change the check finds:

- 131 exported routines without a statement. They were written from what the check finds, so they are as exact as it is.
- 39 routines that change more than they say, or say it in a form the check does not read (`part_range`, `cls_at` and others name a result without `->`), among them `mv_act` (r9), `th_end` (r9 to r11), `ctx_save` (r11), `park_leave` (rbx) and `mi_default` (r12, r13).
- 56 registers that a caller goes on with though the comment does not name them as a result in that form, among them `parse_u64` and `rb_cstr` (rsi, at the end of the text), `sy_word_is` and `sv_there`. Whoever had changed such a routine by its comment would have broken its caller.
- Some 80 routines of eleven files that move r15 or r14 on, the end of the text that is being written. The head of each of these files says so now, in a sentence the check reads, and the comments do not repeat it.

Exceptions stand in the check by name, each with its reason: 12 reads of something that does not matter there, and 34 routines that take the return address of their caller off the stack, most of them parts of a routine of another file, each with the instruction that does it. One that nothing needs any more is a fault too.

*How it was tried.* The check first judges 69 small routines with a known fault or none, each time it runs. Thirteen faults were put into copies of the sources, one at a time: registers written without being saved, two `pop` in the wrong order, a `pop` into another register, a path that returns without restoring, statements taken out or made wrong, a read after a call, and `jt_feed` as it was. All are refused. So are 40 faults of the stack at places drawn at random, 20 exits that go past a `pop` and 20 `pop` too many.

*Tried and dropped.* A first form excused a read when the register stood anywhere in the comment. That let the most likely mistake pass: to take an input for unchanged after the call. Results have to be marked as such now. An independent review of the second form showed ways past it, by a register handed on to the next routine, by a jump table and by a write to a part of a saved value; the defect above came to light when they were closed. A review of the third form found that it took the lesser depth where two ways with different stacks meet, which let 9 of 12 such faults pass, and that one `pop` too many made a routine count as one that never returns, without a word. Both are refused now. The fourth look put 44 faults into the sources and found four ways more: two stacks of different depth, both of 64 words and more; a routine that says nothing, sets a register and then ends in one that changes it; a wrong `pop` in one of the 34, in front of the right one; and a call through a register that the call before has changed. They are closed, and none showed a fault in the sources.

*What it does not see.* Vector registers and flags; that a comment names more registers than are changed; what is called through a register or a variable, which is taken to change all caller-saved registers and to give back `rax` (what the kernels of a product and the bodies of `tp_fn` change besides is named in the check, and `keep_poll` always holds `conn_waits`); what comes after a routine that leaves its caller; that only a part of a register was written and the rest is read; that one of the routines of a file that moves r15 on overwrites it; a register that a routine without a statement sets on one way only; a promised result that the last call of a routine has changed; and whether a routine that is stored in a variable and says nothing keeps what it has to. One routine, `ro_begin`, is described by hand. `roam_env` has no statement yet, and the check knows it.

*Not run.* With the big model, and on an ARM processor: the port has the same change in `jt_feed`.

<a id="d176"></a>**D176 - The prompt of the large model is checked without it (2027-01-01, on request: go on with the open topics).**

T-CHAT compares the prompt with the template in the model file, for 38 requests, and it needs that file. On a machine without the model nothing asked whether a prompt is right, and the crash of [D174](#d174) was in this very code. T-PROMPT runs `render_prompt` and `tool_finish` of `src/chat.s` in the program of T-STUB, on some 14,000 requests and 20,000 texts of calls, in about five seconds.

*The reference* is the template's rules written a second time, in Python, and those of [D11](#d11) for the values of a call. A reference written by the one who tests could repeat a mistake of the engine, so T-CHAT holds it to the template: on 20,000 requests made at random both give the same text. That was tried here with the template as its makers publish it; with the one in the model file it is asked the next time `make check-chat` runs.

*No defect was found.* Where the engine parts from the template is known and is in the rules: a byte 0xff and half a pair of surrogates in a text, parts that are no text, white space that only Python takes for such, results put in order for 64 at a time and not behind more than 256 calls. For an object with a key twice, of which Python keeps one and the engine writes both, nothing is asked.

*How it was tried.* A number or a condition was changed at 237 places of the routines that write the prompt, one at a time. 217 are refused. The other 20 have no effect that is asked for here: six values of `kind_bit` with the lowest bit set as well; two comparisons of `tool_finish` with 64 that come out the same; the types of a schema that hold for every value, with a bit more (two); five flags set to another value where the prompt only depends on whether they are zero; and five in what the prompt does not show: `fmt_u64`, for it has no such number, the byte behind the arguments of a call, where the line with the language begins, and how `req_think` finds the text that ends the reasoning (two). A first run let 24 pass; results of 65 tools in a row, calls around the limit of 256 and parts of unknown kinds were added for it.

*What it does not see.* The stand-in of T-STUB takes a byte for a token, so how the prompt becomes tokens is left to T-TOK. Arguments of an earlier call that are no JSON are written in some way that is not laid down; only what stands around them is compared.

*Not run.* T-CHAT with the model file, and on an ARM processor.

<a id="d177"></a>**D177 - What a client got that left is no answer; the table of Unicode can be made again (2027-01-01, on request: go on with the open topics).**

The server keeps its short answers, of 2 to 16 tokens, and guesses them as drafts ([D112](#d112)). An answer whose client left in the middle was kept as if it were whole. [D167](#d167) passed over those of one token only. The next answer that began like it was then guessed to end there, which made its first batch short and cost a pass more; the text was never wrong, as the model checks every draft.

`fl_done` (`src/zzchat.s`), where every answer of the chat server ends, looks at `client_gone` now and calls `am_drop` (`src/zzwhole.s`): nothing of such an answer is kept, and the answer before it stays the one before the next. An answer whose client takes all of it and then leaves is kept as before. Such an answer no longer counts either in the estimate of how often answers are guessed right (`pf_ema`): what it would have been is not known. That touches speed alone.

*The table of Unicode.* `src/unitab.inc` has the classes of all characters, by which a text is cut before it is merged. The script that had made it was a stub of two lines in the repository. `tests/gen_unitab.py` is written again, and with a Python whose database is Unicode 16.0.0 (3.14) it gives the file as it is, to the byte. With any other version it writes nothing, since another table gives other tokens. T-TOKFILE compared the classes of the characters in its own texts with Python's database; it compares the whole table now: with 16.0.0 to the byte, with an older version the class of every character that one knows (289,394 with 15.1.0, all the same). With a newer one only the classes that the table has are compared: a character it lacks may be new.

*Checks.* T-WHOLE has the call and a twentieth wrong model, in which such an answer is kept. T-STUB (`left_unread`): a client leaves after some five of eleven tokens; the next answer, the first whole one, begins with the draft of the MTP block alone, and the one behind it with all eleven. With the build before, the next one began with a batch of four, guessed from what the client had got.

*Not measured*: how often this happens. It takes a client that leaves within a short answer.

*Not run.* With the big model, and on an ARM processor: the port has the same change.

<a id="d178"></a>**D178 - Adapters are checked on quantized matrices, and by a checksum (2027-01-01, on request: go on with the open topics).**

T-LORA multiplied with adapters on matrices of F32 alone. Files that people use have others, and the engine adds the delta in the same place for all of them, so a mistake there would have shown in no check. And its numbers came from NumPy's generator, so the bits of the x86 engine could not be recorded: on an AArch64 machine alone it compared with NumPy within a tolerance.

- *The numbers* come from a count now (splitmix64, a few lines in the check), the same on every machine and with every version of NumPy. What the x86 engine writes for the F32 matrices has a recorded checksum (`A64_LORA_BITS`), which `make check-lora` and `make check-a64` ask for. It is the same with the kernels of AVX, AVX2 and VNNI.
- *Other types.* A matrix of F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K and IQ4_NL is multiplied without and with an adapter, and the difference is NumPy's delta. These results are not in the checksum: an integer kernel may add up in another order where a build places its rows.

*How it was tried.* `src/lora.s` adds a delta in three places. A fused multiply-add was put into each, one at a time: the comparison with NumPy lets all three pass, and the checksum refuses all three.

*No defect was found.* The tolerance for sums that nearly cancel is relative to the largest value of the result.

*Not run.* On an ARM processor.

<a id="d179"></a>**D179 - What kept the AArch64 port from assembling, and two faults of its translator (2027-01-01, on request: go on with the open topics).**

`a64/zzzschema.s` has not assembled since [D161](#d161). It names three constants, `JC_DEPTH`, `TS_SB` and `TS_NODE`, which `src/defs.inc` has and `a64/defs.inc`, written by hand, had not. No check said so: T-PORT compares text and needs no assembler, and the checks that do assemble the port run on an ARM machine alone, where none had run since [D160](#d160).

- `a64/defs.inc` has them, and `TS_NUL`, which stood there as a number.
- `tools/a64/port.py` refused a constant that only `src/defs.inc` has where it stands in data. In another constant (`.equ`) or in an address (`tg_st+TS_SB`) it stays a name too. Now everything that `port.py` writes is searched for such names, wherever they stand, and T-PORT tries these places and an include file.
- *Routines called through a table.* T-JSON hung on the ARM processor at its first record. Its driver calls the routines it tests through a table of distances (`call rax`). `port.py` took a routine for one only if it is called by name or its address is taken, so these did not save the return address, and the first `ret` after a call inside them went back to itself. Now each target of such a table is a routine, and a call that belongs to none ends the run. The files of `a64/` did not change by it: the engine has no such call.
- *Tool calls in JSON.* An independent review of this step followed the return address through all of `a64/` and found one place where it is lost, in `a64/zzcall.s`, since [D160](#d160): `jt_take` either jumps to `hy_feed` or runs on into `jt_feed`. The jump to enter `jt_feed` behind its `PUSH x30` was written in front of the label that the other way leads to, so this way saved a second return address and came back into the middle of `jt_take`. With a model whose tool calls are JSON, the first token that is checked against the tools would have ended the server of the port. `port.py` puts that jump behind the label now. It is the only line of `a64/` that changed, and the x86 engine has nothing of it.

*Checks.* T-PORT has a small driver for the two faults and fails with each of them put back. Once, and as no check, a script looked up all names in the operands of `a64/`, and the review went through immediates, offsets, the reach of branches and the return address in every file: nothing else was found.

*Assembled.* This was written without an assembler for AArch64. The same day the program was built from it on the ARM machine: GNU as 2.46 and ld had no error and no warning. *Not run* there yet: the results of ARM runs in these records are those of builds before D161.

*Run since.* Later the same day the port was built on an ARM machine and its checks without a model ran there, with everything from D160 to D190: [arm64.md](arm64.md#the-checks-without-a-model-on-2027-01-01) says which passed and which did not run. That answers the "not run on an ARM processor" of D168 to D180 as far as those checks reach; with the big model it stays open.

<a id="d180"></a>**D180 - The limits of the tokenizer and each byte of its keys are checked; the size of the macOS layer is held by the assembler (2027-01-01, on request: go on with the open topics).**

*Each byte of a key.* The tokenizer finds a token, and a pair to be merged, in a table by a hash and then compares the bytes. A comparison that leaves out one byte shows only where the search for a key that is not there goes past one that differs in that byte alone, and two such keys never have the same slot. [arm64.md](arm64.md#what-has-been-checked) counted 435 tokens in a row for one such byte and left it at that. Some 5,100 slots without a gap, 0.5 % of a table, serve for all of them: T-TOKFILE fills that stretch of both tables, and for each byte of a token of six bytes, and of both parts of a merge, puts one of two such keys there and asks for the other.

*The limits.* The tables hold 524,288 tokens, as many merges and 64 MiB of bytes. Files with exactly so many are read, and with one more of each refused. (A file of 64 MiB for it has holes; on a tmpfs it takes its 64 MiB while it is read, one file at a time.) Six texts more have first bytes F6 and F7 and longer runs of line feeds.

*The end of a table.* A key whose slot is the last one, and taken, goes on at the first. Three tokens and three merges have that slot now: an independent review found that no text asked for such a key, so that the mask that leads back to the front could be left out in all four places.

*No defect was found.* The checksum of the ids is a new one, as the vocabulary and the texts are others.

*How it was tried.* 33 faults were put into `src/tok.s`, one at a time: comparisons that leave out a byte or look at some only, each limit one too low, one too high or left out, and the four masks. All are refused. In a first run four passed: three because the filling keys began alike, so that the faulty search took them for each other and left a gap; one because the bound of the merges refused the file in place of that of the tokens.

*The layer for macOS.* `src/macos.s` lies in the middle of the macOS builds, and a change of size in its upper part moved all code behind it without a word. The assembler fills what it loses now and stops when it gains a byte. The code of both macOS programs is the same to the byte as before: `inferasm-macos` differs in the name of the build alone, `inferasm-macemu` also by two names in its symbol table.

*What is not checked:* a text that fills the 1,048,576 ids of `tokenize`, which cannot be given to it where pages have 4 KB (Linux takes no argument of more than 32 pages, 131,071 bytes, and no token is shorter than one), and could be with pages of 64 KB; a text that ends inside a sequence or a contraction without a zero byte behind it; that the pool of the bytes is as large as the bound it is compared with (one that is 4,096 bytes smaller passes).

*Not run.* On an ARM processor, and on a Mac.

<a id="d181"></a>**D181 - The AArch64 port is read without an assembler: T-A64READ (2027-01-01, on request: go on with the open topics).**

Of [D179](#d179)'s three faults two stood in the repository for days, because an ARM machine is not always at hand and nothing else reads `a64/`. T-PORT says that the text is what the translator writes, not that it is right. An x86-64 machine need not have an assembler for AArch64 either.

`tests/a64_read_check.py` reads the 61 files of the port as one program, and with it the translated drivers of 15 checks and the stub of T-STUB. It asks two things.

- *Would it assemble and link?* Every name is defined, once, registers too; immediates, offsets, shifts and the fields of bits fit, in the order in which GNU as computes; branches reach; what is loaded through `:lo12:` lies at a multiple of its size; registers have the width that the instruction asks for, and sp stands only where it can.
- *Does every routine return to where it was called from?* On x86 the processor keeps the return address on the stack; here each routine that calls another has to, and the translator decides where. From the start of the program and from every routine all ways are followed, and it is known of each register and each place on the stack whether it holds the routine's own return address, that of a caller, or a value sp had. That covers the two places where a parser leaves all its routines at once, and the switch between the two fibers of four requests. sp is a multiple of 16 at every step, and no routine writes above its own frame. Fourteen routines return in the place of their caller, as they do on x86. A missing `PUSH` looks the same, so these are named and no other may. 40 instructions are reached by no way: three routines that nobody calls, which are named too, and what stands behind a jump or behind the end of a thread.

*How it was tried.* On the tree from before D179 it finds all three faults by itself. 96 small faults are tried at every run, and that the names of instructions that are written out in the lines and the tables of the translator are known here (not those that it puts together). Once, and as no check: in every instruction of the port each register was replaced by a name that does not exist and by one of x86, 105,952 times, and each was refused. Of 72 lines `PUSH` and `POP` that were deleted one at a time, three were not seen: two do no harm (a `POP x30` before the program ends), and the third is the limit below.

Independent reviews found 16, 12 and 3 faults of the check, and they are corrected: ways past it, and valid lines that it refused. The widest: an `add` or `mov` whose first register does not exist was taken for an instruction of vectors, of which nothing more was read.

*No defect was found* in the port as it is.

*What it does not see:*

- what the port computes, and whether a routine keeps the registers it says it keeps;
- of vectors and floats, which kinds of registers and which numbers belong together;
- a register that a command of `_start` saves and does not take back: that one never returns;
- a store into the stack at an offset that is computed, and where a pointer that runs along the stack ends.

What it does not know it refuses, also where it is valid: a new instruction in a file written by hand has to be added to the lists of the check. `make check-a64` on an ARM machine stays the check of the port.

<a id="d182"></a>**D182 - What the program for the GPU believes of a file (2027-01-01, on request: go on with the open topics).**

`gpu/q4g.c` is a program of its own for the integrated GPU of a laptop. It walked through the header of a GGUF file without a look at its end, took every tensor to lie in the file and to have the shape it has in the one model the program is for, and closed what it wrote without asking whether the writes before had gone well. This was known by reading only.

*Tried.* A header that announces a name of 2^40 bytes ended the old program with a memory fault and no word. A file whose embedding table has 4 rows, and one whose data is cut off, were taken, and the program went on to the GPU.

*What was done.* The reader lies in `gpu/files.h` now. Every length is held against the bytes that are left before it is used, also where a product would wrap. A tensor has to lie in the file, and its rows have to be whole blocks. Arrays may be nested four deep. `find` gives a tensor only when it has the shape in a table of 43 kinds, which was taken from the headers of the 35B model: the copies, the kernels and the rows of the embedding tables count on these numbers. The end of a written file is asked for errors of earlier writes too. Memory that the system refuses ends the program with a sentence in the places that copy weights and write a state.

*Checks.* T-GPUFILE (new, no GPU, no OpenCL, no model). It reads from memory of exactly the size of the file, so that the address sanitizer sees one byte too many. The 43 shapes stand in the check a second time. A machine that builds inferasm need not have a C compiler: without one the check says that it asked nothing, and without the sanitizer's library what it left out.

*The reader with the real model.* The headers of both parts of the 35B model and of the draft block the service there uses were read on the first server, with the sanitizer: 912 and 30 tensors. All 43 kinds have the shape of the table, as the table is made from them.

*Reviewed* by an agent that had not written it. No file it made, 300,000 random ones among them, got past the reader. It found that the check failed where the sanitizer is not installed, that two development switches (`Q4G_TRUE`, `Q4G_CHECK`) took the format of the experts for granted and the first read the expert behind the last one where one is left out, that a dump with `-r 0` was not asked for errors, and that wrong numbers in the table of shapes were not seen. All are corrected, and standard output is asked for errors too. The four that need a pass were tried before and after with a library in the place of OpenCL that computes nothing, and files whose tensors are empty.

*Not run.* A pass on the GPU with this build: the weights are not loaded on the laptop for a trial. `write_keep` still writes the header of an older build ([plan.md](plan.md), defects).

<a id="d183"></a>**D183 - Four small tools get a check, and three of them are corrected (2027-01-01, on request: go on with the open topics).**

`ids_text.py`, `draft_ids.py`, `replay.py` and `figures.py` of `tools/` had none. The first two read and write tokens, and came before the engine could read other vocabularies than that of the big model.

*Found and corrected.*

- `draft_ids.py` gave the program up to 60,000 characters at once. An argument of Linux has to be shorter than 131,072 bytes where pages have 4 KB, so a Chinese text (three bytes a character) of more than some 43,000 characters could not be counted. The parts are 120,000 bytes now, and no character is torn. When the program fails, its own sentence is shown.
- `ids_text.py` wrote `?` for every blank and letter it did not know in a vocabulary of SentencePiece's kind ([D140](#d140)), and for letters such as those in `<｜end▁of｜>`. It reads both kinds now, and says when the ids are of another model.
- `replay.py` took every unknown mode for `run`, and ended without a word when there was nothing to send. And it went through the proxy that `http_proxy` names: the saved requests of a server, which are private, would have gone there. It asks no proxy now.
- `figures.py`: nothing. The committed figures are what it draws.

*The check.* T-TOOLS (new, no model, three seconds). `ids_text.py` has to give back the text that the program itself made the tokens of. On the tools of before it fails for each of the faults above. 41 more were put into the new ones, one at a time, and each is seen. Of the first version of the check three were not: its texts could be cut anywhere, and its conversations never changed their last eight tokens.

*Reviewed* by an agent that had not written it, which found the proxy. It also found that the kind of a vocabulary was not seen where it stands behind the tokens, and ten more faults that the check let pass, most of them in what `sample` asks and in what its hash covers. The check compares whole requests now.

*What is not checked:* `webpage.py` (the page names the size of the program, which depends on the versions of `as` and `ld`), `logo.py`, `keep_sim.py`, `decide_eval.py`, `membw.c` and `snap.sh`.

<a id="d184"></a>**D184 - The installer names what fails on its way back, and a signal to its whole group is tried (2027-01-01, on request: go on with the open topics).**

Since [D107](#d107) `deploy/install` starts every program in a session of its own, so that Ctrl-C, which a terminal sends to the whole process group, reaches the installer alone. That was so by reading only: T-INSTALL sent its signals to the installer and to nothing else. By reading, too, was what happens when a command of the way back fails.

*Found and corrected.*

- The way back passed over an `enable`, a `disable` or a `stop` that failed, all but the `stop` of the new service of a move and the `enable` before a start. Where the service of before had been enabled and not running, and its `enable` failed, the installer said that the unit is back in its place, and the service would not have started with the next boot. Each such command is named at the end now: `A command of the way back failed: systemctl --user enable ...`, with what systemd said. The way back goes on as before, and the exit status is the same. Where the service of before does not start again and is not enabled any more, that is said too.
- Older than this step, and worse: between two starts of a service that fails systemd names no process, and the installer took that for a service that is stopped. Where the `stop` of the new service failed in those seconds, the service of before was started and the new one could have come back beside it, two times the memory of the model. Only a state of `inactive` or `failed` counts as stopped now.

*The signals.* No fault. T-INSTALL starts the installer in a group of its own now and sends SIGINT and SIGHUP to all of it: while the old service stops or systemd reads the units, and up to three times more while the way back waits for a `systemctl`; and on the way back after a server that failed by itself. The unit of before is in place and its service runs each time. A signal there ends only the wait for the server's answer.

*The check.* 28 faults were put into the installer, one at a time, and 27 are seen. With the programs in the group of the installer, as they would be by default, ten comparisons fail. The one not seen is the first of two places that turn the signals off: the second follows it after a few statements. No test reaches the message for a unit before that has no file in place. Every run of T-INSTALL in which no command was made to fail is also asked that none is said to have.

*Reviewed* by an agent that had not written it. It found the service between two starts, a message that was lost when a file could not be written on the way back, six faults that the first version of the check let pass, and two waits that were too short for a loaded machine.

*On a real systemd* (262, a user manager, with a unit made for it and taken away again): `stop` of a unit without a file fails with "not loaded" (status 5); one whose file lies there is loaded for the command, without a `daemon-reload`, and its `stop` succeeds; `disable` of a unit whose file is gone takes its link away as long as systemd still has the unit, and fails where there is no link. The stand-in of T-INSTALL answers the first two the same way now. A service between two starts was not tried there.

<a id="d185"></a>**D185 - The GPU program writes the file of kept conversations that the engine reads (2027-01-01, on request: go on with the open topics).**

`q4g -k` writes the state after a prompt as a file for `serve -k`, so that a long prompt is read by the GPU and answered by the processor. The header is compared field by field, and a file that differs is not used. The program was written for an engine with 8 checkpoints to a conversation; `main` has 16, so every file it wrote since the merge was refused, with the line that the file does not fit this model or build. [plan.md](plan.md) had it as a suspicion from reading.

*Corrected.* The header says 16, and the two tables of the checkpoints behind the ids have 16 places. Nothing else in the form was wrong.

*Found beside it.* The engine makes the file with the mode 0600, since a conversation is in it. `q4g` left that to the umask, so as a rule every user of the machine could read it. It writes a new file with the mode 0600 now, which takes the name at the end: who has the old file open does not see the new one, and a disk that is full, or an error while the state comes from the GPU, leaves the old one as it was and nothing beside it. The new file has a name of its own, not the `<file>.tmp` of the engine, which may be writing the same file. A `q4g` that is killed or interrupted (Ctrl-C) while it writes leaves it there.

*Why it does not come back.* The form is written in two programs that are not built together. What writes it is a file of its own now, `gpu/keep.h`, and T-KEEP compiles it without OpenCL: conversations of 256, 257, 299 and 302 tokens have the bytes the engine would write, but for the n-gram tokens at the end, without which it takes a file too; the engine reads each and takes it up again, and the size of the state is held to the one in the engine's `model.o`. Fourteen faults were put into `gpu/keep.h`, one at a time, and all are seen.

*Reviewed* by an agent that had not written it. It found that the first version set the mode of the old file and wrote into it, which a reader that had it open could follow, and that no check held the size of the state to the engine's: three numbers written by hand were compared with each other. Of the second version it found that a part of a file stayed behind when the disk was full, and that the engine and `q4g` could write into one file.

*Not tried.* A pass on a GPU: the state and the caches are stand-ins in the check, of the right size, so that it says nothing of what `q4g` puts there. That part did not change.

<a id="d186"></a>**D186 - What the program chooses for a machine is asked on machines that are not there (2027-01-01, on request: go on with the open topics).**

Since [D87](#d87) one build finds out where it runs and chooses kernels, threads, their cpus, the place of the weights and the costs of `-s gain` by that. Each choice had been looked at on the machine it was made for. The checks read three lines of `inferasm env`, and held one of them, the memory, to the system's own figure; on an AMD processor with two equal third-level caches they did so with the nodes and the order of the cpus too. About a quarter of the ways through the branches are taken on none of the project's machines.

*The check.* T-TOPO takes the text of `src/zenv.s`, puts calls in the place of `cpuid`, `xgetbv` and `syscall`, and links it with the other objects of the build. A driver answers from a description of a machine. All else is the program's own code, and the source is not changed. The description is a list of cores with their kind, cache and node; the leaves of CPUID are made from it as the manuals define them, with every bit set that the program does not have to ask for. What should be found is worked out from the list by the rules as the comments of `src/zenv.s` state them. 35 machines have their expected line written out, 600 are random. It takes two seconds. The choice for the weights is asked of the macOS variant of the same source too, which reads nothing ahead where the model fits.

*Result.* One fault, found by the review with other random machines than the check had drawn: the number of a third-level cache was the x2APIC id shifted by the width of that cache. Two caches with room for different numbers of cpus could get the same number or stand in the wrong order, for example the second and third of an AMD processor with caches of 8, 4 and 8 cores. Then the threads were not shared between the two, or the groups were swapped or mixed; no result is touched by that. No processor with three caches of unequal size is known to the project. The id now keeps its place, with zeros for the bits of the cpus; this machine is one of the 35, and 18,000 more random ones agree. Nothing changes on machines with caches of equal size.

One rule is worth knowing: efficiency cores without a third-level cache are low-power cores, which get no thread, only beside others that have one. A process that may not run on those others counts them as efficiency cores and gives them threads.

*That it can fail.* Each instruction of the seven routines was taken out, each conditional jump turned round or moved by one: 876 changes, of which the first form of the check saw 733. What it missed showed what was not asked: the `-t` in front of the arguments, the messages for a wrong variable, a system that binds the process to no cpu, an environment without variables, registers that hold something at the start. The form that went to the review saw 833. The other 43 were read one by one and change nothing that can be observed on a machine as described here: a zero written over a zero, guards that nothing reaches, a bound beyond which an unused record lies, a register that holds the value already, a mask the shift applies itself.

*What it does not show.* That a processor answers as its manual says, or that the choice is the fast one: `inferasm env` shows the first for a person to compare, the second was measured where it was made. The port has an `a64/zenv.s` of its own, which asks no processor and counts every cpu as a full core; it is not in the check.

<a id="d187"></a>**D187 - No more threads than the control group has time for (2027-01-01, on request: go on with the open topics).**

A container started with `docker run --cpus=4`, or a service with `CPUQuota=400%`, sees all cpus of the machine and may use the time of four. The program took a thread for every core ([D87](#d87)). Linux deals the time out in periods of 100 ms: 24 threads use up that of four cpus in a sixth of a period and stand still for the rest. It gives the time to each cpu in slices, so some threads stop before the others, with rows that the others wait for, and those look at a word and use up what is left.

*Measured* on two Xeon E5-2697 v2, Qwen2.5 0.5B as Q4_K_M, `gen 48`, the time of the whole run, medians of six rounds in turn, the same text in each, in `checks.slice` with up to 16 other cpus of the machine busy:

| Time of so many cpus | 24 threads, the default until now | as many threads as cpus | |
|---|---|---|---|
| 1.5 | 11.6 s | 3.1 s (2 threads) | 3.7 times as fast |
| 4 | 4.5 s | 1.45 s | 3.1 |
| 8 | 2.1 s | 0.95 s | 2.2 |
| 12 | 1.5 s | 0.98 s | 1.5 |
| 20 | 1.15 s | 1.0 s | 1.1 |

*What was built* (`src/zzquota.s`). The default of `-t` is at most the least quota of the program's control group and of those around it, `cpu.max`, in cpus and rounded up. `inferasm env` says so in a line of its own, which is there only with a quota. A `-t` that is given is left as it is. The walk over the groups is that of option `-w` ([D159](#d159)), now a routine of its own (`lk_find`, `lk_up`).

*And the cpus.* Few threads are bound to the first cpus of the list. The next container on the machine has the same list. So where the quota is below the number of threads there would be, the threads may leave their cpus on a machine of any kind, as with `INFERASM_CPUS=follow` ([D171](#d171)), also with a `-t` that is given; `INFERASM_CPUS=fixed` keeps them. With two memory nodes that was so before. On one node of the same machine (`taskset`), `gen 96`, medians of six rounds in turn, in `checks.slice`; the load average of the machine was 5 before and 13 behind them, how busy the other cpus were in each run was not noted:

| Engines side by side, each with the time of so many cpus | free to leave | bound |
|---|---|---|
| one, 1.25 | 6.38 s | 6.00 s |
| one, 4 | 2.22 s | 2.15 s |
| two, 4 each | 3.70 s | 5.68 s |
| three, 2.25 each | 5.48 s | 11.90 s |

Linux counts the time a group is held back as waiting, so threads that are held back more than a quarter of the time come free with nobody beside them: two threads with the time of 1.25 cpus, one with that of 0.6, or a `-t` well above the quota (the review saw all three). That is the first row.

*Left out.* Version 1 of the control groups, as with `-w`: there `-t` has to be given. A quota that changes while the program runs: it is read at the start. macOS has none.

*Verified.* T-TOPO with 30 arrangements of groups that are files of the check (a service, a limit further out, a container whose group is the root it sees, a part of a cpu, version 1 beside version 2 and alone) and 60 random ones; T-ROAM with a quota on one node; T-LOCK, which reads the memory limits by the same walk, as before. Each instruction of the new routine and of the walk was taken out and each condition turned, 115 changes; 100 were seen at first, 109 with the six arrangements added for what was missed. The other six change no result with what the kernel writes: the end of the text looked for twice, the root read once more, a flag that is clear already, a number replaced by an equal one. Two more were first taken for such and were not: without them a text that ends with no line feed is read beyond its end, and the review saw the program end by a signal. The AArch64 port has the same code from the same source, without the threads that leave their cpus; it is not run there yet.

<a id="d188"></a>**D188 - No more memory than the control group may have (2027-01-01, on request: go on with the open topics).**

What [D187](#d187) is for the time, for the memory. In a container with `docker run --memory=16g`, or a service with `MemoryMax=16G`, `sysinfo` still tells the memory of the machine. By that number the program decides whether it copies every matrix into private memory ([D87](#d87)). On a large machine with two memory nodes or AVX alone it did, and was ended by the system while it copied: past `memory.max` no call fails, and where there is no swap, or the group may have none of it, the program is ended by a signal and says nothing. With swap the copy goes there and is read from there (`docker run --memory` allows as much swap again), and past `memory.high` the system slows the program down and takes its pages. With the matrices in the mapped file the same program runs under the same limit, because the system can take those pages back.

*Seen* on two Xeon E5-2697 v2, without swap, before and after:

| Model, and what the group may have | before | now |
|---|---|---|
| Qwen2.5 1.5B as Q4_K_M, 700 MB | ended by signal 9 | 0.7 s for 24 tokens |
| Llama 3.2 1B as F16, 1,500 MB | ended by signal 9 | 1.8 s |
| Qwen3 4B as Q4_K_M, 1,500 MB | ended by signal 9 | 2.0 s, the first run 42 s |

All three files are larger than the limit. Those of the first two were in memory from runs before, on another group's account; the last was not at its first run, and what does not fit under the limit is then read from the disk again and again. It runs, it is not fast.

*What was built* (`env_limit` in `src/zzquota.s`). The memory the program goes by is at most the least `memory.max` or `memory.high` of its control group and of those around it. All rules behind it are as they were: 1.5 times the copy or more, and every matrix is copied; less than the copy and 4 GiB, and the chosen experts of Qwen4 are read ahead. `inferasm env` shows the limit in a line of its own where there is one. `INFERASM_MEM=copy` copies as before, whatever the limit.

*What it costs.* A group that may have between 1 and 1.5 times the copy got the copy before and reads from the file now, as a machine of that size does. Measured there, 200, 200 and 100 tokens: 3.68 and 3.98 s, 9.16 and 9.01, 4.74 and 4.81. On a machine with one memory node and AVX2 or more, which copies the experts in neither case, a limit below the copy and 4 GiB means that the experts of every pass are asked for and not only looked at ([D111](#d111)), as on a machine of that size: some milliseconds a token by the review's reckoning, not measured with the model.

*The installer* (`deploy/install`) repeats the rule and went by the memory of the machine alone: with 24 GiB allowed on a machine of 128 it refused, for a copy the engine does not make, and with 28 it promised one. It goes by the limit now, and reads `memory.high` too, and `MemoryMax` and `MemoryHigh` in files beside the unit. The review found it.

*Left out.* What other programs in the group take, as the memory other programs of a machine take was never looked at; and version 1 of the control groups. No service of this project has a limit that changes what it does: that of the Ryzen, 32 GiB, is above the copy and 4 GiB, and its processor reads the experts from the file anyway.

*Verified.* T-TOPO with 22 arrangements of groups and 40 random ones, a limit together with a quota, and the border of the copy one byte to each side. Each instruction of the new routine taken out and each condition turned: 49 of 50 changes are seen, and the last changes nothing (without its `ret` a routine runs into one that returns at once). T-INSTALL with limits of both kinds on each side of the border; T-ARGS and T-MACENV pass under a limit. The table above with real models, by hand; the served model was not run under a limit.

<a id="d189"></a>**D189 - The first process of a container ends when it is told to (2027-01-01, on request: go on with the open topics).**

Linux gives the first process of a PID namespace no signal that it has no handler for, except SIGKILL and SIGSTOP from outside ([pid_namespaces(7)](https://man7.org/linux/man-pages/man7/pid_namespaces.7.html)). In a container the program is that process, unless the container is started with `--init` or a shell around it. `docker stop` then sends SIGTERM, waits ten seconds and kills, and Ctrl-C does nothing. The server of a language model has a handler for both signals (`http.s`), from the moment it listens. The loading before it, the server of an embedding model ([D109](#d109)) and every other command had none.

*Seen* with `unshare --user --pid --fork`: the server of an embedding model and a command that waits for its file ran on after SIGTERM, SIGINT and SIGHUP. Now each ends within 0.01 s.

*What was built* (`src/zzinit.s`, called by `env_start` before anything else). Where `getpid` is 1, the three signals get a handler that ends the program with 128 and the number of the signal, as a shell reports it. A signal that is ignored at the start stays ignored, but that the server of a language model has always put its handler for SIGTERM and SIGINT in the place of that too. Every other process keeps what it was started with and ends by the signal itself. The server of a language model puts its own handler in the place for SIGTERM and SIGINT, as before; a closed terminal ends it without its conversations being written, in a container now as elsewhere. Not in the macOS builds. The port has it from the same source; on an ARM machine T-INIT passes since its own fault with the start script is corrected, without the cases in a namespace ([arm64.md](arm64.md#the-checks-without-a-model-on-2027-01-01)).

*Left out.* A signal in the moment before the first instruction of the program is lost; nothing in the program can change that. The review found that the call stood behind the questions for the processor, the memory and the control groups at first: of 40 signals sent as soon as the process had its name 38 and, in a second run, 40 were lost, with the call in front 12 to 19 in four runs. With a handler a long call to the system is finished before the program ends, where without one it would be broken off: one matrix with `-w`, at most 1 GiB of the file of `-k`. A first process also inherits the processes whose parents have ended; the program starts none, so there are none to wait for unless somebody runs others in the container. That `docker stop` waits ten seconds is too short for the file of `-k` with long conversations: [usage.md](usage.md#the-machine) says how to give it more.

*Verified.* T-INIT: 39 ends of four programs by three signals. Each instruction of the routine taken out and eight values or conditions changed: 37 of 40 changes are seen, and the other three change nothing (a register that holds the value already, an address where nothing is asked for, a last `ret` behind which the signal has its handler or the number is none). With Docker itself it was not run.

<a id="d190"></a>**D190 - Nobody waits for a client that says nothing (2027-01-01, on request: go on with the open topics).**

Both servers have one thread that takes connections, and it read a request as it came. Each read waited up to 30 s ([D15](#d15)), so a connection that sent nothing held the server for that long. Browsers open such connections in advance, and a client that hangs leaves one. One that sent a byte every few seconds held it for ever. While answers were generated, a new connection had a second for each read, and for that second every answer stood still.

*Seen* on the laptop with small models, before and after. One other client is there; a request comes behind it:

| The other client | waiting time before | now |
|---|---|---|
| sends nothing, or stops in its body | 29.95 s | up to 0.02 s |
| sends a byte every 5 s | no answer in 45 s | up to 0.01 s |
| six silent ones and one that sends a byte now and then, beside an answer of 100 passes of 5 ms (T-STUB, a stub in the place of the model) | 18.97 s for the group | below the 3 s the check allows |

It was so with the server of a language model and with that of an embedding model.

*What was built* (`src/zzdoor.s`). Up to 16 connections have a place at the door, each with a buffer of 16 MiB, which is used as far as its request reaches. The server reads what has arrived without waiting, whenever it looks for the next request: when it is idle, between two batches of a prompt and behind every token. Only a request that is there as a whole goes on to the code that was there before, which finds all of it with its first read. Whole is also what that code refuses by the header alone: a body that is too large, a POST without its length, a header that fills the buffer. So every answer and every refusal is the one it was.

*When a connection is closed without an answer.* After 30 s without a byte, as before. While the queue is full nobody looks at the door; what came in that time is read before the silence is judged. (The first version judged first, and closed a connection whose request had just become whole.) When the client ends it before its request is whole, as before; a client that ends only its own side behind a whole request still gets the answer of `/health`, of `/v1/models` and of a request that is refused before it waits for its turn, and still counts as one that left where tokens are computed. And, which is new, when all 16 places are taken and another connection comes: then the one that has been there longest goes, if that is a second at least. So behind sixteen silent connections that have just come a request can wait a second, behind 32 two.

*What changes besides.* Requests are taken in the order in which their connections came, among those that are whole. A silent connection no longer keeps the server from writing the file of `-k` after the idle time of `-K`, nor ends the writing, nor does one that sends a byte now and then: the time runs until a request is whole. A header that comes in small pieces is no longer searched from its start at each of them. In the worst case the places hold 256 MiB, where sixteen clients stop just before the end of the largest request; a buffer that held more than 1 MiB gives its memory back when its request is taken (on Linux; the macOS build does not translate that call).

*Left out.* A client that reads its answer slowly still holds the others up, for up to 30 s without progress. The server still listens on 127.0.0.1 only.

*Verified.* The new group `silent` of T-STUB, which shows the fault on the program before; a case in T-EMBED with 20 silent clients; the same group by hand with the objects of the macOS build, where only the memory is not given back. The 59 checks that need no model passed on two Xeon E5-2697 v2. The review found that bytes now and then put the file of `-k` off for ever, which the group asks for now. Taking each instruction of the door out showed what the group did not see at first: a server that answers but never sleeps, buffers touched to their end, two requests that become whole at the same moment. It has cases for these now; the scan with them had not ended when the door went in. By what it has shown since (it is at the last quarter of the file), the program was right and the group had four more gaps, which it has cases for now: two short requests that become whole at the same moment with nothing else to do, a first client that sends its rest while a later one is silent, a header without an end that fills the buffer, and a length that stands behind the header. T-STUB runs some groups by a clock up to 200 times as fast, by which the door let clients go after 0.15 s; the door has a clock of its own there. On a machine under heavy load some groups of T-STUB miss their limits of time, as often with the program before as with this one (ten runs each, in turn).

The port has the door from the same source, and the one passage of `http.s` that was written for it by hand is gone. On an ARM machine the group `silent` passed twice ([arm64.md](arm64.md#the-checks-without-a-model-on-2027-01-01)).

<a id="d191"></a>**D191 - A client whose request is refused while it still sends sees why (2027-01-01, on request: go on with the open topics).**

Three refusals are written before all of the request has come: 413 for a body beyond 16 MiB, 411 for a POST without `Content-Length`, which is also how a client that sends its body in chunks is answered, and 431 for a header without an end. The server closed the connection behind them. When a socket is closed with bytes unread, or bytes arrive for it later, the kernel resets the connection, and what the client had not read of the answer is gone.

*Seen* on the laptop with the stub of T-STUB in the place of the model; a client that sends its request whole and then reads, 20 times each:

| The request | document of the refusal seen before | connection reset before | document seen now | reset now |
|---|---|---|---|---|
| 413, a body of 40 MB | 11 of 20 | 20 | 20 of 20 | 0 |
| 411, 20 MiB behind the header | 14 of 20 | 20 | 20 of 20 | 0 |
| 431, a header of 30 MiB | 20 of 20 | 20 | 20 of 20 | 0 |

*What was built* (`src/zzdoor.s`). The door knows which request is refused before its end, and says so when it hands it over. `door_close`, in the place of three closes of the two servers, ends only the sending side of such a connection, so that the client sees the end of the answer, and puts it into a second table of 16 places. Whenever the server looks at the door it reads what has come from them, about 1 MiB in one look and 64 KiB of each at the least, and drops it. Beside an answer it looks once a pass, so how fast such a client gets rid of its request depends on the passes: 40 MiB took 17.5 s beside passes of 500 ms. While the queue is full it does not look at all; a client that still sends then for more than 30 s has an error from its sending, and the answer lies there to be read. Such a connection is closed when its client ends it, after 5 s without a byte, after 30 s in all, and when a seventeenth comes: then the oldest goes. Every other connection is closed at once, as before. The close of a request that had waited in the queue stays as it was: what is refused before its end never gets there.

*Left out.* Bytes behind a request that was whole, as of a client that sends a second one without waiting for the answer to the first, still reset the connection when they come late: every answer says `Connection: close`. Requests refused for what stands in them, or for another route, have been read to their end.

*Verified.* The new group `sends_on` of T-STUB: each refusal to a client that sends on, silent and flooding ones beside other requests, more of them than there are places, the 5 and the 30 s, and that everything else is closed at once. T-EMBED has a case with a body of 40 MB. On the laptop the whole of T-STUB passed with the final sources (in the run before it, `four_mixed` missed one of its counts once; alone it passed three times), and so did T-EMBED, T-CLOBBER, T-PORT, T-A64READ and T-PLACE. An independent review, two rounds, found that a POST with `Content-Length: 0` was taken for one without a length and kept for 5 s, and that the mark of such a one could pass to the next connection with the same number; both are corrected and have cases, which fail with the faults put back. It also measured what sixteen connections that send without a pause cost an answer: 3 ms a pass of 5 ms at first, 0.6 ms since they share what is read in one look. When this was written, the other checks without a model on the two Xeon E5-2697 v2 and the scan that takes each new instruction out had not ended. On an ARM machine `sends_on` and T-EMBED passed the same day ([arm64.md](arm64.md#the-checks-without-a-model-on-2027-01-01)).

<a id="d192"></a>**D192 - Prompt batches of 256 as a choice of the build (2027-01-02, on request: the fastest combination for the Ryzen's service).**

[D48](#d48) settled on batches of 128 tokens on the first server, where a larger one reads fewer bytes in the same time: its processor is the limit of a prompt. The Ryzen 9 7950X ([D101](#d101)) is the other kind of machine. Its AVX-512 kernels are fast and its memory has two channels, so a prompt waits for the memory there, and what a batch does not read is time won.

*Seen* there with Qwen4-35B-A3B, `gen` on one long prompt, the same state at the end each time:

| Tokens a batch | Million cycles | of it the feed-forward half | Q4_K read | Q5_K | Q8_0 |
|---|---|---|---|---|---|
| 128 | 26,370 | 12,890 | 42.0 GB | 50.0 GB | 53.2 GB |
| 256 | 24,330 | 10,670 | 27.9 GB | 33.0 GB | 42.6 GB |
| 512 | 23,580 | 9,650 | 19.3 GB | 22.9 GB | 37.3 GB |

Through the server with the options of its service, eight requests of 6,364 prompt tokens together: 289 tokens a second with 128, 324 with 256 (12% more, twice), 346 with 512. What is written comes at the same speed, and the texts are the same.

*Why 256 and not 512.* A checkpoint of the state is taken every 256 tokens of a prompt and behind a batch. With 256 they stay where they are. With 512 they would be twice as far apart, and a request that goes on from an earlier one would read 128 tokens more on average. The requests of that service have some 270 new tokens, so it would lose more than the 7% that 512 gives.

*Why not for every machine, and not chosen at the start.* The activation slots and everything behind them grow with the batch, and where they lie moves a pass by several percent on the first server ([D48](#d48)). So `make` builds what it built: without the option the program differs from the one before by [D193](#d193) alone. `make BATCH=256` (or `BATCH := 256` in `local.mk`) gives the other. The choice is part of the identity a program names, and the usage text says 256. `TMAX` in `src/defs.inc` is the one place where it is made; what had 128 written out follows it now. The AArch64 port keeps 128.

*What it costs.* Some 300 MB of memory: the workspaces and the scores of a batch (286 MB) and 12 MB of activation slots. The installer counts them; it reads the size of a batch from the program. A prompt that waits beside an answer is still read in batches of 32. Nothing is handed out between the tokens of a batch, so a request that comes while a long prompt is read alone waits for a batch of 256 to end: 0.8 s at the speeds above, where one of 128 takes 0.44.

*Verified.* On the Ryzen with the served model and its trained draft block the build `3b528f4efc18a262` (`BATCH=256`, with [D193](#d193)) passes T-BATCH, T-AGAIN (16), T-PART (18), T-TWO (5), T-DECIDE (35), T-ISA, T-SPEC (95) and T-SRV (128). In its first run T-PART missed two of its items, both of them the check's own. The longest of its prompts went on from a checkpoint the one before had left, so a batch it wanted to see did not come; each of these prompts has a filler of its own now. And for that prompt the program with the comparison had drafts of its own, 6 of 9 accepted where the engine has 7 of 10: reading the tokens again leaves one more checkpoint, at another place. The build with 128 does the same with the same requests, and the engine alone had the same drafts twice. T-PART passes with both builds now. The checks without a model ran on the laptop with both builds, 60 each. T-DENSE gives the same bits with 256 as with 128 for every model both have. It fails there in 14 runs on models with infinite weights with the AVX-VNNI kernels, and T-MACEMU, which runs it again, with it; the sources before this change fail in the same 14, and the run with a full batch that the build with 256 has in addition makes them 16. T-DNCHAT missed a count that depends on time once with 256, beside other checks, and passed three times alone. T-VERSION, T-QSA, T-DENSE, T-PLACE and T-INSTALL know the choice. An independent review found no fault in the engine; what it found in the installer's count of the memory and in the checks is corrected. Not run: T-TOK, T-FWD, T-CHAT and T-CTX with the model, and the option on any other machine. Not measured: the first server with 256 since [D48](#d48).

<a id="d193"></a>**D193 - The copy of the weights in pages of 2 MB, with AVX-512 and one memory node (2027-01-02, on request: the fastest combination for the Ryzen's service).**

Every pass reads most of the 2.4 GB that `model_localize` copies out of the file. In pages of 4 KB that is 600,000 entries of the page table, far more than the processor keeps. On the first server large pages were 20% slower ([D36](#d36)), because the kernel put them on the wrong one of two memory nodes. On the Ryzen, which has one node, the question had stayed open: on 2026-12-31 the kernel had 76 MB of such pages to give ([the record](machines/ryzen7950x.md#the-eighth-time-2026-12-30-d141)). In the night to 2027-01-02, with memory free, it gave all of it.

*Which memory gains.* The server with batches of 256, `alloc` replaced so that it asks for one kind of area at a time; the eight requests above, the same text in every run:

| Pages of 2 MB for | Held | Written, tokens a second | Prompt, tokens a second |
|---|---|---|---|
| nothing | 0 | 39.20 | 324.8 |
| the copy of the weights | 2,434 MB | **40.08** | 324.1 |
| areas of 2 to 128 MB | 1,466 MB | 39.19 | 323.9 |
| areas of 200 to 2,200 MB | 1,266 MB | 39.23 | 325.1 |
| areas above 2,700 MB | 4,000 MB | 38.93 | 311.3 |

One run each. Only the copy gains. Then this program and the one that differs from it in nothing but these pages, in turn, the order changed from round to round:

| | Small pages | 2 MB pages |
|---|---|---|
| The eight requests, written, tokens a second | 39.03, 39.10, 39.18 | 39.93, 39.91, 39.88 |
| Fourteen longer ones, 3,920 tokens written | 37.12, 37.19 | 38.02, 38.05 |

The prompts take the same time with both. On a machine with one more program at work the gain is hard to see between two runs ([the record](machines/ryzen7950x.md#the-ninth-time-2027-01-02-d192-d193)): it is smaller than what such a program takes. The largest areas hold the states of sequences, of which a server touches a few pages here and there; each of them is then filled with zeros in pieces of 2 MB, and prompts are 4% slower.

*What was built* (`src/zzpage.s`). `loc_alloc`, in the place of the one call of `alloc` in `model_localize` and of the same length, asks the kernel for large pages for an area of 4 MB or more (`madvise`, `MADV_HUGEPAGE`), with the AVX-512 kernels and one memory node that is known to be the only one, as [D148](#d148) does. Everywhere else the call is `alloc`. Where the kernel has no such pages it gives small ones, and where an administrator has turned them off it gives none; nothing fails. So a server that starts when the memory is in pieces is as fast as before, and one that starts with memory free is about 2% faster for as long as it runs.

*Left out.* Joining the pages later (`MADV_COLLAPSE`), which could not find memory either when it was short ([the record](machines/ryzen7950x.md#the-eighth-time-2026-12-30-d141)). A copy of the experts too (`INFERASM_MEM=copy`), which would put all weights into such pages: the one run was ended after a minute, before it had a result, by the rule that gives the machine back to its other programs, and it is not for this server anyway, where it takes 22 GB more from them for good. A laptop with AVX2 and one node was not measured, so nothing changes there.

*Verified.* T-PAGE (new): 96 combinations of kernels, cpus, nodes and sizes, by the kernel's own account of each area; a changed length of the area or of what is advised fails it. The checks named under [D192](#d192) ran with both changes together. In the service, 2,434 MB of its memory lay in such pages after it was started.

<a id="d194"></a>**D194 - 50 tokens a second for code on the first server: measured, not reached, and three ways to it not built (measured 2027-01-01, recorded 2027-01-02, on request: 50 to 55 tokens a second for one stream of code from the agent framework).**

The request named three directions: a second branch of drafts or a shorter chain, kernels for the experts that the positions of a pass share, and a measurement of the service as the framework uses it. Each was bounded by a count or a measurement before anything was built, as [D45](#d45) was. No rule that can be built gives the 0.7% a change needs, so the engine is as it was; the figures further down that are above it belong to rules that know what none can know and to a bound that takes arithmetic as free. For the times the service was stopped for 69 minutes, on the owner's word; the counts of the probes say nothing about time.

*Where the service stands.* A server with the options of the service (`-s hermes -R 2 -c 4`, the draft block of [D85](#d85), its list, `-P`; without `-k`, `-K` and `-L`), a new one for each round, one request at a time, temperature 0, no reasoning, nothing else of this program running. Six tasks of 384 tokens and twelve code tasks of up to 512, six rounds in the order base, service, service, base, base, service: the base is commit `2ec8897`, the other the build the service runs (`fab3e984c8b338ee`, made again from commit `182715d` to the same bytes). 108 requests; the 18 texts are the same in every round and with both builds.

| Build | Tasks | Tokens | Tokens a second | ms a token | The three rounds |
|---|---|---|---|---|---|
| base | six of 384 | 6,912 | 44.97 | 22.24 | 44.08, 45.47, 45.39 |
| base | twelve of code | 17,781 | 47.48 | 21.06 | 46.68, 47.97, 47.80 |
| base | all | 24,693 | **46.75** | 21.39 | 45.92, 47.25, 47.10 |
| service | six of 384 | 6,912 | 45.44 | 22.01 | 45.58, 45.46, 45.27 |
| service | twelve of code | 17,781 | 47.99 | 20.84 | 47.98, 47.94, 48.05 |
| service | all | 24,693 | **47.25** | 21.17 | 47.28, 47.22, 47.24 |

50 tokens a second are 20.00 ms a token: 1.39 ms (6.5%) less than the base takes and 1.17 ms (5.5%) less than the service's build; 55 need 3.21 and 2.99 ms less. Of the drafts 84% were accepted in the six tasks (1,684 of 1,996) and 86% in the code (4,538 of 5,274). By task the medians go from 40.9 to 54.8 tokens a second, and one of 18 is at 50 or more. Between the builds no difference is shown: the base takes 1.06% more time a token over the three pairs (95%: 0.65 to 1.50), and 0.12% (-0.16 to 0.42) without the first pair, whose base round was the first server after the files were loaded. Two of the code answers were cut at 512 tokens before the name their check looks for.

One round each, so without a spread: four prompts about a heap, 51.2 tokens a second with the service's build and 51.5 with the base; contexts of 1,963, 2,442 and 9,061 tokens, 40.8, 44.2 and 43.7 to 44.0 over both.

This is not what the framework gets. The service's own log of the same day until it was stopped, requests that ran alone: 312 of them, 211,981 tokens, **26.31 tokens a second** (38.01 ms a token), 79% of the drafts accepted; 34.71 below 2,000 tokens of context (35 requests), 28.52 from 8,000 to 32,000 (13), 24.15 from 32,000 to 70,000 (105) and 25.28 above that (159). The load average was 26 to 33 from other work, and texts and settings were whatever the clients sent. So the short tasks are 6% from the target on a quiet machine, and the requests that are really made are at half of it. How much of that the long context takes and how much the other work on the machine was not taken apart: the requests below 2,000 tokens of context were at 34.71 under that load, and the three groups above 8,000 tokens are at 28.52, 24.15 and 25.28, and do not fall as the context grows.

*A position more in a pass* costs what [D102](#d102) counts with, 26 million cycles beside 124 for a pass, and not the third of a pass of [D45](#d45). `fwd -b N` on the same 48 tokens with the base build, its weights copied, 2.7 GHz taken for the clock:

| Positions | Runs | Million cycles a pass | A position more | of it the products of the experts and the output head | the dense Q8_0 products | Q4_K read, GB/s | Q5_K | dense Q8_0 |
|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 135.3 | | | | 79.6 | 77.8 | 75.6 |
| 2 | 2 | 156.9 | 21.6 (8.0 ms) | 11.9 | 3.7 | 79.6 | 79.6 | 71.7 |
| 3 | 2 | 176.9 | 20.0 (7.4 ms) | 11.3 | 5.0 | 81.0 | 80.5 | 66.9 |
| 4 | 2 | 204.5 | 27.6 (10.2 ms) | 13.0 | 2.8 | 77.7 | 78.3 | 64.5 |
| 8 | 3 | 309.6 | 26.3 (9.7 ms) | 11.7 | 10.2 | 71.7 | 73.4 | 42.3 |

The row of 8 gives the mean of the positions from the fifth on. A position is 15 to 20% of a pass and not a third, because positions share experts: counted in 720 passes of five tasks of 400 tokens, 24.9% of the experts two positions choose are the same, 35.0% of three, 39.5% of four and 49.0% of eight, so a position more reads about 245 to 320 MiB of experts where one alone reads 637.5. The time that count predicted for the experts, 4.2 to 5.5 ms, was then measured as 4.2 to 4.8, with the output head's further activation in it, which the prediction left out. The draft block's own cost is not in `fwd`.

*The second branch, again* ([D45](#d45)). The count of D45 on the base of 2027-01-01: 651 rounds, 551 with drafts; the first draft was wrong in 51 of them and the second candidate right in 28. Slower (-) or faster (+) than the engine as it is, summed over the counted rounds with the costs the rule of `-s gain` counts with and with those of the table above; neither column is a time that was taken:

| The second candidate is verified | Costs of `-s gain` | Costs of the table above |
|---|---|---|
| in every round with drafts | -12.41% | -8.72% |
| by the best rule on its probability | -0.03% | 0.00% |
| only where it is right, which no rule knows | +0.83% | +0.96% |
| beside the first, in rounds whose first draft is flat | +0.02% | +0.15% |

Not built, as before: what can be known when the round begins gives nothing.

*Ending a chain at its first wrong draft.* The positions behind the first wrong draft of a round are 2.31% of all cycles (3.52% in the code tasks; 1.87% with the costs of the table above), and that is what a rule that knew them would save; one that drafted nothing wrong at all would save 4.94%. With what is known at that moment a threshold chosen on the same rounds gives 0.15%, one chosen without the task it is judged on 0.08% (0.10 and 0.05 with the costs of the table), and the code tasks lose 0.08 to 0.16%. Drafts hold deep into a chain: 91% of the first and 76% of the eighth are accepted, so there is little to cut. Not built.

*A kernel for experts that several positions read.* The experts' products run at 78 to 81 GB/s up to three positions, where the bus gives 91.5, and no slower with three than with one: what they lack is the start and the end of a product ([D46](#d46)), not arithmetic. From four positions on they slow down, the Q4_K ones by 4% at four and 11% at eight against three. Blocks of experts read by four positions or more are 5.19% of the blocks and 16.3% of the choices, and 72.6% of the passes have three positions or fewer. If the arithmetic of those blocks cost nothing beyond the bus, the experts' products would take 2.2% less time, 0.8 to 1.5% in tokens a second. That is an estimate and a bound, not a gain to expect: it takes the arithmetic as free and counts the Q5_K and Q6_K layers with the cycles of Q4_K. Not built.

*Open, and not measured.* In 416 of the 551 rounds every draft was accepted, so one draft more may gain where a shorter chain cannot; the probe does not record the token a longer chain would have drafted, and a count with it comes before anything else. Such a chain meets the dense Q8_0 products, which fall from 75.6 to 42.3 GB/s at eight positions while the experts' Q4_K products fall by a tenth and the Q5_K ones by 6%. And the service's own requests are much further from the target than the short tasks, by the long context or by the load beside them.

*Limits.* Two runs for each number of positions, three for eight, 0.2 to 2.6% apart, so the step from one row to the next may be off by 3 million cycles, the one from three to four positions too; four of fifteen runs were left out, because another trial or a program that held the files in memory ran beside them. `fwd` reads the tokens of a prompt, which shared 29.8% of their experts at three positions and 52.9% at eight, where the drafts of the count share 35.0 and 49.0. That a request of the log ran alone is read from the counter of shared passes. The fourth pair that would settle the first round between the builds was not run. Not measured: several requests at a time, the framework's own client end to end, the counters of the memory controllers (`perf_event_paranoid` is 4). No check with the model ran on the two builds, and none of this project's checks ran for this record, since nothing in the program changed. The probe of the drafts, the counter of the experts and the program that sends and times the requests are not in `main`; with their symbols off the first two leave 69 of 70 objects as the base has them, the other differing in the identity of the build alone. The records of the runs are on the server, not in the repository. The service has answered since 21:59:52 UTC of 2027-01-01 with the same binary and its four kept conversations.
