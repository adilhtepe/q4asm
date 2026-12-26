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
(30 s per read).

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
- `{"type": "json_schema", ...}` gives the same: an object, the schema is not enforced.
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
were not before; what the cost should be is open.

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
([the machine's record](machines/dl360p.md#the-served-model-since-2026-12-25)); "the installed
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
([machines/dl360p.md](machines/dl360p.md#the-served-model-since-2026-12-25)); prompts are read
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
