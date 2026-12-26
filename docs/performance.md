# Performance

Where the time of a token goes, what made the engine faster, what did not, and where the
limit is. This page tells the story; the measurements with their dates and conditions are
recorded in [plan.md](plan.md) and in [decisions.md](decisions.md) (D12 to D84), and those
files own the numbers. All of it is about the first server; what was gained on a Ryzen 9
7950X is in [machines/ryzen7950x.md](machines/ryzen7950x.md).

## Where it stands

![Generation speed: q4asm and llama.cpp](img/speed.svg)

| | llama.cpp server | q4asm | q4asm `-s auto` ([D81](decisions.md#d81)) |
|---|---|---|---|
| A 430-token file written again with one name changed | 23.3 tokens/s | 71.4 | 72.2 |
| New code | 16.3 | 36.9 | 40.1 |
| Turkish prose | 15.4 | 29.5 | 30.2 |
| English prose | | 29.8 | 29.6 |
| A task the server did before, in a new conversation ([D32](decisions.md#d32)) | | 42.7 | 43.7 |
| A request asked again | | 72 to 77 | 73 to 78 |
| The next answer in a conversation of 65,000 to 72,000 tokens ([D56](decisions.md#d56)) | | 43.1 (39.4 with the framework's sampling) | 43.7 (41.5) |
| Prompt processing | 32 to 46 | 72 to 104 | |
| A prompt of 17,327 tokens ([D61](decisions.md#d61), [D66](decisions.md#d66), [D68](decisions.md#d68) to [D75](decisions.md#d75)) | | 173 s (100 tokens/s) | |
| Plain decoding, no drafts | | 22 passes/s | |

The q4asm columns are the server's own timers, all tokens of an answer over the time
from the end of the prompt, measured on 2026-12-14 with another session's tests on one
or two cores (earlier versions of this table held the client's figure, which leaves
the first round of an answer out and is up to 1% higher). With `-s auto` the drafting
thresholds follow the text.

Generation speed depends on the text. Text that repeats its context (an edit, a file
written again, a quotation) is verified many tokens at a time and runs at 45 tokens per
second and more. New text runs at 30 (prose) to 37 (code), to 40 with `-s auto`, and
at 43 when the server generated similar text before, in any conversation
([D32](decisions.md#d32)).

## The limit is the memory bus

![Where the time of one pass goes](img/budget.svg)

One pass reads 2.9 GB of weights. A program that does nothing but read memory, with 24
threads placed as the engine places them, gets 91.5 GB/s out of this server. So:

- 31 passes a second is the bound for plain decoding. The engine makes 22.
- Every token beyond one a pass is a draft that was right. When this bound was first
  worked out a pass yielded about 1.3 tokens of new text, which put it near 41 tokens
  per second ([D20](decisions.md#d20)). It moves with the drafts: a better draft block
  ([D39](decisions.md#d39)), a head that knows the conversation's tokens
  ([D41](decisions.md#d41), [D57](decisions.md#d57)) and thresholds that follow the text
  ([D81](decisions.md#d81)) made more of them right.
- The goal of 40 tokens per second is reached on new code with `-s auto` (40.1) and
  passed where text repeats its context. Prose, where fewer drafts are right, runs at
  30.

**The arithmetic of one token is free.** With the multiply instructions of the Q8_0 kernel
replaced by plain loads, a 26 MB product runs at 84.7 GB/s; the real kernel runs at 84 GB/s
(`bench-mv`, 2026-12-08). Small products (2 MB) take the time the bus needs for 2 MB.
Faster kernels would change nothing for a pass of one token. The arithmetic of the
further tokens of a pass is not free by itself: the kernel needs about 6 cycles per 32
weights from a cache (the one port that multiplies would allow 4.3,
[D68](decisions.md#d68)), and that work hides behind the wait for memory only when it is
done while the weights are being read ([D24](decisions.md#d24)).

What separates 21 passes from 31 is time in which the bus is not full, and memory that is
read beyond the weights. A rough account from the timers of the engine:

| Where | Share of a pass |
|---|---|
| The main thread alone between two products (norms, the router's choice, quantizing activations) | 11%, measured; idle threads use part of it to prefetch |
| Start and end of about 490 products, 5 microseconds each by a fit over products of all sizes | about 6% |
| Products run at 74 to 84 GB/s instead of 91.5 | about 8% |
| Jobs that are not products: the state of linear attention read and written, attention over its cache | about 7% |

There is one way around the bus: read fewer bytes per token. Speculative decoding does it
without loss. Storing the Q8_0 weights with fewer bits does it with loss: at 4 bits
generation is 11% faster and the perplexity 4 to 13% higher
([D14](decisions.md#d14)); the option exists (`-q`), is off, and was not adopted.

## How the speed was reached

![How the speed was reached](img/steps.svg)

In the order they were made, each kept only after the same checks passed:

1. **Integer kernels on the quantized rows** ([D8](decisions.md#d8)). The first correct
   version dequantized every row to f32 and ran on one thread: 0.5 tokens/s. Quantizing the
   activation once per product and multiplying in integers, on 24 threads: 7.8.
2. **Fewer, larger jobs.** The 8 experts of a block as one job instead of 16: 10.3.
3. **Nothing heavy on the main thread.** A vector `exp`, the delta rule of linear
   attention and the attention heads on the worker threads: 15.9.
4. **The two sockets** ([D9](decisions.md#d9)). A private copy of the weights with each
   half of every matrix on the socket that reads it, Q8_0 rows rearranged into one
   stream, element-wise work after a product done inside its job: 20.
5. **Speculative decoding** ([D13](decisions.md#d13), [D17](decisions.md#d17)). Drafts
   from the model's own draft head, and copy drafts on text that repeats: 21 to 26 on new
   text, 40 and more on rewritten text.
6. **Batches without waste** ([D18](decisions.md#d18), [D19](decisions.md#d19)). Kernels
   that unpack a block of weights once for several tokens; the per-token work of a batch
   on the worker threads. Prompts went from 49 to 65 tokens/s.
7. **Attention over a long context** ([D20](decisions.md#d20)). After a 3874-token
   prompt, 14% faster: scores, softmax and the weighted sum as three jobs that share the
   reads, and the value slices gathered before they are summed.
8. **The thread pool itself** ([D21](decisions.md#d21), [D22](decisions.md#d22)). Shared
   words laid out by pairs of cache lines, idle threads that prefetch the next product,
   fixed shares for small products: about 6% together.
9. **Less waste on the bus** ([D22](decisions.md#d22)). The kernels of the experts and of
   the output layer ask for their weights ahead, and the state of linear attention is
   written without first being read: 1 to 3% more.
10. **What a draft costs** ([D24](decisions.md#d24)). A position added to a pass cost 37%
    of a pass of its own, of which the weights it reads explain a third. Two measures
    against the rest: the short work per token between two products is shared with two
    neighbouring cores instead of being done by the main thread alone or handed to all
    23 workers, and the state of linear attention is walked once per pass, row by row for
    all tokens, instead of once per token. And the Q8_0 kernel multiplies a row with up
    to four tokens' activations while it is being read, instead of reading it again from
    a cache for each. Generation with drafts 7% faster, prompts 6%.
11. **A better draft block** ([D39](decisions.md#d39)). Qwen's draft block of 2026-12-07,
    taken from a file of its own: 2 to 8% fewer cycles on raw text, 0.6 to 1.9% more
    tokens per second on new text in a chat.
12. **The draft head on both sockets** ([D40](decisions.md#d40)). The rows the draft head
    reads all lay in the memory of one socket; a copy split like any matrix makes a
    draft step a quarter shorter: 2 to 3% more tokens per second on new text in a chat.
13. **Drafts for Turkish** ([D41](decisions.md#d41)). The draft head scored only the
    first 65,536 tokens, and 40% of the tokens of Turkish prose lie above them. With the
    rows of a list of the tokens of Turkish, English and code text: 9% more tokens per
    second on Turkish, code and English as before.
14. **A third draft** ([D42](decisions.md#d42)). The updated draft block is right about as
    often at its second and third drafts as at its first on code; a third draft is made
    while at least 80% of the first drafts were right lately: 1.5% more on new code, 0.7%
    on Turkish.
15. **The delta rule of a batch in quarters of heads** ([D43](decisions.md#d43)). Its job
    had one unit per head, 16 heads for the 12 threads of a socket, so it lasted as long
    as two heads. Rows of a head do not depend on each other; with a quarter of a head as
    the unit, 0.9 to 2.3% fewer cycles with drafts and for prompts, and 1.8 to 3.1%
    more tokens per second through the server.
16. **The feed-forward half's own work beside its products** ([D44](decisions.md#d44)).
    For a single token, silu(gate) times up of the experts and the weighted sum of their
    outputs are done by the main thread while the shared expert's products run, which do
    not read them: plain decoding 2.3% faster, the rest unchanged.
17. **Prompt batches of 128** ([D48](decisions.md#d48)). A batch's fixed costs come half
    as often; the experts read a third fewer bytes but take as long, since in a prompt
    every product is bound by arithmetic. Prompts 1.2-1.8% faster, a prompt of 17,327
    tokens through the server in 240 s (72 tokens/s, 70 before).
18. **Checkpoints spread over the whole sequence** ([D49](decisions.md#d49)). Not a faster
    pass: a new conversation that begins like an earlier long one goes back into what they
    share instead of processing it again, where only the last 4,000 tokens of a long
    prompt had checkpoints.
19. **A pinned checkpoint where new conversations part** ([D50](decisions.md#d50)). Not
    a faster pass either: the next new conversation of an agent framework goes back to
    128 tokens before the end of what it shares with the one before, where the framework's
    sessions of 2026-12-10 went back 2,800 to 6,400 tokens before it (40 to 160 s each).
20. **A further draft only after one at least 0.95 probable** ([D51](decisions.md#d51)).
    Fewer later drafts that are wrong: 3.2% more tokens per second on Turkish, 1.3% on a
    request close to an earlier answer, the rest unchanged.
21. **The ends of the last six prompts among the checkpoints** ([D52](decisions.md#d52)).
    An agent framework sometimes goes back a few turns and goes on from an earlier
    answer; such a request now goes back to the end of that turn's prompt, where one of
    the framework's took 7,000 tokens again (about 100 s).
22. **The checkpoint a parting request went back to is pinned** ([D53](decisions.md#d53)).
    A prompt asked again with another end goes back as far the second time: after a
    context of 59,175 tokens, 27 s instead of 93 s. Prompt speed itself does not fall with
    the context: 66 to 74 tokens/s for 1,750 new tokens after 2,000, 17,000 or 59,000.
23. **The lookup tables without the disk** ([D54](decisions.md#d54)). A token reads 17
    rows of two tables from the mapped file; for text nobody ran before they are not in
    the page cache, and on this server each cost most of a millisecond, on the main
    thread, outside every timed section. Now the rows are asked for ahead and fetched on
    the threads, a pass at start places the state before anything takes its memory, and
    with `-P` the tables are in memory: text never seen 12 to 38% faster in generation
    (English 20.7 to 28.1 tokens/s, Turkish 21.2 to 29.3), a prompt of new text 15 to 18%
    faster; text seen before 2 to 5% faster.
24. **Float rows once for all their activations** ([D55](decisions.md#d55)). The rows of
    the f32 and bf16 tensors (the mixers) were unpacked onto the stack for every
    activation, 128 times in a prompt batch. Once per row: prompts 2.0% faster.
25. **The 512 best pools in two passes** ([D56](decisions.md#d56)). In a long context
    every token chooses the 512 best of up to 18,000 pools of four positions; the choice
    read all scores five times, on one thread for a single token. One count of all
    scores, then the last bucket alone: decoding in contexts of 65,000 to 72,000 tokens
    1.4% faster, 1.0% with drafts.
26. **The draft head follows the conversation** ([D57](decisions.md#d57)). The head
    scores 65,536 of the 248,320 tokens, and a token without a row cannot be drafted. Of
    the tokens of the agent framework's answers it held 92.6%; the missing ones are
    mostly names and words that the conversation already contains. Its last 2,048 rows
    now go to the tokens of the prompt it does not hold: 99.7%, and answers in those
    conversations come 2.6% faster.
27. **A conversation switch copied on all threads** ([D58](decisions.md#d58)). The agent
    framework changes conversation in two of five requests, and each change copied the
    caches and checkpoints of two conversations, 5 GB, on one thread. On all threads a
    request that switches starts 1.3 to 2.3 s sooner.
28. **Float rows in groups** ([D59](decisions.md#d59)). The router and the indexer's
    projections are float matrices of a few hundred rows. In a prompt batch a thread
    had one or two of their rows at a time and went through all 128 activations (1 MB)
    for each. Now it takes its rows whole, unpacks them into the second-level cache and
    multiplies each activation with all of them, two rows at a time: prompts 1.3%
    faster.
29. **Smaller chunks at the end of a job** ([D60](decisions.md#d60)). In a prompt batch
    the products are arithmetic, not memory, and a thread that has finished its last
    chunk waits for the others with nothing to gain: 6% of a prompt. The last chunks of
    such a job now shrink to a quarter, so the threads end closer together: prompts 1.1%
    faster.
30. **Small matrices of a batch in one piece a thread** ([D61](decisions.md#d61)). What
    [D59](decisions.md#d59) found for the float matrices holds for every matrix below
    4 MB: its fixed shares come in parts of two or three rows, and each part took the
    128 activations of the batch (300 KB) through the caches again. One chunk a thread
    instead: prompts 2.3% faster.
31. **The draft block's caches without its attention** ([D62](decisions.md#d62)). After
    every pass the draft block's attention cache gets the keys and values of the new
    tokens. That ran the block's whole attention, whose result nobody read; now only
    what fills the cache. Generation in a long conversation 2% faster. The timers of a
    pass do not see this part of a token (13% of generation lies outside the passes);
    the server's own time does.
32. **The sampler under the tool grammar** ([D63](decisions.md#d63)). A request with
    tools is sampled under the grammar of its tool list. Inside a tool call fewer tokens
    are allowed than the sampler wants candidates, so it put all 248,320 tokens to the
    grammar's reader for every token: 20 million cycles, a seventh of a pass. A set of
    the bytes the reader takes next now drops nearly all of them by their first byte.
    With [D62](decisions.md#d62): the framework's requests 7.1% faster, 34.0 tokens a
    second where they were 31.6, the same answers.
33. **The tool of a call, looked up once** ([D64](decisions.md#d64)). The server offers
    the fixed parts of a tool call as drafts, and looked for the call's tool in the
    request document before every token: through the whole conversation to the tool
    list. Once a call now: the framework's requests 1.2% faster.
34. **First bytes, sixteen at a time** ([D65](decisions.md#d65)). Where the grammar
    allows only a handful of tokens, every token's first byte was still tested alone.
    Sixteen at a time with two table lookups: another 0.9%, 34.7 tokens a second.
35. **The pool scores of a long prompt** ([D66](decisions.md#d66)). In a context beyond
    2,051 tokens the indexer scores every pool of four earlier tokens for every token of
    a batch. It went through all 128 queries for each pool, and the queries lie in the
    tokens' workspaces on the same cache lines, so they came from the third-level cache
    every time; and the four heads of a score were computed one after the other, the
    multiplier idle two cycles of three. Queries side by side, 8 tokens at a time, the
    four heads together: the job takes a third of what it took, and a prompt of 4,330
    tokens at the end of a conversation of 65,000 to 72,000 is 4.5% faster (76 tokens a
    second).
36. **The sum of the values, two heads a pass** ([D67](decisions.md#d67)). A 256-bit load
    takes a cycle on this processor, so a float sum with an operand in memory is bound
    by what it loads, not by the multiplier. The weighted sum of the values in attention
    converted its half floats inside the sum, once for each of 8 heads; converted once
    and added up for two heads together it takes half the cycles (4.5 a cell and head
    where it took 9.2). A long prompt in a long context another 2.1% faster,
    generation there 0.7 to 1.3% (38.4 tokens a second with drafts at temperature 0),
    a prompt of 2,700 tokens 1.1%.
37. **The Q8_0 values of four blocks interleaved** ([D68](decisions.md#d68)). Half the
    time of a prompt is the Q8_0 product from a cache, and it was taken to be at the
    limit of the processor's ports. A program with the step of the kernel alone showed
    it is not: the same instructions with ready inputs run in 35 cycles for 256 weights,
    the step took 51, and it gets longer by what is added after its last multiply. The
    sums of its eight blocks were three levels of horizontal adds, 18 operations and 9
    cycles. With the values of every four blocks stored interleaved (and the activation
    in the same order) a multiply leaves one sum per block, and six plain adds do it.
    The results are the same bit for bit. A prompt of 2,700 tokens 2.6 to 3.1% faster, a
    long prompt in a long context 2.2% (79.5 tokens a second), generation there 0.9%
    (38.6 tokens a second with drafts at temperature 0), a prompt of 17,327 tokens in
    210 s. The same layout had been tried in [D24](decisions.md#d24) and dropped after
    a measurement on one thread that showed no difference.
38. **A Q8_0 kernel for rows in a cache** ([D69](decisions.md#d69)). Of the 128
    activations of a prompt batch, 124 are multiplied with rows that the first pass
    left in the second-level cache, and they ran the kernel made for reading from
    memory: four prefetches a step that fetch nothing, and a float part at the end of
    every step that the next step waits behind. A kernel without the prefetches and
    with the float part of a step in the middle of the next one, the same sums in the
    same order: a prompt of 2,700 tokens 3.7% faster, a long prompt in a long context
    2.7% (81 tokens a second), a prompt of 17,327 tokens in 199 s (87 tokens a second).
39. **The weights of two K sub-blocks interleaved** ([D70](decisions.md#d70)). The
    experts' formats keep a scale for every 32 weights (16 in Q6_K), and every
    sub-block had a multiply of its own for that scale; with a block unpacked once for
    the 11 activations of a batch, that step is bound by the multiplier. In the private
    copy the weights of every two sub-blocks now lie interleaved, their sums of
    products fit one vector of words, and one multiply applies both scales: 25
    multiplies for 256 weights and an activation where there were 29, 29 where Q6_K had
    37. The same sums, bit for bit. A prompt of 2,700 tokens 2.5% faster, a long prompt
    in a long context 2.5% (84 tokens a second), generation with drafts 1.4 to 1.9%
    (39.8 tokens a second in a long conversation), a prompt of 17,327 tokens in 194 s
    (90 tokens a second).
40. **Fewer instructions around the K products** ([D71](decisions.md#d71)). These
    steps follow the number of their instructions more than any port: the Q8_0 step
    gets slower with one load fewer and one instruction more. So what a pair of the K
    kernels does beside its products was cut: the activation's sums per 32 stored
    once instead of added up in every pair, the two scales of a pair from one
    broadcast and two packed multiplies, the offset of Q6_K from scales stored times
    -32, the place of a block in an activation computed once a block. A prompt of
    2,700 tokens 1.3% faster, a long prompt in a long context 0.9%.
41. **Two activations a pass over rows in the cache** ([D72](decisions.md#d72)). A
    fifth of the instructions of the Q8_0 step work on the weights alone (their
    absolute values). With two activations in one pass they are done once for both:
    95 instructions a step and activation where there were 106, and the rows go
    from the second-level cache to the first half as often. The same sums in the same
    order for each activation. A prompt of 2,700 tokens 5.9% faster, a long prompt in
    a long context 4.2% (88 tokens a second), a prompt of 17,327 tokens in 181 s (96
    tokens a second).
42. **The same for a token and its drafts** ([D73](decisions.md#d73)). The kernel that
    multiplies a step of a Q8_0 row with up to four activations while it is read, the
    kernel of every drafted pass, repeated the work on the weights for each activation.
    Done once for all of them, a step takes 38 cycles an activation where it took 46.
    Generation with drafts 2.6% faster (41.5 tokens a second in a long conversation at
    temperature 0, 38.3 with the framework's sampling).
43. **Two activations a step in the K kernels** ([D74](decisions.md#d74)). The experts'
    kernels unpack a block once and multiplied it with each activation alone, loading
    the unpacked weights again for each. Two activations a step load them once: 22
    instructions for 64 weights and two activations where there were 26. A prompt of
    2,700 tokens 2.9% faster, a long prompt in a long context 2.4% (92 tokens a
    second), a prompt of 17,327 tokens in 179 s (97 tokens a second).
44. **Four activations a pass over cached Q8_0 rows** ([D75](decisions.md#d75)). The
    passes after the first over the Q8_0 rows of a thread, in the cache by then, took
    two activations each; with four, what depends on the weights alone is done once for
    four. A prompt of 2,700 tokens 1.2% faster, a long prompt in a long context 0.8 to
    1.0%, a prompt of 17,327 tokens in 174 s (99.5 tokens a second).
45. **The kernel of a token and its drafts addresses them by the step**
    ([D76](decisions.md#d76)). No pointer advanced for each activation every step, no
    pointer to its scales loaded every step: 365 instructions a step for four where
    there were 373. Drafted code 1.7% faster, generation with drafts in a long
    conversation 0.8%.
46. **One version of the delta-rule state a pass of drafts** ([D77](decisions.md#d77)).
    The pass of a token and its drafts wrote the state of every position, about 200 MB
    a pass in drafted code, though only the accepted one is kept. It now writes the
    last and keeps each token's inputs; when drafts are rejected, the accepted version
    is computed from the first with the same arithmetic. Drafted generation 2.2 to 2.5%
    faster.
47. **The draft head with 4 bits a weight** ([D78](decisions.md#d78)). The draft head
    computes 65,536 rows of the output layer, which this model stores as Q6_K: 110 MB
    read every draft step, about half of the step. The head's rows only choose drafts,
    and every draft is checked by a pass with the output layer as it is, so they are now
    stored with 4 bits a weight and an f16 scale for every 32 (76 MB). The drafts that
    are accepted hardly change, the text not at all. Drafted code 1.2% faster, with the
    model's own draft block 2.0%; Turkish unchanged, where the coarser rows lose two of
    85 accepted drafts.
48. **Thresholds for the drafts that follow the text** ([D81](decisions.md#d81)). Fixed
    thresholds gain on one text what they lose on another; the table below holds such
    attempts. With `-s auto` the engine takes them from one of three sets before
    every round, by the share of recent rounds whose first draft was right: where
    drafts are mostly right it drafts from a lower probability and up to eight deep,
    where they are not a draft must be more probable than the default asks. The draft
    head follows the tokens of the answer as it follows the prompt's. New code 8.2%
    faster (40.1 tokens a second), Turkish and a task done before 2.3%, the file
    written again 1.1%; the next answer of a long conversation 1.4% at temperature 0
    (43.7) and 5.2% with the framework's sampling (41.5). English prose is 0.6%
    slower, so it is an option and not the default. The text is the same, token for
    token. The tokenizer, in the same step, merges pieces of 32 symbols and more eight
    symbols at a time: 65,000 letters without a space in 190 ms where they took 643,
    ordinary text unchanged.
49. **Drafts by what they are expected to gain** ([D84](decisions.md#d84)). The draft head
    is too sure of itself, by an amount that depends on the depth of the draft, and what
    a draft adds to the cost of a pass is known. With `-s gain` the share of such drafts
    that are right is read from a table, multiplied along the chain, and a draft joins
    the round while that share is worth its cost; a copy starts as rounds the draft head
    checks and goes on without draft steps once it has held for 16 tokens. Against
    `-s auto`, on a night with other sessions' work on the machine: new code 6.1% faster
    (44.5 tokens a second against 42.0), English prose 3.4%, Turkish prose and text
    written again level; eight fixed prompts timed at the client 9.1% (code) and 6.3%
    (Turkish); answers to questions on a context of 102,000 characters 3 to 14%. A
    routine copied out of that context is 0.9% slower; 20 copy requests measured as a
    class are level (+1.3% over all, single requests 4.6% behind to 12.8% ahead). The
    service runs with it since 2026-12-17. The text is the same, token for token.
50. **A draft block trained for the texts the server writes** ([D85](decisions.md#d85)). The
    draft block was trained on this machine on 1,404 synthetic requests the model itself
    answered (Turkish prose, code, English prose); the model's own weights are as they
    were. On text kept apart its first draft is right on 69.8% of Turkish positions instead
    of 63.8%, on 91.3% of code instead of 90.6%. Such a block needs its own table for
    `-s gain`, which the file of `-M` can now bring. Against the downloaded block, three
    rounds in turn: the eight fixed prompts 6.8% (code, 42.7 tokens a second against 40.0)
    and 8.4% (Turkish, 33.4 against 30.8) faster, ten Turkish prompts 8.1%, sixteen
    requests 4.0%, copies level as sets; the code of eight longer prompts level (1.3% behind
    in one chain, 1.2% ahead in the next). The text is the same, token for token. The weights are not in this
    repository.
51. **A draft head in two stages, and kernels for passes with drafts** ([D86](decisions.md#d86)).
    A draft step computes 16,384 rows first and the rest of a head of 32,768 only when it is
    unsure; the output head takes four tokens at a time; the batch job of the delta rule takes
    nine tokens at a time; `-s gain` has higher first thresholds and a longer list. About 2 to 3% on code
    and 1% on Turkish, by the best round of each prompt on a disturbed night; not yet
    repeated on a quiet machine.

## What did not help

Each of these was built and measured, and is recorded with its numbers in the decisions.
They are listed because the reasons are more useful than the attempts.

| Tried | Result | Why |
|---|---|---|
| 2 MB pages for the weights | 70% slower | the kernel placed them all on one socket |
| 48 threads | 13% slower on a batch of 32, 41% on a prompt of 2,700 tokens ([D81](decisions.md#d81)) | two hardware threads share a core's caches and requests |
| Helper threads on the sibling hardware threads that only prefetch | 52% slower | 24 more threads watching the job word cost more than any fetch gains |
| Finer chunks, per-socket counters, no stealing between sockets | within 0.5% | the bus is the limit, not the hand-out |
| Fewer rows of the output layer for drafts | nothing | the draft head is already cheap |
| An uneven split of large matrices between the sockets | nothing | both sockets are equally fast on large products |
| One kernel per segment, so that matrices of different formats share a job | 1 to 4% slower | the dispatch per segment costs more than the saved job |
| 6 or 5 bits for the Q8_0 weights | slower with drafts | unpacking costs what the smaller read saves |
| Prefetching the attention cache | nothing | the cost was a cache conflict, not latency |
| The work per token of a token and its drafts as a job for all threads | nothing | waking 23 threads costs what the three short calls take |
| Shared words of the pool moved once more, by which thread reads them together | 0.1 to 0.2% | what the layout could give, it had given |
| The delta rule of a single token in parts of heads | nothing | that job reads and writes 4 MB of state per block in about 95 microseconds, 44 GB/s; more units do not shorten it |
| The beta/alpha product of a linear-attention block in the job of its qkv/gate product ([D47](decisions.md#d47)) | plain -1.1%, Turkish +2.0%, the rest within 0.9% | 30 jobs fewer a pass, but the small product lengthens the tail of the large one by what its own job cost |
| Other prefetch distances for the kernels (Q8_0 1024 or 2304 bytes, K formats 512 or 1152) and `prefetchnta` ([D46](decisions.md#d46)) | within 0.5% | a product is slower than the bus by its start and end, not by when it asks for its weights |
| A second branch of drafts: the draft head's second candidate verified beside the first ([D45](decisions.md#d45)) | not built: at most 0.6% by a count of its hits | a position costs a third of a pass, since each token reads its own experts |
| The weighted sum of the experts and the combine of the mixer done by the threads that compute the rows of bo ([D44](decisions.md#d44)) | prompts 0.7 to 1.0% slower, a single token not faster | in a batch the products are arithmetic, and work added to them lengthens them |
| Bookkeeping of fixed shares on lines of their own, threads helping others only after a while ([D43](decisions.md#d43)) | plain decoding up to 1.3% faster, drafts 1.4 to 2.8% slower | in a batch's product a thread often finishes late, and helping at once is what balances it |
| Tiles of rows and groups of activations for large batches | slower | a run per activation over rows in the cache is already at the speed of the kernel |
| Other thresholds for the drafts, after drafts became cheaper, and again with the new draft block | within the spread | more drafts gain on one text and lose on another |
| The routers' f32 matrices, whose values are all bf16 values, stored as bf16 | prompts 1.4% slower, plain decoding 1.2% faster | a prompt widens each row back to f32 once per batch token |
| The new draft block in Q8_0 instead of Q5_K | no faster | its drafts are not accepted more often, and it reads 1.6 times the bytes |
| The draft block's attention over the last 1,024 or 2,048 cells instead of the indexer's choice ([D79](decisions.md#d79)) | long conversations 3% slower with drafts at temperature 0, 0.7% with sampling | the scoring it saves is cheap; the drafts lose what the indexer finds far back |
| A first draft only from 0.70 probability instead of 0.55, after the 4-bit draft head ([D79](decisions.md#d79)) | the standard workloads up to 1% faster, the server's requests and long conversations unchanged | as in D51: what a threshold gains on one text it loses on another |
| Copies from any of the last eight places of the four tokens whose next token is the draft head's ([D79](decisions.md#d79)) | temperature 0 0.6% faster, the framework's sampling 1.6% slower | under sampling the older places are wrong more often |
| A new copy only one draft longer than the last copy round accepted ([D79](decisions.md#d79)) | long conversations 4.6 to 4.8% slower | a short copy takes the place of the draft head's drafts and of a longer copy that would have been right |
| A new copy of two drafts instead of four, with `-s auto` ([D81](decisions.md#d81)) | long conversations at temperature 0 4.6% slower than the default thresholds; with four 0.6% faster | the same: the short copy is taken where the longer one would have been right |
| Copies only after six matching tokens instead of four ([D79](decisions.md#d79)) | the server's requests and long conversations unchanged | the tokens before the four rarely decide |
| The draft step's search for the most likely token as a vector search ([D79](decisions.md#d79)) | 0.17% | the search and the sum of the probabilities are 0.5% of generation together |
| The scales of Q8_0 rows between their values instead of at the start of the row, in a test program ([D79](decisions.md#d79)) | the same 91 to 92 GB/s | the bus is the limit either way |
| A faster form of the hyper-connection products ([D79](decisions.md#d79)) | not built | they read 1.58 MB per million cycles, faster per byte than the other Q8_0 products: their share is their size |
| The delta rule of a prompt in chunks (the WY form), which changes the rounding ([D79](decisions.md#d79)) | not built: it was decided against | the batch delta rule is 3.8 to 3.9% of a prompt and generation does not use it: at most about 2.6% of a prompt |

## Things worth knowing on this kind of machine

- **Measure the bus first.** The limit was found with a small program that only reads
  memory. No work on the kernels could have moved it, and knowing it early decides where
  the effort goes.
- **A shared counter is expensive across sockets.** Twenty-four threads taking chunks
  from one word spent nearly half the time of a 1 MB product on that word.
- **Cache lines come in pairs.** With the adjacent-line prefetcher on, a word one thread
  writes disturbs readers of the neighbouring line too. A 1 MB product was 2.5 to 3 times
  slower with an unlucky layout.
- **Strides of 1024 bytes are bad for a 256 KB L2 with 512 sets.**
- **Compare alternating runs only.** The speed of this server drifts by 2 to 3% over a
  night; two builds are compared by running them in turn, several times.
- **Time all of what a change can move.** A first draft below its threshold turns a round
  into a plain pass. Timers that covered only the drafted rounds missed those passes and
  reported a change of the drafts as 4% faster where the whole of generation was not
  ([D78](decisions.md#d78), [D79](decisions.md#d79)).

## Measuring

The engine has timers built in (`rdtsc` around the sections of a pass). `gen` prints them:

    ./q4asm -s 0 gen 300 "Write a detailed essay about ..." <split 1> <split 2>

    Mcycles: hc 5425 lin 13285 att 3869 ffn 10733 head 4598 ple 1185 (matvec 33900) total 38816 in-jobs 34513 waiting-for-others 6021
    in jobs (hc lin att ffn head ple rest): 3848 12626 3584 8961 4572 463 449
    type 31: Mcycles 18729 MB 548363 calls 108768

The first line is millions of cycles per section (mixers, linear attention, full
attention, feed-forward, output layer, n-gram embedding), the time inside products, the
total, the time inside jobs and the time the main thread waited for the other threads.
The second line is the part of every section that ran inside jobs; the difference is the
work of the main thread alone. The `type` lines give cycles, megabytes read and calls per
weight format, from which the bus speed of every kernel follows. `gen` also prints a
checksum of the model state, which tells whether a change altered any result. The total
counts the passes only, not the draft steps: a change on the side of the drafts is timed
over every call of `gen_next` ([D78](decisions.md#d78)).

| Command | Measures |
|---|---|
| `./q4asm -s 0 gen <n> <text> <files>` | plain passes, with the timers above |
| `./q4asm gen <n> <text> <files>` | the same with drafts, and how many were accepted |
| `./q4asm [-b N] bench-mv <tensor> <rounds> <files>` | one product, out of the caches, by weight format; with N activations |
| `python3 tests/bench_requests.py <port> <rounds>` | three requests through the server |
| `python3 tests/bench_live.py burst\|live <port>`, then `report` | requests that arrive while others run: a seeded set of requests, all waiting at the start (`burst`) or arriving at random moments at a multiple of the burst's requests per second (`live --load 0.75`); the time to the first piece of each answer and the gaps between the pieces as medians and 99th percentiles, tokens per second, every request's timings in `build/bench-live.jsonl` and the table made from that file (`report`). a fresh server for every run. `make check-live` checks the file against itself ([D88](decisions.md#d88)) |
| `python3 tests/bench_long.py <port> <characters>` | a long prompt (the project's own documents, cut at that many characters) through the server, twice |
| `python3 tools/replay.py prep\|run\|sample\|prompt <port>` | the requests saved with `-L`, again: `prep` once on a server with `-k <file>` to compute their state, then on any build with that file `run` (200 new tokens in each long context at temperature 0, in a minute, [D56](decisions.md#d56)), `sample` (the same with the sampling the requests ask for, four seeds, and a hash of every answer, [D63](decisions.md#d63)) or `prompt` (a new message of 5,000 characters at the end of each, [D66](decisions.md#d66)) |
| `build/membw 24` (`gcc -O2 -pthread -o build/membw tools/membw.c`) | what the memory delivers to 24 threads that only read |
