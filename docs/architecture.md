# Architecture

How a chat request becomes tokens, from the socket down to the rows of a matrix. This
page is an overview; the routines are documented where they are defined (rule
[R3](standards.md#r3)), the code map with one line per file is in
[agent-engineering.md](agent-engineering.md#code-map), and the reasons for the design are
in [decisions.md](decisions.md).

![From a chat request to the two processor sockets](img/overview.svg)

## The modules

```mermaid
flowchart TB
    subgraph front [Server]
        http["http.s<br/>socket, request, routes"]
        fib["fiber.s, zserve.s<br/>two requests at a time,<br/>requests that wait"]
        json["json.s<br/>read and write JSON"]
        chat["chat.s<br/>chat template, tools,<br/>prefix reuse, streaming"]
        tok["tok.s, ztok.s<br/>tokenizer (BPE)"]
    end
    subgraph gen [Generation]
        g["gen.s, zpark.s<br/>token sequence, sampler,<br/>drafts, checkpoints,<br/>kept conversations"]
    end
    subgraph fwd [Forward pass]
        model["model.s<br/>40 blocks, output layer, draft head,<br/>state sets, weight placement"]
        vec["vec.s, math.s, math2.s<br/>norms, exp, SiLU, sigmoid"]
    end
    subgraph kern [Products]
        blas["blas.s<br/>a product as a job"]
        qdot["qdot.s<br/>integer kernels per weight format"]
        thr["thread.s<br/>pinned threads, row jobs"]
    end
    subgraph base [Base]
        gguf["gguf.s<br/>maps the model file"]
        deq["dequant.s<br/>weights to f32 (reference path)"]
        util["util.s, io.s, zzio.s<br/>memory, strings, output"]
    end
    http --> json --> chat
    chat --> tok
    chat --> g --> model
    model --> vec
    model --> blas --> qdot
    blas --> thr
    model --> gguf
    model --> deq
```

`main.s` holds `_start`, the options and the commands (`serve`, `gen`, `fwd`,
`tokenize`, `bench-mv` and the test commands of [usage.md](usage.md)). `lora.s` and, in
the macOS build, `macos.s` are not in the picture; they have sections of their own:
[LoRA adapters](#lora-adapters), [The macOS layer](#the-macos-layer).

## Start-up

0. `zenv.s` is where the program starts: it asks the processor for its instructions,
   finds the cpus with their cores and memory nodes and the size of the memory, and
   decides which kernels run and how many threads there are by default
   ([hardware.md](hardware.md#running-it-on-another-machine)). Unless the
   line begins with `-t`, it puts that number as `-t n` in front of the arguments. Then
   `main.s` reads the options, in any order, and the command; a `-t` further on in the
   line replaces the number put in front. The port of
   `serve` is checked here, before a file is opened.
1. `gguf.s` maps the two split files and fills a table of tensors and metadata. Nothing
   is read yet.
2. `tok.s` builds the tokenizer from the vocabulary and merge tables in the file. Each
   of the 256 bytes must be a token, so that no byte of a text is lost.
3. `model.s` first has the numbers the engine is built for compared with the metadata of
   the file (`hp_check` in `zhparam.s`: 38 keys, among them the architecture, the widths,
   the counts of heads, experts and blocks, the constants of rope and of the n-gram
   embedding). Then it looks up the tensors of every block by name and checks their
   shapes and types. A number that differs, or a missing or misshapen tensor, ends the
   program with a message ([R4](standards.md#r4)). A key the file does not have is not
   checked.
4. `thread.s` starts the worker threads (23 on the server) and pins every thread to
   the cpu `zenv.s` found for it.
5. `model_localize` copies the weights that products read (22.7 GiB) into private memory.
   That is the server; on a machine with less memory, or with AVX2, see the end of this
   step.
   Each thread copies the rows it will later read, so the pages land on its socket; Q8_0
   rows are rearranged on the way: scales first, the values of every four blocks
   interleaved (see [hardware.md](hardware.md), [D68](decisions.md#d68)); K blocks get
   the weights of every two sub-blocks interleaved ([D70](decisions.md#d70)). The two lookup tables
   (token embeddings and the n-gram table) stay in the mapped file, or with `-P` are
   copied too ([D54](decisions.md#d54)). Where the memory is less than 1.5 times the
   copy, or the processor has AVX2 and one memory node (a copy would then change neither
   the form nor the place of the experts), the expert stacks (20.4 GiB) stay in the
   mapped file as well and 2.3 GiB are copied. With AVX2 the weights keep the order of the file: Q8_0 rows become their
   scales and then their values, K blocks are not changed, and the kernels are those of
   `kfile.inc`.
6. A pass of 16 tokens that leaves nothing behind runs once (`tab_local`): the state
   sets, workspaces and caches are first written by the threads that will use them, so
   their pages lie on the right socket before anything else takes its memory.

This takes about five seconds when the file is in the page cache, 15 to 35 s with `-P`.

## The life of a request

```mermaid
sequenceDiagram
    participant C as Client
    participant H as http.s / json.s
    participant T as chat.s
    participant G as gen.s
    participant M as model.s
    C->>H: POST /v1/chat/completions
    H->>T: parsed request
    T->>T: render the chat template, tokenize
    T->>G: prompt tokens
    G->>G: bring back a kept conversation if the prompt continues one,<br/>keep the common prefix, or go back to a state checkpoint
    loop the rest of the prompt, in batches
        G->>M: fwd_batch (up to 128 tokens)
    end
    loop until end of turn or max_tokens
        G->>M: fwd_batch (the token and its drafts)
        M-->>G: logits per position, new drafts
        G->>G: sample, accept the drafts that match
        G-->>T: accepted tokens
        T-->>C: text or tool call (server-sent events when streaming)
    end
    T-->>C: finish reason and usage
```

Points worth knowing:

- **The chat template is written out in assembly** and compared with the template stored
  in the model file by the test T-CHAT. Tool definitions go into the prompt as the
  template writes them; the model's tool calls are parsed back into OpenAI `tool_calls`
  ([D11](decisions.md#d11)).
- **Prefix reuse.** The token sequence and the model state of the last request are kept.
  A prompt that continues it processes only the new tokens. A prompt that shares only a
  part goes back to a state checkpoint inside the common part: one is saved every 256
  tokens of a prompt and one at its end. Sixteen are kept: the most recent, the ends of
  the last six prompts (an agent framework may go back a few turns,
  [D52](decisions.md#d52)), and the others spread over the whole sequence, so that a new conversation that begins like an earlier
  long one (the same system prompt and tools) goes back to a checkpoint near the end of
  what they share ([D49](decisions.md#d49)).
  A long shared prefix (at least 1,024 tokens) can now be checkpointed at the
  exact divergence. Otherwise the first message boundary at or beyond token 256
  is a candidate before generation. An existing nearby pin can stay. Token IDs
  must still match before reuse. This updates the earlier 128-token margin
  ([D50](decisions.md#d50), [D53](decisions.md#d53)). Intermediate prefill
  chunks skip the output projection. Only a final chunk exposes logits.
  The server's log line gives, per request, the
  tokens taken from the cache and the tokens the prompt shared with the sequence it went
  on from.
- **Several conversations.** A prompt that would overwrite 256 tokens or more of the
  current sequence belongs to another conversation. The current sequence is then kept:
  its tokens, its state, its checkpoints and its part of the attention caches are copied
  aside, for up to four sequences (`-c`: 1 to 16). When every place is taken, the oldest one
  below 4,096 tokens gives way, and the oldest of all when there is none (`park_keep` in
  `zpark.s`, [D93](decisions.md#d93)): a short one is read again in less than a minute, a
  long one in many. A sequence that comes back changes places with the current one
  (`park_leave`). A prompt that continues a kept
  sequence brings it back by the reverse copy, and the model goes on exactly as if it had
  never left (`park_switch` in `gen.s`, [D25](decisions.md#d25)). An agent framework that
  runs two sessions in turn pays a second or two per change instead of the whole prompt.
  With `-k <file>` the kept sequences are written to a file when the server is told to
  end and read at the next start (`keep_write`, `keep_read`; not written when no chat
  request ran since the start or the last writing, `keep_stop`), and with `-K <seconds>`
  also whenever the server was idle that long after a request, in pieces between which
  it looks for a connection ([D30](decisions.md#d30)). With `-L <directory>` every chat
  request is saved there, the document as it came and the token ids of its prompt
  (`req_save` in `chat.s`), once the prompt is compared with the sequences the server
  holds; `tools/ids_text.py` shows those ids as text and where two prompts part.
- **Two requests at a time.** The server looks at new connections between batches and
  tokens: a GET is answered at once, a chat request goes to a queue. Two fibers
  (`fiber.s`), each with a stack and with its own copy of everything a request keeps in
  static memory, take requests from it; where both need a pass of the model, one pass
  carries the tokens of both ([D34](decisions.md#d34), [D35](decisions.md#d35)). A
  client that closes the connection stops its request.
- **Two requests with the same beginning** (`sv_switch` in `zserve.s`, called in the place
  of `park_switch`; [D92](decisions.md#d92)). Before anything is saved or loaded, the prompt
  is compared with the sequence and the prompt of the other fiber. When that one is still
  reading and will pass a checkpoint inside the common part, 1,024 tokens or more behind all
  that is there for this prompt, the request waits. After every batch of the reader it looks
  again, so a reader that is cut, gives way or ends is met by the same rules. When the other
  fiber's sequence has a checkpoint inside the common part, 512 tokens or more ahead, its
  ids, its checkpoints up to there and its caches below that position are copied, and
  `gen_rewind` goes to that checkpoint. The current sequence is kept first, as `park_switch`
  would. The caches pass through the spare place of `keep_write`, so they are copied twice. A
  fiber waits only for one that reads, never for one that waits (`fb_state` 4), so the two
  cannot wait for each other. The wait itself changes no kept sequence.
- **`stop` and `tool_choice`** are handled in `chat.s`: the end of the content is held
  back while a stop string may begin in it, and a forbidden tool call is a token that
  `sample` may not choose ([D29](decisions.md#d29)).
- **Reasoning** ([D83](decisions.md#d83)). The template names an effort in the system
  line and opens the answer with `<think>`; with the effort `off`, the default here, it
  closes the tag at once. `req_think` reads the effort of a request into `th_eff`,
  `sys_line` and `gen_tail` write the two places of the prompt that depend on it, and
  `tk_pre`, the first thing `take_token` calls, keeps the tokens up to `</think>` out
  of the content: they lie before it in the same buffer (`ct_split` parts them) and
  `flush_content` sends them under the key `fl_lit` names.
- **`response_format`** is a reader of JSON in `gen.s` that the sampler asks about each
  token it would take ([D33](decisions.md#d33)); tool calls have a reader of the same
  kind, built from the tool list of the request (`tg_build`, `tg_feed`,
  [D37](decisions.md#d37)). Inside a tool call the sampler first drops every token
  whose first byte the reader would refuse (`tg_first`), sixteen tokens at a time, and
  asks the reader only about the rest ([D63](decisions.md#d63),
  [D65](decisions.md#d65)).
- **Hostile input.** Sizes are checked where data enters; a malformed request gets a
  400, 411 or 413 and the server goes on (T-SRV sends about 45 such requests). The model
  file is read the same way: every length, count, offset and tensor shape is checked
  against the end of the file and the shapes the engine is built for, a dimension of 0 is
  refused, the metadata is compared with the engine's numbers, and a file that does not
  pass stops the program with a message ([D80](decisions.md#d80),
  [D90](decisions.md#d90); T-GGUF writes 148 files, 106 of which must be refused).

## The forward pass

`fwd_batch` takes 1 to 128 consecutive tokens and computes the logits of the positions
asked for. The mathematics is [SPEC.md](../SPEC.md); [model.md](model.md) explains it in
plain words.

```mermaid
flowchart LR
    e["embedding<br/>4 residual streams"] --> b
    subgraph b ["for each of the 40 blocks"]
        direction LR
        m1["mix"] --> at["attention half<br/>(linear or full)"] --> c1["combine"] --> m2["mix"] --> ff["feed-forward<br/>(8 of 256 experts<br/>+ shared expert)"] --> c2["combine"]
    end
    b --> h["output mixer<br/>and output layer"] --> l["logits"]
    b --> d["draft head<br/>(block 40)"] --> dr["draft of the<br/>following token"]
```

Everything heavy in it is a matrix-vector product, about 490 of them per pass. The rest
(norms, gates, the router's choice, quantizing activations) is short element-wise work on
vectors of a few thousand values.

### A product is a job

```mermaid
sequenceDiagram
    participant M as main thread
    participant W as 23 worker threads
    participant B as memory bus
    Note over W: spinning, prefetching the weights<br/>of this product (announced earlier)
    M->>M: quantize the activation x to int8 (once)
    M->>W: publish the job: matrix, x, where y goes
    par every thread, the main thread included
        W->>B: read its rows of the matrix
        W->>W: integer dot product per row, write y
        W->>W: post-operation on its part of y (sigmoid, gate ...)
    end
    W-->>M: all rows done
    M->>M: short work on y (norm, choice of experts ...)
    Note over W: meanwhile: prefetch the weights<br/>of the next product
```

The interface in `blas.s` is `mv_begin` (pick the kernel for the weight format), `mv_act`
(prepare an activation), `mv_seg` (a range of rows of a tensor), `mv_pair` (an activation
and a result for the segment) and `mv_run`. One job may hold several segments and several
activations per segment:

- the 8 chosen experts of the feed-forward half are 16 segments of one job (up and gate),
- matrices of one format that take the same input share a job (`prod_multi`),
- in a batch every segment has one activation per token, so **the weights are read once
  for the whole batch**; the kernels for several activations unpack each block of weights
  once ([D18](decisions.md#d18)), and the Q8_0 kernel multiplies each piece of a row with
  up to four activations while it is in the first-level cache
  ([D24](decisions.md#d24)), taking the absolute values of the weights once for all of
  them ([D73](decisions.md#d73)), the further activations of a batch four at a time in a pass
  over the rows in the second-level cache, with a kernel made for rows that are in a
  cache ([D69](decisions.md#d69), [D72](decisions.md#d72), [D75](decisions.md#d75)); the rows of a float tensor are unpacked once, a group at a
  time, and each activation is multiplied with the whole group
  ([D55](decisions.md#d55), [D59](decisions.md#d59)). A prompt goes in batches of 128 tokens
  ([D48](decisions.md#d48)): in a batch of 128, about a third of a block's 256 experts
  are chosen, by about 11 tokens each.

Rows are handed out in two ways. A large product is cut into chunks that the threads of a
socket take from a counter, and a thread that runs out helps the other socket. A product
below 4 MB gives every thread a fixed share, claimed without a shared counter. See
[hardware.md](hardware.md) for why. In a prompt batch (16 activations a segment or more)
the chunks are guided: a chunk is a 32nd of what is left on the socket, not more than
the usual chunk and not less than a quarter of it, so that the threads end close together
([D60](decisions.md#d60)); and a product below 4 MB goes out as one chunk a thread
instead of shares in parts ([D59](decisions.md#d59), [D61](decisions.md#d61)).

Between two products a batch has short work for each of its tokens: norms, gates,
activations to quantize (`tok_par`). With four or more tokens it is a row job on all
threads. With two or three (a token and its drafts) the main thread shares it with two
helper threads, the next cores of its processor, through a mailbox that only these three
touch (`pool_pair` in `thread.s`): waking 23 threads for a few thousand cycles of work
costs more than it saves ([D24](decisions.md#d24)). Work that the next product does not
read is not done before it: for a single token the main thread does it right after it has
handed out the product, before its own share of rows, which the other threads take over
if it is late (`side_set`, `side_fn`). The feed-forward half does it twice: silu(gate)
times up of the 8 experts while the shared expert's up and gate are computed, and the
weighted sum of the experts' outputs while the shared expert's down is computed
([D44](decisions.md#d44)).

Full attention on a long context has three such jobs of its own for a batch: the scores
of the pools for the indexer's queries (`score_job`), the scores of the cells each token
attends to, and the sum of their values. The first reads every pooled key of the context
once and holds it against the queries of 8 tokens at a time, which `full_attn` has laid
side by side for it, the four heads of a score computed together
([D26](decisions.md#d26), [D66](decisions.md#d66)). The last gathers a slice of the
values of the token's cells, converts 64 cells at a time to floats and adds them up for
two heads together ([D67](decisions.md#d67)).

### The worker thread

```mermaid
stateDiagram-v2
    [*] --> Spin
    Spin --> Work: a new job is published
    Work --> Spin: its rows are done
    Spin --> Prefetch: the next product is announced
    Prefetch --> Spin: its slice is requested
    Prefetch --> Work: a new job is published
    Spin --> Sleep: nothing for a long time
    Sleep --> Spin: woken through a futex
```

The order of the products is the same in every pass, so the engine remembers what each
product read and announces it one product ahead. The experts change with every token;
they are announced as soon as the router has chosen them.

## State and its versions

The model carries state from token to token: the keys and values of full attention, the
fixed-size state of linear attention (2 MB per block), two short convolution windows, and
the history of the n-gram embedding.

- Keys and values are written by absolute position. Rejecting a token needs no undo.
- Everything else lives in **state sets**. In a batch, token t reads set t and writes set
  t + 1. Accepting the first n tokens of a batch is a pointer swap
  ([D10](decisions.md#d10)); there are 17 sets, so up to 16 drafted positions can be
  verified and accepted in part.
- The state of linear attention is not walked once per token. In a batch the delta rule
  of a block is one job for all tokens (`delta_job_b`): a row of the state (512 bytes) is
  read from the first token's set, goes through the tokens in order while it sits in the
  first-level cache, and each version that is kept is written to its set past the caches.
  Batches of more than 16 tokens (prompts) keep only the last version, and so does a
  token with its drafts: its pass keeps the inputs of every token's update, and when not
  all drafts are accepted, `fwd_commit` computes the accepted version from the first
  token's set with the same instructions in the same order (`delta_fix`,
  [D77](decisions.md#d77)). A unit of that job
  is a quarter of a head (32 rows), so the 16 heads of a socket are 64 units for its 12
  threads ([D43](decisions.md#d43)).
- A checkpoint is a copy of one set with its position.
- A conversation that is left is copied whole (ids, sets, checkpoints in use, its part
  of the caches indexed by position) and copied back when a prompt continues it; the
  large copies run on all threads in pieces of 1 MB (`par_copy`,
  [D58](decisions.md#d58)), that of a checkpoint too (`set_copy`).
- All of this exists twice (`mcx`, `mcx1`): a pass can carry the tokens of two sequences,
  each token with the sets, the position and the caches of its own sequence (`lay_seg`,
  `fwd_batch2`, [D34](decisions.md#d34)).

## Speculative decoding

![Speculative decoding](img/speculative.svg)

Two sources of drafts, both checked the same way ([D13](decisions.md#d13),
[D17](decisions.md#d17), [D21](decisions.md#d21)):

- **The draft head.** Block 40 of the model file, or of another file given with `-M`
  ([D39](decisions.md#d39)), proposes the token after the next one from the residual of
  the last block. It has only 32,768 rows of the output layer ([D86](decisions.md#d86)): by default the first
  32,768 ids, where English and code are; with `-F`, the ids of a list first, such as
  the tokens of Turkish text ([D41](decisions.md#d41)). The last 2,048 of the rows follow
  the conversation: at the start of a request they go, in turn, to the tokens of the
  prompt that the head does not hold ([D57](decisions.md#d57)). With `-s gain` and temperature 0
  a draft step computes 16,384 rows first (the first 14,336 of the head and 2,048 that follow the
  conversation) and the rest of the head only when the best of them has a probability from 0.2 to 0.9
  ([D86](decisions.md#d86)). A miss costs speed, never
  correctness. After every pass the block's attention cache takes the keys and values
  of the new tokens (`mtp_fill`), without computing the attention itself
  ([D62](decisions.md#d62)). Those rows are copied at load into a matrix of their own, half on each
  socket ([D40](decisions.md#d40)). When the output layer is Q6_K, as in this model, the
  copy holds 4 bits a weight with an f16 scale for every 32 (`GT_N4`, 76 MB instead of
  110), and a row that follows the conversation is decoded from the output layer in
  memory and stored the same way ([D78](decisions.md#d78)); the pass that checks the
  drafts uses the output layer itself. A second draft is chained only when the first is at least
  0.95 probable ([D51](decisions.md#d51)), a third in the same way and only while at least
  80% of the rounds' first drafts were right lately ([D42](decisions.md#d42)). With
  `-s auto` these values are not fixed: before every round they are taken from one of
  three sets (`policy_auto`), by that share of right first drafts, with up to eight
  drafts a round where it is high, and the tokens an answer commits go to `mtp_follow`
  as a prompt's do ([D81](decisions.md#d81)). With `-s gain` the probability the head
  gives is not compared with a threshold at all. It is too sure of itself, so the share
  of such drafts that are right is read from a table by the depth of the draft and its
  probability (`gn_cal`), multiplied along the chain, and a draft joins the round while
  that share is worth what its position adds to the cost of the pass (`gn_tau`); the
  next draft step is computed only while that can still be expected (`gn_sig`), and
  drafting never pauses ([D84](decisions.md#d84)). The table is the engine's unless the
  file of `-M` brings one for its block (the key `q4asm.gain.cal`; `gn_calp` then points
  into the mapped file, [D85](decisions.md#d85)).
- **Copy drafts.** When the last four tokens occurred earlier in the sequence and the
  draft head agrees with what followed them there, the following tokens are proposed: 4,
  then 9, then 15 per pass while every draft is accepted. When the sequence has no such
  place, a list of everything the server generated before, in any conversation, is asked
  in the same way (`corp_find`, [D32](decisions.md#d32)). With `-s gain` a copy starts
  as rounds of the draft head: a draft that is also the token of the earlier place
  counts as 0.97 sure, and such a round goes to 15 drafts. The rounds without draft
  steps begin once the copy has held for 16 tokens, and only while such rounds were
  mostly accepted whole lately (`gn_d`, kept for each of the two requests a server can
  work on): one that ends inside a round of 15 costs about three times what a whole one
  saves ([D84](decisions.md#d84)).

The verifying pass computes every position with the same arithmetic, in the same order, as
a pass for a single token would. The token the sampler picks at a position is the token
plain decoding would have picked; with a temperature above zero the draft is drawn with
the random number the target will use there. So the text is identical, and the test
T-SPEC checks exactly that. When too few drafts are accepted, drafting pauses for a while.

Drafts for tool calls: while the model writes a tool call, the server offers the part
of its frame that the tool list of the request fixes (function name, next required
parameter, closing tags) as drafts ([D27](decisions.md#d27)); the tool of the call is
looked up in the request once a call ([D64](decisions.md#d64)).

## LoRA adapters

`--lora <file>` and `--lora-scaled <file> <scale>` name up to eight adapters in GGUF form
([usage.md](usage.md) has the options and what an adapter may hold). `lora.s`
applies them without changing a weight of the model:

- **At start.** `lora_load` runs once the model's files, and the file of `-M`, are
  mapped. Each adapter file goes through the same reader (`gguf_load`). Its metadata
  must name the architecture `qwen4exp` and the type `lora`. Every pair of tensors
  `<name>.lora_a` and `<name>.lora_b` must belong to a tensor of the model that is a
  matrix of a product, one of the two lookup tables or one of the two convolutions
  (`model_lora_kind`; a norm or another vector is refused), once in a file, with its
  shape, a rank from 1 to 8192 and weights in F16, BF16 or F32. Anything else ends the
  program with a message ([R4](standards.md#r4)). The adapter's matrices stay in the
  mapped file, in the precision they are stored in; a tensor keeps a list of its
  adapters in the order of the command line.
- **A matrix product.** The product itself is as without adapters: quantized weights,
  quantized activation, the same kernels. Beside it, `mv_seg` and `mv_pair` (`blas.s`)
  note the adapters of the segment's tensor and the float activation of each pair
  (`lora_segment`, `lora_record`). `mv_run` calls `lora_prepare`, which multiplies the
  activation with A once for each pair (shared with the two helper threads through
  `pool_pair` when there are several) and puts `lora_after` in the place of the
  product's post-operation. In the row job every thread then adds, to each row it has
  computed, the row of B times that vector times the adapter's coefficient, and goes on
  to the post-operation the product had. A stack of experts has an A and a B for every
  expert; a segment must lie within one expert.
- **The draft head.** Its matrix is a copy of rows of the output layer, so it takes the
  output layer's adapters with the list of the rows it holds (`lora_alias`).
- **The lookup tables.** A row of the token embeddings or of the n-gram table is
  dequantized first; `lora_lookup` then adds the row of A for that id times B.
- **The two convolutions** (linear attention and the n-gram embedding) read their
  weights directly, not through a product. Their updated weights are computed once at
  start.

The size and the modification time of every adapter file and its scale go, in their
order, into the identity that the file of `-k` carries (`gguf_id`), so conversations
kept with one set of adapters are not brought back under another. `-q` enters it too
(`lossy_id`).

T-LORA checks products, rows of single experts, lookups, the convolution weights and
adapters that must be refused against NumPy ([testing.md](testing.md)). It does so with
`test-linear`, `test-linear-at` and `test-lookup` on small files the test writes. The
model's matrices in them are F32, the adapters' F16, BF16 and F32, so no product of
quantized weights is checked with an adapter. No saved check runs the model with an
adapter. The adapters came with commit `d279755` (2026-12-20);
[decisions.md](decisions.md) has no entry on their design, only what that commit did to
the placement of the code ([D89](decisions.md#d89)).

## The macOS layer

The engine makes Linux system calls and nothing else. The second build target
(`make q4asm-macos`) assembles the same sources with the symbol `MACOS`, and that changes
one thing: the mnemonic `syscall` becomes a macro (`defs.inc`), so that every system call
of the engine is `call os_call`. `os_call` (`macos.s`) takes the Linux call number and
arguments, makes the macOS call that does the same, and returns the result where Linux
returns it. An error comes back as a negative number, as on Linux; `EAGAIN`, the one
error the engine tests for whose number differs, is translated, and the others keep the
number macOS gives.

- A table by Linux call number, of 31 entries, leads to a routine for each call.
  Thirteen calls differ in the number only (`read`, `write`, `close`, `poll`, `socket`,
  `listen`, `accept` among them). Others differ in bits or layouts (`open`, `fstat`,
  `mmap`, `bind`, `setsockopt`, `sendto`, `recvfrom`), and `madvise` is given in pieces
  of 128 KiB.
- `clone` becomes `bsdthread_create`: the new thread starts in a routine of the layer,
  which leaves it where `clone` would have, after the call and on its own stack.
  `futex` becomes `ulock_wait` and `ulock_wake` on the same word. macOS has no call
  that pins a thread, so `sched_setaffinity` does nothing. `sysinfo` is answered with
  the memory of the machine alone, from `sysctl` `hw.memsize`.
- A signal enters through a trampoline of the layer, which calls the engine's handler
  and returns to the kernel.
- The program is linked as on Linux. `tools/elf2macho.py` writes a Mach-O header over
  the ELF header and keeps every segment where it is: a static executable, without
  libc and without the system's dynamic linker.

The numbers and layouts are those of one release, macOS 10.14.6. `tests/darwin_emu.s`
is a stand-in for that kernel on Linux, written from the kernel's sources and not from
the layer; the build `q4asm-macemu` runs the engine through the layer and the stand-in,
so the layer can be checked where the engine is developed.
[machines/mbp2019.md](machines/mbp2019.md) owns the table of calls, the reasons, and
what is verified and what is not.

## Memory

| What | Size | Where |
|---|---|---|
| The model file | 2 splits, mapped read-only | page cache |
| Private copy of the weights | 22.7 GiB where every matrix is copied (the server); 2.3 GiB where the expert stacks (20.4 GiB) stay in the mapped file ([machines/laptop.md](machines/laptop.md#what-the-program-finds-and-takes)). The two lookup tables are not in it | half on each socket, by rows: 11.46 and 11.39 GiB of private memory on the server's two nodes after a start, the state included (2026-12-10, [machines/dl360p.md](machines/dl360p.md#constants-chosen-on-this-machine)) |
| Private copy of the lookup tables (`-P`) | 11.0 GiB: the n-gram table (10.7 GiB) and the token embeddings (0.27 GiB), by their shapes ([SPEC.md](../SPEC.md), section 1) and their type, IQ4_NL | where memory is free; pages of the file that the copy brought into the page cache are given back |
| Workspace of a token | about 1.7 MB, one per position of a batch | main thread's socket |
| State sets | 17 sets of about 66 MB | written by the threads that update them |
| Attention cache | about 22 KB per token of context, half floats | grows with the context, up to 131,072 tokens ([D82](decisions.md#d82)) |
| Checkpoints | 16 copies of a state set | allocated at start |
| Kept sequences | up to 4 (`-c`: 1 to 16), and a spare place; each its attention caches (22 KB per token) and its checkpoints (up to 1 GB) | address space at start, memory as they are used |

There is no allocator: memory comes from `mmap`, and nearly everything is allocated at
start and kept while the program runs. One exception comes with a request: a piece of
text of more than 65,536 bytes without a break gets tables for its length, 9 bytes for
each of its bytes, which go back to the system when it is tokenized (`tok_long`,
`tok_short` in `ztok.s`).

Several model files are read into one tensor table, and the first tensor of a name is the
one used. `tools/q8_convert.py` relies on that: its overlay, given before the model, takes
the place of single matrices without a second copy of the model. The metadata table works
the same way, so an overlay holds none of the model's keys but `general.architecture`. The
entries behind it stay in the table: `model_localize` copies them too, and `env_policy`
counts them.

`deploy/install` works out the need of a server before it is started: weights that are
copied, the lookup tables with `-P`, the experts' page cache when they stay in the file, two
running and the kept conversations at a stated length (110,000 tokens unless `--context`
says otherwise), and a reserve of 4 GiB. It repeats the engine's rule for copying (memory of
1.5 times the weights, and the `avx` kernels or two memory nodes); a change of that rule
must be made there too. Of two tensors of one name both are counted, as both are copied.

## Errors

A failure ends the program through `die` with a message that starts with `q4asm: `
([R4](standards.md#r4)). The exception is the server's request path, where bad input from
a client is answered with an HTTP error and the server continues. The rule is that no
routine returns a wrong result silently: sizes, types and block multiples are checked
where the data enters. Output is part of it since [D90](decisions.md#d90): every write to
standard output ends in `out_write` (`zzio.s`), which writes all of the bytes or ends the
program with a message and exit status 1. The command `serve` drops them and goes on.
Where the code does not meet the rule,
[plan.md](plan.md#open-items) lists it.

### Short requests during long prefill

When both fibers are busy, the primary fiber may yield after 10 s of
prefill for a request of at least 64 KiB. The first queued request of at most
32 KiB moves to the front if a spare queue slot is available. The suspended
request follows it, with its normal token-prefix check on resumption.
Wire bytes are a scheduling heuristic. Neither generation nor the secondary
fiber is preempted. Up to seven more yields are allowed, each after at least
30 s of resumed prefill. See tests/latency_queue.py (fresh server, port argument).

A request that waits on the primary fiber for the other's reading yields by the same rules.
What is known of a request from its first start (`created`, its start time, whether `-L`
saved it, its cached and shared tokens, whether the head of its stream was sent) lies in a
table with one entry per request buffer (`rq_tab` in `zserve.s`), which is cleared when the
buffer is freed and when a new request is read into it.
