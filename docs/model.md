# The model, in plain words

q4asm implements one architecture: `qwen4exp`, as found in the GGUF file of
Qwen4-35B-A3B. This page explains what the model computes for a token, with the sizes
that matter for an engine. It is an introduction; the exact mathematics, with the order of
every sum and a reference to the line of llama.cpp it was read from, is
[SPEC.md](../SPEC.md).

## Sizes

| | |
|---|---|
| Width of the model | 2048 |
| Residual streams | 4 (so the residual of a token is 4 x 2048 = 8192 values) |
| Blocks | 40, and one more for drafts |
| Vocabulary | 248,320 tokens |
| Experts per block | 256, of which a token uses 8, plus one shared expert |
| Context | block-sparse beyond 2051 tokens; q4asm allows 131,072 |
| Weight formats in the file | Q8_0 (most matrices), Q4_K, Q5_K and Q6_K (experts), Q6_K (output layer), IQ4_NL (embedding tables), F32, F16 and BF16 (small tensors) |

The name says 35 billion parameters with about 3 billion active per token: of the 256
experts of every block only 8 are read. That is why one pass touches 2.9 GB of a 36 GB
file.

## One token through the model

```mermaid
flowchart TB
    t["token id"] --> e["embedding (2048)<br/>copied into 4 residual streams"]
    e --> b0["block 0"]
    b0 --> b1["block 1<br/>first adds the n-gram embedding"]
    b1 --> bd["blocks 2 .. 39"]
    bd --> hm["output mixer"]
    hm --> out["output layer<br/>248,320 x 2048"]
    out --> lg["logits"]
    bd -. "residual after block 39" .-> mtp["block 40: draft head"]
    mtp -.-> dl["logits of the token after the next one"]
```

![One block of the model](img/block.svg)

### The residual has four streams

A classic transformer keeps one residual vector per token and adds every sub-layer's
output to it. This model keeps four. Before a sub-layer, a small **mixer** blends the four
streams into the one vector of 2048 the sub-layer reads; after it, a **combine** step adds
the sub-layer's output back to every stream with a weight of its own.

The mixer is a low-rank gate: normalize the 8192 values, project them down to 256 (plus 4
extra outputs that become the weights of the combine step), apply SiLU, project back up to
8192, apply a sigmoid, and use the result to weight the normalized streams, which are then
averaged. Two matrices of 2.2 MB each, twice per block: the mixers are small, but there
are 80 of them per pass, and they were 14% of the time of a pass when this page was
written (2026-12-08: the engine's section timers on the server, plain decoding after a
short prompt; the figure in [performance.md](performance.md#the-limit-is-the-memory-bus)).

There is no other normalization in a block. The mixer is the pre-norm.

### The attention half comes in two kinds

**Linear attention (30 blocks)** does not look back at earlier tokens at all. It keeps a
state of fixed size, 32 heads of 128 x 128 numbers per block, and updates it with every
token by a *gated delta rule*: the state decays a little, then is corrected so that the
current key maps closer to the current value. The token's output is its query applied to
the new state. One large product (2048 to 12,288) yields queries, keys, values and an
output gate at once; a short convolution over the last four tokens precedes the rule.

What this means for an engine: the cost per token does not grow with the context, the
state must be carried from token to token (2 MB per block), and the tokens of a batch
must be processed in order.

**Full attention (10 blocks, every fourth)** is attention as usual: 16 query heads of 256,
which share 2 heads of keys and values, with rotary position encoding and an output gate.
On a long context it is *block-sparse*: earlier tokens are grouped in pools of four, a
small indexer scores every pool against the current token, and the token attends to the
512 best pools and the last few tokens only. Up to 2051 tokens that is every token, so
short contexts get ordinary dense attention.

What this means for an engine: keys and values of every token are cached (as half floats
in q4asm), the indexer's keys must be stored from the first token on, and the work per
token is bounded at about 2050 cached tokens however long the context is.

### The feed-forward half is a mixture of experts

A router (a 256 x 2048 matrix) scores the 256 experts of the block for the current token.
The best 8 run, each a small feed-forward network 512 wide, and their outputs are added
with the router's probabilities as weights. One more expert, shared by all tokens, always
runs and is added through a gate of its own.

What this means for an engine: which rows are read changes with every token, so the
weights of the experts cannot be fetched ahead until the router has chosen; and in a
batch, tokens that choose the same expert can share one read of it.

### Around the blocks

- **The n-gram embedding** (block 1 only). The current token and its two predecessors are
  hashed into a table of 160 million rows of 128 values; the rows found are mixed into the
  residual. The table is 11.5 GB of the file and is read a few rows at a time.
- **The output layer** multiplies the mixed residual with a 248,320 x 2048 matrix: 0.4 GB
  read for every token whose logits are wanted, 12% of a pass by the same timers
  (2026-12-08).
- **The draft head** (block 40, called `nextn` in the file) is one more block with full
  attention. Given the residual after block 39 and the token chosen next, it predicts the
  token after that. llama.cpp uses it for speculative decoding, and so does q4asm
  ([architecture.md](architecture.md#speculative-decoding)). Qwen published a better one
  on 2026-12-07; q4asm can take it from a file of its own (`-M`,
  [D39](decisions.md#d39)).

## Where the bytes are

What one pass reads, by weight format, as the engine's timers counted it on the server
when this page was written (2026-12-08; the sum is in
[machines/dl360p.md](machines/dl360p.md#what-was-measured-here)). Which format the
experts of a block have is read from the tensor table of the file (`q4asm list`):

| Format | Read per pass | Used by |
|---|---|---|
| Q8_0 | 1.71 GB | mixers, linear and full attention, shared expert |
| Q6_K | 0.54 GB | output layer; the 8 chosen experts of blocks 16 to 39, down projection (the draft head reads a copy of 32,768 rows of the output layer, [D40](decisions.md#d40), [D41](decisions.md#d41), [D86](decisions.md#d86)) |
| Q5_K | 0.29 GB | the 8 chosen experts: down projection in blocks 0 to 15, up and gate projections in blocks 24 to 39; the matrices of the draft block in this file |
| Q4_K | 0.21 GB | the 8 chosen experts of blocks 0 to 23, up and gate projections |
| F32, BF16 | 0.12 GB | routers, indexer |

These 2.9 GB, not the 36 GB of the file, are what the speed of the engine depends on
([performance.md](performance.md)).

## What q4asm does not reproduce bit for bit

The engine follows llama.cpp wherever the mathematics leaves a choice
([D5](decisions.md#d5)), but logits identical to the last bit are not reachable from the
mathematics alone: float sums depend on their order, and the two programs split the work
differently ([D6](decisions.md#d6), SPEC.md section 14). What is checked instead, and
how close the two are, is in [testing.md](testing.md).
