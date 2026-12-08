# qwen4exp forward pass - implementation specification

Scope: text-only inference, one sequence, a batch of N >= 1 new tokens appended to a persistent state.
Source of truth: a llama.cpp tree with the `qwen4exp` architecture (branch goal40-qwen4, commit 423c5e3e1).
Model file: `Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL-0000{1,2}-of-00002.gguf`.

References of the form `qwen4exp.cpp:N` are to `src/models/qwen4exp.cpp`. Other files are named in full.
Where a code comment and the code disagree, this document follows the code and says so.

Everything in sections 1-11 was read from the code. Things that were inferred, not read, or that cannot
be reproduced bit-exactly are collected in section 14. Read section 14 before trusting any claim of
"same logits".

---

## 0. Notation and conventions

### 0.1 Tensor layout (ggml / GGUF)

- A GGUF shape `[a, b, c]` is ggml `ne[0]=a, ne[1]=b, ne[2]=c`. `ne[0]` is the innermost (fastest) index.
  Element `(i0, i1, i2)` is at flat offset `i0 + a*(i1 + b*i2)`.
- A 2-D weight `W` with GGUF shape `[n_in, n_out]` is a linear map from `n_in` to `n_out`.
  Row `o` of the map is the contiguous run `W[0..n_in-1, o]`. `ggml_mul_mat(W, x)`:

      y[o] = sum_{j=0}^{n_in-1} W[j, o] * x[j]          o = 0 .. n_out-1

  So for every matmul below: GGUF dim 0 = input dim, GGUF dim 1 = output dim. There are no biases
  anywhere in this model except `ssm_dt.bias`.
- A 3-D expert weight `[n_in, n_out, n_expert]`: expert `e` is the 2-D slice `W[:, :, e]`, same convention.
- Vectors per token are written `x[d]`. The token (time) index is `t`. A batch tensor `[n, T]` is `x[d, t]`.

### 0.2 Constants

| symbol | value | source |
|---|---|---|
| `D` (n_embd) | 2048 | embedding_length |
| `HC` (streams) | 4 | hyper_connection.count |
| `HCD = HC*D` | 8192 | |
| `LR` (hc low rank) | 256 | hyper_connection.low_rank |
| `n_layer` (trunk) | 40 | block_count 41 minus nextn_predict_layers 1 |
| `EPS` | 1e-6 (float32 9.99999997e-07) | attention.layer_norm_rms_epsilon |
| attention: `NH`=16 heads, `NKV`=2 kv heads, `HD`=256 head dim | | head_count, head_count_kv, key_length |
| rope: `n_rot`=64, `freq_base`=1e7, sections [11,11,10,0] | | rope.* |
| indexer: `IH`=4 heads, `ID`=128 head dim, `top_k`=2048, `KP`=4 (pool size) | | attention.indexer.*, attention.compress_ratios |
| linear attention: `SK`=128 key/value head dim, `NKH`=16 key heads, `NVH`=32 value heads, conv kernel 4 | | ssm.state_size, ssm.group_count, ssm.time_step_rank, ssm.conv_kernel |
| MoE: 256 experts, 8 used, expert hidden 512, shared expert hidden 512 | | expert_* |
| PLE: n-gram size 3, 8 heads per n-gram, 16 heads total, head dim 128, conv kernel 4, dilation 3 | | ple.*, embedding_length_per_layer_input |
| vocab | 248320 | |

Note the names: `ssm.inner_size` 4096 = `NVH*SK`; `ssm.group_count` is the number of KEY heads (16) and
`ssm.time_step_rank` is the number of VALUE heads (32) (qwen4exp.cpp:232-238, 1107-1110).

### 0.3 Elementary functions (exact definitions used by the CPU backend)

- `sigmoid(x) = 1 / (1 + expf(-x))` (ggml-cpu/unary-ops.cpp:31)
- `silu(x) = x / (1 + expf(-x))` (ggml-cpu/vec.h:1091)
- `softplus(x) = x if x > 20 else log1pf(expf(x))` (ggml-cpu/unary-ops.cpp:80)
- `sgn(x) = 1 if x > 0, -1 if x < 0, else 0` (ggml-cpu/unary-ops.cpp:7)
- `swiglu(gate, up) = silu(gate) * up` (ggml_swiglu_split, ggml-cpu/ops.cpp:3420, vec.cpp:500)
- `rmsnorm(x, eps)` over a vector of length n (always over ggml `ne[0]`):

      scale = 1 / sqrtf( (sum_i x[i]^2) / n + eps )        y[i] = x[i] * scale

  (ggml-cpu/ops.cpp:4230-4285; the sum of squares is accumulated in double, then cast to float.)
  A learned gamma, when present, multiplies afterwards. There is no "1 + gamma": the converter already
  folded the +1 into the stored gammas where the checkpoint used zero-centred ones.
- `softmax(x)[i] = exp(x[i] - max) / sum_j exp(x[j] - max)`.

---

## 1. Block structure - which block is what

`attention.recurrent_layers` in the file is authoritative (qwen4exp.cpp:152); it equals the fallback rule
`is_recr[i] = (i < 40) && ((i + 1) % 4 != 0)` (qwen4exp.cpp:157).

| block index | type | notes |
|---|---|---|
| 0, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30, 32, 33, 34, 36, 37, 38 (all `i < 40` with `i % 4 != 3`, except 1) | L: linear attention (gated delta net) + MoE | 29 blocks |
| 1 | P+L: PLE injection, then linear attention + MoE | the only PLE block (`ple.layers = [1]`) |
| 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 | A: full attention with gate, QSA block-sparse selection, + MoE | 10 blocks, `compress_ratios[i] = 4` |
| 40 | MTP draft block (type A body + `nextn.*`), NOT part of the trunk | optional, section 12 |

Tensors per block (from the GGUF inventory, cross-checked with `load_block`, qwen4exp.cpp:226-316):

- Every block 0..40: `hc_attn_norm [8192]`, `hc_attn_up [256,8192]`, `hc_attn_down_inject [8192,260]`,
  `hc_ffn_norm`, `hc_ffn_up`, `hc_ffn_down_inject`, `ffn_gate_inp [2048,256]`, `ffn_gate_inp_shexp [2048]`,
  `ffn_gate_exps [2048,512,256]`, `ffn_up_exps [2048,512,256]`, `ffn_down_exps [512,2048,256]`,
  `ffn_gate_shexp [2048,512]`, `ffn_up_shexp [2048,512]`, `ffn_down_shexp [512,2048]`.
- Type L blocks (30 blocks, incl. block 1): `attn_qkv_gate [2048,12288]`, `ssm_conv1d [4,8192]`,
  `ssm_dt.bias [32]`, `ssm_a [32]`, `ssm_beta_alpha [2048,64]`, `ssm_norm [128]`, `ssm_out [4096,2048]`.
- Type A blocks (10 blocks) and block 40: `attn_q [2048,8192]`, `attn_k [2048,512]`, `attn_v [2048,512]`,
  `attn_output [4096,2048]`, `attn_q_norm [256]`, `attn_k_norm [256]`, `indexer.q_proj [2048,512]`,
  `indexer.k_proj [2048,128]`, `indexer.q_norm [128]`, `indexer.k_norm [128]`.
- Block 1 only: `ple_key [2048,8192]`, `ple_value [2048,2048]`, `ple_norm_key [8192]`,
  `ple_norm_query [8192]`, `ple_norm_conv [8192]`, `ple_conv1d [4,8192]`.
- Block 40 only: `nextn.eh_proj [4096,2048]`, `nextn.enorm [2048]`, `nextn.hnorm [8192]`,
  `nextn.hc_head_norm [8192]`, `nextn.hc_head_down [8192,256]`, `nextn.hc_head_up [256,8192]`.
- Global: `token_embd [2048,248320]`, `output [2048,248320]`, `output_hc_norm [8192]`,
  `output_hc_down [8192,256]`, `output_hc_up [256,8192]`, and in split 2:
  `per_layer_token_embd [128,160003584]` (the PLE hash table).

All `[8192]` norm gammas (`hc_*_norm`, `output_hc_norm`, `ple_norm_*`, `nextn.hc_head_norm`) are used as
`[D, HC]`: `gamma[d, s] = flat[d + 2048*s]` (loaded with TENSOR_ALLOW_RESHAPE, qwen4exp.cpp:190, 258).
`nextn.hnorm [8192]` is NOT reshaped; it is a plain 8192-vector (qwen4exp.cpp:330).

---

## 2. Top-level algorithm (trunk)

Input: token ids `tok[0..N-1]` at consecutive positions `pos[t] = P0 + t` (P0 = number of tokens already
in the sequence). Output: logits `[248320]` for each requested position.

1. **Embedding** (qwen4exp.cpp:485): `e[d, t] = token_embd[d, tok[t]]`, d < 2048. No scaling
   (`f_embedding_scale` is 0, llama-hparams.h:276). No BOS is added by the model code.
2. **PLE table lookup** (qwen4exp.cpp:478-483, section 7.1-7.2): `ple_emb[2048, t]`.
3. **Residual init** (qwen4exp.cpp:500-502): the hyper-connection residual is 4 identical copies:

       R[d, s, t] = e[d, t]        d < 2048, s < 4

4. **For il = 0 .. 39** (qwen4exp.cpp:507-563), per token:
   1. if il == 1: `R = PLE(R, ple_emb)` (section 7.3). (qwen4exp.cpp:514-516)
   2. `(x, inj_a) = hc_mix(R, hc_attn_*[il])` (section 3.1). `x` is `[2048]`, `inj_a` is `[4]`.
   3. if block is type L: `a = linear_attn(x)` (section 5); else `a = full_attn(x)` (section 4).
      `a` is `[2048]`.
   4. `R = hc_combine(R, a, inj_a)` (section 3.2).
   5. `(y, inj_f) = hc_mix(R, hc_ffn_*[il])`.
   6. `f = ffn(y)` (section 6). `f` is `[2048]`.
   7. `R = hc_combine(R, f, inj_f)`.
5. **MTP tap** (qwen4exp.cpp:565-568): `h_nextn[d + 2048*s, t] = R[d, s, t]` (the 8192-wide residual
   after block 39, BEFORE the final mixer). Only needed for section 12.
6. **Final head** (section 8): `(z, -) = hc_mix_head(R, output_hc_*)`, `logits[v] = sum_d output[d, v] * z[d]`.

Order of operations inside a block, quoted (qwen4exp.cpp:518-559):

    hc_mix attn_mix = build_hc_mix(res_hc, hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject, hc_attn_down_inject, il);
    cur = is_recr(il) ? build_layer_attn_linear(...) : build_layer_attn(...);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);
    hc_mix ffn_mix = build_hc_mix(res_hc, hc_ffn_norm, ...);
    cur = build_layer_ffn(ffn_mix.cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

There is no other normalization in a block: the hc mixer is the pre-norm, and there is no `output_norm`
(qwen4exp.cpp:188, 576).

**Batch of N tokens**: steps 1, 3, 4.2, 4.4-4.7, 5, 6 are independent per token. The parts that couple
tokens are: full attention (reads K/V of all earlier tokens, including earlier tokens of the same batch),
the QSA indexer pools, the two causal convolutions (linear attention conv, PLE conv), the delta-net
recurrence (strictly sequential in t), and the PLE n-gram hash (reads the 2 previous token ids). Processing
a batch must give the same result as feeding the tokens one at a time; the code is written so that
chunked prefill equals single-shot (qwen4exp.cpp:1489). When only the last token needs logits, steps
4.4-4.7 of block 39 and step 6 can be restricted to that token (qwen4exp.cpp:535-543), but all state
updates of every token must still happen.

---

## 3. Hyper connections (hc_*)

The model keeps `HC = 4` parallel residual streams `R[d, s]`, `d < 2048`, `s < 4` per token
(flat `[8192]` index `d + 2048*s`). Before each sub-block the streams are normalized, gated element-wise
and averaged into one 2048-vector ("mix"); after the sub-block, its output is added to every stream with a
per-stream scalar weight ("combine"). The weights are computed from the normalized streams by a low-rank
(256) bottleneck.

Meaning of the 260-wide tensor `hc_*_down_inject [8192, 260]`: it is two matrices that read the same
input, concatenated along the output dim (qwen4exp.cpp:381-389, converter `_SHARED_INPUT_MERGES`):

- output rows 0..255: `hc_down` (8192 -> 256), the low-rank bottleneck that produces the mix gates;
- output rows 256..259: `hc_inject` (8192 -> 4), one scalar per stream, the combine weights.

### 3.1 hc_mix (qwen4exp.cpp:360-428)

Inputs: `R[2048, 4]`, gamma `G[2048, 4]` (`hc_*_norm`), `DI[8192, 260]` (`hc_*_down_inject`),
`U[256, 8192]` (`hc_*_up`).

1. Grouped RMS norm, one group per stream (qwen4exp.cpp:375):

       for s in 0..3:  rs = 1 / sqrtf( (sum_{d<2048} R[d,s]^2) / 2048 + EPS )
                       xn[d + 2048*s] = R[d,s] * rs * G[d,s]

2. One matmul and a scale by `1/HC = 0.25` applied to all 260 rows (qwen4exp.cpp:384-386):

       li[o] = 0.25 * sum_{j<8192} DI[j, o] * xn[j]         o < 260
       lo[o]     = li[o]         o < 256
       inject[s] = li[256 + s]   s < 4          (NOT passed through silu)

3. `lo[o] = silu(lo[o])` (qwen4exp.cpp:393).
4. `gate[i] = sum_{o<256} U[o, i] * lo[o]`, i < 8192 (qwen4exp.cpp:394).
5. Gated mean over streams (qwen4exp.cpp:398-419; fused and unfused paths are the same formula,
   ggml.h:2555-2562):

       mixed[d] = 0.25 * sum_{s<4} xn[d + 2048*s] * sigmoid(gate[d + 2048*s])       d < 2048

Returns `(mixed, inject)`. Quoted, the scale-before-split detail:

    ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
    // scale the combined rows before the split; both lo and inject use 1/hc
    lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);

### 3.2 hc_combine (qwen4exp.cpp:430-458)

Inputs: residual `R[2048, 4]`, block output `b[2048]`, `inject[4]` from the mix that fed this sub-block.

    w[s] = 2 * sigmoid(inject[s])
    R'[d, s] = R[d, s] + b[d] * w[s]

No stream-to-stream mixing matrix: each stream keeps its own value and adds the same block output scaled by
its own weight (qwen4exp.cpp:444 "identity comb").

### 3.3 Head variant

`hc_mix_head` is 3.1 with `output_hc_norm`, `output_hc_down [8192,256]`, `output_hc_up [256,8192]` and no
inject rows (qwen4exp.cpp:577-579, 391):

    lo[o] = silu( 0.25 * sum_j output_hc_down[j, o] * xn[j] )      o < 256

The rest (steps 4, 5) is identical.

---

## 4. Full attention block (type A) - qwen4exp.cpp:1022-1097

Input `x[2048]` (the `mixed` vector), position `p`.

1. **Indexer** first (section 9), on the same `x`: it stores this token's raw indexer key and produces
   the set `SEL(t)` of cached cells this token may attend to. (qwen4exp.cpp:1033-1035)
2. **Q and output gate from one projection** (qwen4exp.cpp:1038-1064). `attn_q [2048, 8192]`:

       qf[o] = sum_j attn_q[j, o] * x[j]          o < 8192
       q[c, h]    = qf[512*h + c]                  c < 256, h < 16
       gate[c, h] = qf[512*h + 256 + c]

   i.e. per head a 512-wide chunk, first half query, second half gate ("[q|gate] interleaved per head",
   qwen4exp.cpp:268).
3. **Q norm** per head over 256 dims (qwen4exp.cpp:1046):
   `q[c, h] = q[c, h] * (1/sqrtf(mean_c q[c,h]^2 + EPS)) * attn_q_norm[c]`.
4. **K**: `kf[o] = sum_j attn_k[j, o] * x[j]`, o < 512; `k[c, g] = kf[256*g + c]`, g < 2.
   Norm per kv head: `k[c, g] = rmsnorm_c(k[., g]) * attn_k_norm[c]` (qwen4exp.cpp:1049-1057).
5. **V**: `vf[o] = sum_j attn_v[j, o] * x[j]`; `v[c, g] = vf[256*g + c]`. No norm (qwen4exp.cpp:1052, 1066).
6. **RoPE** on q (all 16 heads) and k (both kv heads) at position `p` (section 10). V is not rotated.
7. **Store** `k[., g]`, `v[., g]` for this token in the KV cache (qwen4exp.cpp:997-998). The current token
   is stored before the attention is computed, and it attends to itself.
8. **Attention** (grouped-query: query head `h` uses kv head `g = h / 8`, integer division;
   ggml-cpu/ops.cpp:9122-9190):

       for each head h, for each cached cell j in SEL(t):
           s[j] = 0.0625 * sum_{c<256} q[c, h] * K_j[c, h/8]             (0.0625 = 1/sqrt(256), qwen4exp.cpp:1076)
       pr = softmax over j in SEL(t) of s
       o[c, h] = sum_{j in SEL(t)} pr[j] * V_j[c, h/8]

   Cells not in `SEL(t)` have an additive mask of -inf (probability exactly 0). There is no other mask:
   the QSA selection replaces the causal mask (qwen4exp.cpp:896-897, 1005). `SEL(t)` only ever contains
   cells at or before token t in sequence order, so the attention is causal.
9. **Output gate** (qwen4exp.cpp:1087-1090): `o[c, h] = o[c, h] * sigmoid(gate[c, h])`.
10. **Output projection**: flatten `of[256*h + c] = o[c, h]` (4096), then
    `a[i] = sum_{j<4096} attn_output[j, i] * of[j]`, i < 2048.

---

## 5. Linear attention block (type L, gated delta net) - qwen4exp.cpp:1099-1229

Input `x[2048]`. State: conv window `CW[3, 8192]` and delta-net state `S[128, 128, 32]` (section 11).

1. **Merged projection** `attn_qkv_gate [2048, 12288]` (qwen4exp.cpp:691-705):

       pz[o] = sum_j attn_qkv_gate[j, o] * x[j]       o < 12288
       qkv[c] = pz[c]            c < 8192      (conv input channels)
       z[i]   = pz[8192 + i]     i < 4096      (output gate, used in step 9)

   Channel map of `qkv`: 0..2047 = Q (16 heads x 128), 2048..4095 = K (16 x 128), 4096..8191 = V (32 x 128).
2. **beta / alpha** from `ssm_beta_alpha [2048, 64]` (qwen4exp.cpp:1124-1132):

       ba[o] = sum_j ssm_beta_alpha[j, o] * x[j]     o < 64
       beta[h]  = sigmoid(ba[h])                              h < 32
       g[h]     = softplus(ba[32 + h] + ssm_dt.bias[h]) * ssm_a[h]        (qwen4exp.cpp:1146-1150)

   `ssm_a` is used as stored (the comment says it holds `-exp(A_log)`, i.e. negative values, so
   `exp(g[h])` is a decay in (0, 1]).
3. **Causal depthwise conv**, kernel 4, no bias, over time, per channel (qwen4exp.cpp:1164-1171,
   ggml-cpu/ops.cpp:10641-10690). Let `X[c, t]` be `qkv` for the tokens of this batch and
   `X[c, -1], X[c, -2], X[c, -3]` the three previous tokens' `qkv` (the conv window; zeros before the
   sequence start). `ssm_conv1d [4, 8192]`: `w[i, c] = flat[i + 4*c]`.

       cv[c, t] = sum_{i=0}^{3} w[i, c] * X[c, t - 3 + i]

   (`w[3, c]` multiplies the current token.) The sum is accumulated in float32 in the order i = 0..3.
4. `cv[c, t] = silu(cv[c, t])` (qwen4exp.cpp:1174).
5. **Split** (qwen4exp.cpp:1182-1198): `qc[d, hk] = cv[128*hk + d]`, `kc[d, hk] = cv[2048 + 128*hk + d]`
   (hk < 16), `vc[d, hv] = cv[4096 + 128*hv + d]` (hv < 32), d < 128.
6. **L2 norm of q and k** per key head over 128 dims (qwen4exp.cpp:1207-1208, models.h:14-18).
   The code is `rmsnorm(x, eps/n) * 1/sqrt(n)`, which is exactly:

       qn[d, hk] = qc[d, hk] / sqrtf( (sum_d qc[d,hk]^2)/128 + 1e-6/128 ) * (1/sqrtf(128))
                 ( = qc / sqrt(sum qc^2 + 1e-6) mathematically )

   Same for k. V is not normalized.
7. **Gated delta rule**, sequential over tokens, per value head `hv` (ggml-cpu/ops.cpp:11935-12055).
   Key/query head used by value head `hv` is `hk = hv % 16` (`iq1 = iv1 % neq1`, ops.cpp:11939-11940).
   With `S[i][j]` the 128x128 state of head `hv` (i = key index, j = value index):

       S[i][j] *= expf(g[hv])                                       for all i, j
       delta[j] = ( vc[j, hv] - sum_i S[i][j] * kn[i, hk] ) * beta[hv]
       S[i][j] += kn[i, hk] * delta[j]
       out[j, hv] = ( sum_i S[i][j] * qn[i, hk] ) * (1/sqrtf(128))

   The output uses the state AFTER this token's update. Quoted:

       ggml_vec_scale_f32(S_v * S_v, s_out, expf(g_d[0]));
       ... delta[j] = (v_d[j] - sum) * beta_val;          // sum = dot(row j of M, k)
       ... ggml_vec_mad_f32(S_v, &s_out[j * S_v], k_d, delta[j]);
       ... attn_data[j] = sum * scale;                    // sum = dot(row j of M, q), scale = 1/sqrt(S_v)

   Memory layout of the state in the code: `M[j*128 + i] = S[i][j]`, heads consecutive
   (`flat = (hv*128 + j)*128 + i`).
8. **Output norm** per value head over 128 dims (qwen4exp.cpp:718-728, 1220):
   `on[j, hv] = out[j, hv] * (1/sqrtf(mean_j out[.,hv]^2 + EPS)) * ssm_norm[j]`.
9. **Output gate**: `on[j, hv] *= sigmoid(z[128*hv + j])`. The code comment stresses this is sigmoid, not
   silu (qwen4exp.cpp:723).
10. **Output projection** `ssm_out [4096, 2048]`: `a[i] = sum_{o<4096} ssm_out[o, i] * on_flat[o]`,
    `on_flat[128*hv + j] = on[j, hv]`.

---

## 6. FFN: MoE + gated shared expert - qwen4exp.cpp:1231-1285, llama-graph.cpp:2368-2775

Input `y[2048]`.

1. **Router**: `lg[e] = sum_j ffn_gate_inp[j, e] * y[j]`, e < 256 (llama-graph.cpp:2400).
2. **Softmax over all 256 experts, BEFORE the top-k**: `pb = softmax(lg)` (llama-graph.cpp:2415,
   gating func SOFTMAX, qwen4exp.cpp:1253).
3. **Top-8**: the 8 experts with the largest `pb` (full descending argsort, first 8;
   llama-graph.cpp:2481). No selection bias, no expert groups.
4. **Weights**: `wt[k] = pb[e_k]`, then renormalize over the selected 8 (`norm_w = true`,
   qwen4exp.cpp:1251; llama-graph.cpp:2506-2527):

       sum = max( sum_k wt[k], 6.103515625e-5 )         (clamp, not "+ eps"; expert_weights_norm_eps is 0)
       wt[k] = wt[k] / sum

   No further scale (`expert_weights_scale` is 0, llama-graph.cpp:2528).
5. **Each selected expert e** (separate gate/up weights; the file has no merged `ffn_gate_up_exps`):

       up[i] = sum_j ffn_up_exps[j, i, e]   * y[j]        i < 512
       gt[i] = sum_j ffn_gate_exps[j, i, e] * y[j]
       hh[i] = silu(gt[i]) * up[i]                               (llama-graph.cpp:2636; no clamp, swiglu_clamp_exp = 0)
       ex[d] = sum_{i<512} ffn_down_exps[i, d, e] * hh[i]        d < 2048

6. `moe[d] = sum_{k<8} wt[k] * ex_k[d]` (weights applied AFTER the expert, llama-graph.cpp:2736-2765;
   summed in selection order k = 0..7).
7. **Shared expert** on the same `y` (qwen4exp.cpp:1258-1266):

       su[i] = sum_j ffn_up_shexp[j, i]   * y[j]         i < 512
       sg[i] = sum_j ffn_gate_shexp[j, i] * y[j]
       sh[d] = sum_i ffn_down_shexp[i, d] * ( silu(sg[i]) * su[i] )

8. **Shared expert gate**: one scalar per token (qwen4exp.cpp:1269-1275):

       sgate = sigmoid( sum_j ffn_gate_inp_shexp[j] * y[j] )

9. `f[d] = moe[d] + sh[d] * sgate` (qwen4exp.cpp:1278).

---

## 7. PLE - n-gram hash embedding (block 1 only)

### 7.1 Hash (host side, exact integers) - qwen4exp.cpp:1315-1386

Constants from the GGUF:

    m[0..2]    = [23703573157769, 20109073645365, 8052911324071]            (uint64)
    off[0..15] = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                  80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
    voc[0..15] = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                  10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
    EOS_PLE    = 248044       (ple.eos_token_id; note the tokenizer's own eos id is 248046 and 248044 is its pad id)

Heads 0..7 are the bigram heads, heads 8..15 the trigram heads. For the token at index `i`:

1. Context, newest first: `ctx[0]` = this token's id; `ctx[1]` = previous token id; `ctx[2]` = the one
   before. A predecessor that does not exist (before the sequence start) reads as "missing".
2. EOS reset, scanning s = 1, 2 in order with a sticky flag `cut` (qwen4exp.cpp:1352-1360):

       cut = false
       for s in 1..2:
           t = cut ? missing : predecessor(s)
           cut = cut || t is missing || t == EOS_PLE
           ctx[s] = cut ? EOS_PLE : t

   So an EOS_PLE (or the sequence start) in the window replaces itself and everything older by EOS_PLE.
   The current token being EOS_PLE does not cut its own context.
3. For n = 2 and n = 3, all arithmetic in uint64 with wrap-around (mod 2^64), XOR between the products:

       mixed_2 = (ctx[0] * m[0]) ^ (ctx[1] * m[1])
       mixed_3 = (ctx[0] * m[0]) ^ (ctx[1] * m[1]) ^ (ctx[2] * m[2])

   Token ids are widened as non-negative int64 -> uint64 before the multiply.
4. Rows (unsigned 64-bit modulo, then add; the result fits int32):

       for g in 0..7:   row[g]     = mixed_2 % voc[g]     + off[g]
       for g in 0..7:   row[8 + g] = mixed_3 % voc[8 + g] + off[8 + g]

Quoted:

    uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
    for (int64_t j = 1; j < n; ++j) { mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j]; }
    idx[i * n_heads + h_i] = (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);

Special ids: only `EOS_PLE = 248044`. `ple.image_token_id = 248056` is only substituted for image
(embedding) inputs and is irrelevant for text.

### 7.2 Gather - qwen4exp.cpp:1423-1444

`per_layer_token_embd [128, 160003584]` (IQ4_NL; rows are dequantized individually). No scale tensor in
this file (`per_layer_token_embd.scale` is absent, so qwen4exp.cpp:1437 is skipped).

    ple_emb[128*h + c] = per_layer_token_embd[c, row[h]]        h < 16, c < 128       -> [2048]

### 7.3 Injection - qwen4exp.cpp:1446-1518

Inputs: `R[2048, 4]` (the residual entering block 1), `ple_emb[2048]`. State: `PH[9, 8192]` (section 11).

1. `key[i]   = sum_{j<2048} ple_key[j, i]   * ple_emb[j]`, i < 8192; view as `key[d, s] = key[d + 2048*s]`.
   `value[d] = sum_{j<2048} ple_value[j, d] * ple_emb[j]`, d < 2048.
2. Grouped norms (per stream over 2048 dims, EPS, then gamma `[2048, 4]`):
   `kn[d, s] = rmsnorm_d(key[., s]) * ple_norm_key[d, s]`,
   `qn[d, s] = rmsnorm_d(R[., s]) * ple_norm_query[d, s]`.
3. Per-stream scalar gate (qwen4exp.cpp:1467-1471):

       sc[s]  = ( sum_{d<2048} kn[d, s] * qn[d, s] ) * (1/sqrtf(2048))
       mag    = sqrtf( max( |sc[s]|, 1e-6 ) )
       gt[s]  = sigmoid( sgn(sc[s]) * mag )           (sc == 0 gives sigmoid(0) = 0.5)

4. `gv[d, s] = value[d] * gt[s]` (the same value vector for all 4 streams, scaled per stream).
5. `nv[d, s] = rmsnorm_d(gv[., s]) * ple_norm_conv[d, s]`; flatten `nv[c]`, `c = d + 2048*s`, 8192 channels.
6. **Dilated causal depthwise conv**, kernel 4, dilation 3 (= n-gram size), no bias
   (qwen4exp.cpp:1486-1511). `ple_conv1d [4, 8192]`: `w[k, c] = flat[k + 4*c]`. With `NV[c, t]` the `nv`
   of token t (zeros before the sequence start):

       co[c, t] = sum_{k=0}^{3} w[k, c] * NV[c, t - 3*(3 - k)]

   i.e. taps at t-9, t-6, t-3, t; `w[3, c]` multiplies the current token.
7. `co[c, t] = silu(co[c, t])`.
8. Output (qwen4exp.cpp:1517): `R'[d, s] = R[d, s] + ( gv[d, s] + co[d + 2048*s] )`.

Note the conv input is the normalized `nv` (step 5) but the term added in step 8 is the un-normalized
`gv` (step 4).

---

## 8. Final head - qwen4exp.cpp:576-587

There is no `output_norm` tensor. The final normalization is the head hyper-connection mixer.

1. `z = hc_mix_head(R)` with `output_hc_norm`, `output_hc_down`, `output_hc_up` (section 3.3) -> `z[2048]`.
2. `logits[v] = sum_{d<2048} output[d, v] * z[d]`, v < 248320. `output.weight` is a separate tensor in
   this file (not tied to `token_embd`).

---

## 9. Indexer / QSA block-sparse attention (type A blocks) - qwen4exp.cpp:823-960, llama-memory-hybrid-idx.cpp

All ten type A blocks have `compress_ratios = 4`, so QSA is active on all of them (qwen4exp.cpp:1033); the
dense `build_attn` branch at qwen4exp.cpp:1081 is never taken with this file.

### 9.1 Definitions (single sequence)

- `r` = rank of a token in the sequence (0 for the first token, +1 per token). For contiguous text
  starting at position 0, `r == pos`.
- Pool (block) `b` = the 4 tokens with ranks `4b .. 4b+3`. A pool exists only once all 4 members are in
  the cache (llama-memory-hybrid-idx.cpp:447-451, "by order" mode, qwen4exp.cpp:82).
- For a token of rank `r`:
  - visible pools: `b = 0 .. nv-1` with `nv = floor((r + 1) / 4)` (pools whose last member has rank <= r;
    llama-memory-hybrid-idx.cpp:952);
  - tail: the `n_tail = (r + 1) % 4` most recent tokens, ranks `r, r-1, ..., r-n_tail+1`, i.e. the members
    of the incomplete block including the token itself (llama-memory-hybrid-idx.cpp:977-996).
  Visible pools plus tail cover exactly ranks `0..r`.

### 9.2 Per token, per type A block

Input: the same `x[2048]` that feeds q/k/v, position `p`.

1. **Raw key** (qwen4exp.cpp:842): `kr[c] = sum_j indexer.k_proj[j, c] * x[j]`, c < 128. No norm, no RoPE.
   Stored per token (indexer cache row = `[kr (128) | pooled slot (128), zeroed]`, qwen4exp.cpp:845-847).
2. **Pooled key of a block**, computed once, when the block's 4th member is processed
   (qwen4exp.cpp:852-868):

       pm[c]  = 0.25 * ( kr_{4b}[c] + kr_{4b+1}[c] + kr_{4b+2}[c] + kr_{4b+3}[c] )      (sum in member order, then * 1/4)
       pk[c]  = pm[c] * (1/sqrtf(mean_c pm^2 + EPS)) * indexer.k_norm[c]
       PK_b   = RoPE(pk, position of the block's FIRST member)                (section 10, 128-dim vector)

   Stored persistently (in the code: in the pooled slot of the last member's row). A block completed inside
   the current batch is pooled before any token of the batch is scored.
3. **Indexer query** (qwen4exp.cpp:877-881): `qi[o] = sum_j indexer.q_proj[j, o] * x[j]`, o < 512;
   `q[c, a] = qi[128*a + c]`, a < 4; per head `q[., a] = rmsnorm_c(q[., a]) * indexer.q_norm[c]`; then
   RoPE at this token's position `p`.
4. **Score** of each visible pool b (qwen4exp.cpp:883-887, ggml-cpu/ops.cpp:13288-13298):

       score[b] = sum_{a<4} max( sum_{c<128} q[c, a] * PK_b[c], 0 ) * (1/sqrtf(128))

   Head sum unweighted except for the common factor; ReLU per head. Invisible pools get `-inf`.
   A visible score is always >= 0.
5. **Top-k** (qwen4exp.cpp:889-890): keep the `n_top = min(n_pool_padded, top_k / KP)` highest-scoring pools,
   where `top_k / KP = 2048 / 4 = 512` and `n_pool_padded = max(64, round_up(n_pools + 1, 64))`
   (llama-memory-hybrid-idx.cpp:365-367), which is always > the real pool count. Picked pools that are
   invisible (score -inf) are dead and select nothing (qwen4exp.cpp:938-940).
6. **Selection**: `SEL(t)` = all 4 member cells of every live picked pool, plus the tail cells
   (qwen4exp.cpp:909-913). Mask = 0 for cells in `SEL(t)`, -inf for every other cell (qwen4exp.cpp:896).

### 9.3 Short contexts: QSA degenerates to plain causal full attention

If `nv <= 512`, every visible pool is picked: visible scores are >= 0 and invisible ones are -inf, so
visible pools always rank first, and `n_top = min(n_pool_padded, 512)` with `n_pool_padded > nv` gives
`n_top >= nv` whenever `nv <= 512`. Then `SEL(t)` = all ranks `0..r`.

`nv = floor((r+1)/4) <= 512` holds iff `r <= 2050`.

**Therefore: for a token whose rank is <= 2050 (a context of at most 2051 tokens including the token
itself), the attention of every type A block is exactly dense causal attention over all cached tokens, and
the scores, the top-k and the indexer query (steps 3-6) can be skipped.** From rank 2051 on, each token
attends to the 512 best-scoring complete blocks (2048 tokens) plus the 0..3 tail tokens.

Caveat for an implementation that wants to cross the 2051 boundary later: the raw keys `kr` (step 1) of
every token and the pooled keys (step 2) cannot be recomputed afterwards because the block inputs `x` of
old tokens are not kept. Either compute and store `kr` (one 2048->128 matmul per token per type A block)
and the pooled keys from the first token on, or declare contexts above 2051 tokens unsupported.

Note that when the selection is active the most recent COMPLETE block is not forced into the selection;
only the incomplete tail is (qwen4exp.cpp:83 `indexer_kpool_select_tail`).

---

## 10. RoPE - llama-graph.cpp:1818-1839, ggml-cpu/ops.cpp:6347-6435, 6499-6568

Rope type for this arch is IMROPE (interleaved M-RoPE, llama-model.cpp:3975-3982) with
`n_dims = rope.dimension_count = 64` and sections `[11, 11, 10, 0]` (sum 32 = number of rotated pairs).

For a **text token** the batch expands its position `p` to the 4 components `[t, h, w, e] = [p, p, p, 0]`
(llama-batch.cpp:180-193). The pooled indexer keys use `[p0, p0, p0, p0]` with `p0` the first member's
position (llama-memory-hybrid-idx.cpp:887-890). With IMROPE, pair index `j` (0..31) takes its angle base
from t if `j % 3 == 0`, h if `j % 3 == 1` (and j < 33), w if `j % 3 == 2` (and j < 30), else e. For
j in 0..31 no pair falls to `e`. Since t = h = w = p for text, **every pair uses the same position `p`**
and the M-RoPE reduces to ordinary NeoX-style RoPE on the first 64 dims:

    theta_scale = powf(1e7, -2.0f/64)                   (= 1e7^(-1/32))
    theta_j     = p * theta_scale^j                     j = 0 .. 31
    for j in 0..31:
        x0 = v[j];  x1 = v[j + 32]
        v'[j]      = x0*cosf(theta_j) - x1*sinf(theta_j)
        v'[j + 32] = x0*sinf(theta_j) + x1*cosf(theta_j)
    v'[c] = v[c]  for c >= 64                           (dims 64..255 of q/k, dims 64..127 of the indexer vectors, are NOT rotated)

Details that matter for matching floats:

- `theta_j` is built by repeated float32 multiplication, not by `powf` per j: `theta = (float) p;` then
  after each pair `theta *= theta_scale` (ops.cpp:6352, 6410-6413). `p` is converted from int32 to float.
- Pairing is (j, j + n_dims/2) = (j, j + 32), NOT (2j, 2j+1) (ops.cpp:6568, `rotate_pairs(n_dims, n_dims/2, ...)`).
- No YaRN / frequency scaling with default context parameters: `freq_scale = 1`, `ext_factor = 0`,
  `attn_factor = 1` (rope scaling type is NONE for this file), so cos/sin are used unscaled.
- The same function and the same `n_dims = 64` apply to: attention q (per head, 256-dim), attention k
  (per kv head, 256-dim), indexer q (per head, 128-dim), pooled indexer keys (128-dim).
- V, the raw indexer keys, and all linear-attention vectors are never rotated.
- K is stored in the cache already rotated at its absolute position; nothing is re-rotated later.

Position values: `p` is the token's absolute position in the sequence, starting at 0 for the first token
fed (no BOS is inserted: `tokenizer.ggml.add_bos_token = false`).

---

## 11. State carried between tokens

All state is zero / empty at sequence start.

| owner | what | shape per sequence | initial | update rule |
|---|---|---|---|---|
| global | number of tokens so far (= next position / rank) | scalar | 0 | +1 per token |
| PLE hash (block 1) | the previous 2 token ids | 2 ints | "missing" (reads as EOS_PLE) | shift in each token id (the code reads them back from the KV cache cells, qwen4exp.cpp:1345-1346) |
| PLE conv (block 1) | `PH`: last 9 columns of `nv` (section 7.3 step 5) | `[9, 8192]` float32 (73728) | zeros | after a batch: the last 9 time columns of `[PH | new nv columns]` (qwen4exp.cpp:1416-1418, llama-graph.cpp:4297-4308) |
| each type L block (30x) | `CW`: last 3 columns of `qkv` (section 5 step 1, the conv INPUT, before conv/silu) | `[3, 8192]` float32 (24576) | zeros | last 3 time columns of `[CW | new qkv columns]` |
| each type L block (30x) | `S`: delta-net state | `[128, 128, 32]` float32 (524288) | zeros | section 5 step 7, after every token |
| each type A block (10x) | K cache: normalized, RoPE-rotated keys | `[256, 2]` per token | empty | append per token (section 4 step 7) |
| each type A block (10x) | V cache | `[256, 2]` per token | empty | append per token |
| each type A block (10x) | raw indexer key `kr` | `[128]` per token | empty | append per token (section 9.2 step 1) |
| each type A block (10x) | pooled indexer key `PK_b` | `[128]` per complete block of 4 tokens | empty | computed when the block's 4th token arrives (section 9.2 step 2) |

Layout notes (only needed for binary compatibility with llama.cpp state, not for correctness):

- Conv windows are stored as `[cols, channels]` with the time column innermost:
  `flat = col + n_cols*channel`, oldest column first (qwen4exp.cpp:1413, llama-graph.cpp:4298-4305).
- `S` flat index = `(hv*128 + j)*128 + i` for `S[i][j]` (section 5 step 7).
- Sizes in hparams: `n_embd_r = 3 * 8192`, `n_embd_s = 128 * 4096`, PLE row `9 * 8192`
  (llama-hparams.cpp:238, 271, 281-288).

Default cache element types (llama-context.cpp:4412-4413): the attention K and V caches AND the indexer
key cache are **F16** (`type_k = type_v = GGML_TYPE_F16`; the indexer cache is created with `type_k`,
llama-memory-hybrid-idx.cpp:68-71). The recurrent states (`CW`, `S`, `PH`) are F32. So in llama.cpp every
K, V, raw indexer key and pooled indexer key is rounded to half precision when stored, and the attention
reads the rounded values - including the current token's own K/V. See section 14.

The MTP draft block has its own separate attention + indexer caches for block 40 and no recurrent state
(llama-model.cpp:3456-3462).

---

## 12. OPTIONAL: MTP / "nextn" draft head (block 40) - qwen4exp.cpp:590-683

Not needed for normal next-token logits. It is a one-block model that, given the trunk's hidden state for
position t and the embedding of the token chosen for position t+1, predicts the token after that.

Inputs per draft token: a token id `tk` (or its embedding) and `h[8192]`.
For the first draft step `h` is the trunk's `h_nextn` (section 2 step 5: the 8192-wide residual after
block 39, before the final mixer). For later draft steps `h` is the previous draft step's own output
residual (step 7 below).

1. `e[d] = token_embd[d, tk]`.
2. `hn = rmsnorm(h over ALL 8192 dims, EPS) * nextn.hnorm[i]`, i < 8192 - one RMS over the whole
   `hc*n_embd` width, not per stream (qwen4exp.cpp:329, 642; commit 423c5e3e1). View `hn[d, s] = hn[d + 2048*s]`.
3. `en[d] = rmsnorm(e over 2048 dims, EPS) * nextn.enorm[d]`.
4. Per stream s (qwen4exp.cpp:651-653), `nextn.eh_proj [4096, 2048]`, input = `[en (2048) ; hn[., s] (2048)]`:

       R[d, s] = sum_{j<2048} eh_proj[j, d] * en[j]  +  sum_{j<2048} eh_proj[2048 + j, d] * hn[j, s]

5. `(x, inj) = hc_mix(R, blk.40.hc_attn_*)`; `a = full_attn(x)` exactly as section 4 with block 40's
   tensors, its own K/V cache and its own indexer cache (section 9); `R = hc_combine(R, a, inj)`.
6. `(y, inj) = hc_mix(R, blk.40.hc_ffn_*)`; `f = ffn(y)` (section 6, block 40 tensors);
   `R = hc_combine(R, f, inj)`.
7. `h_next[d + 2048*s] = R[d, s]` - fed as `h` to the next draft step (qwen4exp.cpp:666-671).
8. `z = hc_mix_head(R)` with `nextn.hc_head_norm`, `nextn.hc_head_down`, `nextn.hc_head_up` (section 3.3).
9. `logits[v] = sum_d output[d, v] * z[d]` - the SAME `output.weight` as the trunk (qwen4exp.cpp:680).

What positions the draft tokens get and how the draft block's KV cache is primed/rolled back is decided by
the caller (llama-context.cpp / the speculative-decoding driver), which was not traced. See section 14.

---

## 13. Tensors in the file that the trunk forward pass never touches

- All `blk.40.*` tensors (30 tensors: the MTP block; the other 881 tensors of split 1 are the trunk). They are only used by section 12, and are skipped at
  load time unless MTP is enabled (`nextn_flags`, llama-model.cpp:4241-4260).
- Of `per_layer_token_embd` (160003584 rows) only 16 rows per token are read. Rows from
  `off[15] + voc[15] = 160003086` to the end (498 rows) are converter padding and can never be addressed.
- Nothing else: every other tensor in the file is used by sections 2-9. There is no `output_norm`, no
  `rope_freqs`, no separate `hc_*_down` / `hc_*_inject` / `attn_qkv` / `attn_gate` / `ssm_beta` /
  `ssm_alpha` / `ffn_gate_up_exps` tensor in this file (the code would accept them as alternatives to the
  merged ones, qwen4exp.cpp:241-255).

Metadata keys present but unused for text inference: `ple.image_token_id`, `context_length`,
`general.sampling.*`.

---

## 14. Things I could not determine with certainty, and precision caveats

Read this list before debugging a logit mismatch.

1. **Bit-exact logits are not achievable from the math alone.** The llama.cpp CPU backend does not compute
   `W*x` in float32 for quantized weights: the activation vector `x` is first quantized to the weight
   type's `vec_dot_type` and an integer dot product is done (ggml-cpu/ggml-cpu.c:225-430, 1553-1720).
   From that table: Q4_K / Q5_K / Q6_K weights -> activations quantized to Q8_K; Q8_0 and IQ4_NL weights ->
   activations quantized to Q8_0; BF16 weights -> activations converted to BF16; F32 (and, in this fork,
   apparently F16) weights -> F32 dot. I read the type table through a filtered listing, so verify the
   per-type entry before relying on it. A float32 re-implementation with dequantized weights will match
   llama.cpp only to roughly 2-3 significant digits per matmul input, which is the same order as llama.cpp's
   own backend-to-backend differences. Weight dequantization formats (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL,
   BF16, F16) are out of scope of this document.
2. **F16 caches** (section 11): K, V, raw and pooled indexer keys are stored as F16 by default and read
   back rounded. The flash-attention kernel also converts the query row to the K type before the dot
   product (`q_to_vec_dot`, ggml-cpu/ops.cpp near 9193) - I saw the call but did not read the conversion,
   so "q is rounded to F16 too" is an inference. Whether flash attention is on is decided at context
   creation (`LLAMA_FLASH_ATTN_TYPE_AUTO` by default, llama-context.cpp:294, 4402); both paths compute the
   formula in section 4 step 8.
3. **Top-k tie-breaking is unspecified.** MoE top-8 uses `std::sort` with a `>` comparator on the
   probabilities (ggml-cpu/ops.cpp:8841-8880); the indexer top-512 uses `std::partial_sort`
   (ops.cpp:8909-8946). Neither is stable; equal values are ordered implementation-defined. Exact ties are
   improbable for the MoE; for the indexer they matter only above 2051 tokens (and scores of exactly 0
   from the ReLU can tie there). The order of the 8 selected experts also sets the float summation order
   in section 6 step 6.
4. **Fused ops not read.** With default settings the graph uses fused kernels
   (`ggml_dsv4_hc_pre_gated`, `ggml_dsv4_hc_post`, `ggml_top_k_mask`, `ggml_flash_attn_ext`;
   llama-context.cpp:309-315). I specified the math from the unfused fallback code in qwen4exp.cpp and from
   the header comments (ggml.h:2555-2577), and for flash attention from a partial read of the inner loop.
   I did not read the fused kernels' bodies; their float operation order may differ from the unfused code.
5. **Value-head to key-head mapping in the delta net** is `hk = hv % 16` in the CPU kernel
   (ops.cpp:11939-11940). I did not check this against the original PyTorch reference (which might repeat
   key heads as `hv / 2`); the document follows the code.
6. **`ssm_a` semantics**: the code multiplies `softplus(alpha + dt_bias)` by the stored `ssm_a` and
   exponentiates. The comment says the tensor holds `-exp(A_log)`. I did not inspect the tensor values;
   use the tensor as stored.
7. **MTP driver** (section 12): which trunk row is passed as `h`, which positions draft tokens get, and
   how the block-40 cache is primed with the prompt and rolled back after rejected drafts are in
   llama-context.cpp and the speculative driver, which I did not read.
8. **Cache edits** (removing tokens, context shift, copying sequences) regroup the indexer pools and are
   handled by `mem_idx_stale` (llama-memory-hybrid-idx.cpp:158-240, 640-734). Not specified here; the
   document assumes an append-only single sequence starting at position 0. For a sequence that does not
   start at position 0, "rank" (section 9) and "position" (section 10) differ; ranks drive the pooling,
   positions drive RoPE and the PLE predecessor lookup.
9. **Inactive code paths assumed off**: LoRA adapters, control vectors, Hadamard-rotated weights or
   caches (`hdmd`, `self_k_rot`: only for quantized cache types, llama-kv-cache.cpp:302-340), per-tensor
   weight scales (`w_scales`, FP8/NVFP4 only), `prec_policy` precision overrides, recurrent-state rollback
   (`n_rs_seq` default 0, so `rs_replay` is false), `moe_random_routing`, MoE cache. I confirmed the
   defaults for `n_rs_seq`, `type_k/type_v`, `flash_attn_type`; the others I assumed from context.
10. **RoPE scaling**: I assumed default context parameters (`rope_freq_scale = 1`, YaRN off, freq_base
    taken from the file = 1e7). The file has no rope scaling keys, so this should hold unless the server
    is started with explicit rope overrides.
11. **Code vs. comment disagreements noticed** (code followed in every case):
    - qwen4exp.cpp:322 comment says the MTP block is "fed by [enorm(e) ; hnorm(h)_s]" suggesting a
      per-stream hnorm; the code (and the comment at :329) normalizes over all 8192 dims at once.
    - qwen4exp.cpp:1037 "Qwen3Next uses a single Q projection" and :1068 "Apply IMRoPE" are inherited
      comments; the behaviour is as specified in sections 4 and 10.
    - qwen4exp.cpp:1288 comment writes the hash with `t[p-n+1]*m[n-1]`; the code indexes the context
      newest-first (`ctx[j]` = j tokens back, multiplied by `m[j]`), which is the same thing.
    - The user-supplied model facts list `ple.eos_token_id 248044`; the tokenizer's eos is 248046 and
      248044 is the pad id. The PLE hash uses 248044 as given by the `ple.eos_token_id` key.
12. **Not verified numerically.** Nothing in this document was checked by running the model; it is a
    reading of the code. A recommended check is to dump the per-layer tensors that llama.cpp names via
    `cb(...)` ("hc_mixed", "attn_output", "linear_attn_out", "ffn_out", "l_last", "result_norm") and
    compare layer by layer.

---

## 15. Compact per-token recipe (context <= 2051 tokens, one token at a time)

    p = n_tokens_so_far
    e = token_embd[:, tok]                                   # [2048]
    rows = ple_hash(tok, prev1, prev2)                       # 16 ints, section 7.1
    ple_emb = concat_h per_layer_token_embd[:, rows[h]]      # [2048]
    R[:, s] = e for s in 0..3

    for il in 0..39:
        if il == 1: R = PLE(R, ple_emb)                      # 7.3, updates PH
        x, inj = hc_mix(R, hc_attn[il])                      # 3.1
        if il % 4 == 3:
            kr = indexer.k_proj * x  -> store; pool every 4th token   # 9.2 steps 1-2 (needed only to go past 2051 tokens)
            a = full_attn(x, p)                              # 4, dense causal over all cached K/V, appends K/V
        else:
            a = linear_attn(x)                               # 5, updates CW and S
        R[:, s] += a * 2*sigmoid(inj[s])                     # 3.2
        y, inj = hc_mix(R, hc_ffn[il])
        f = moe(y) + shexp(y) * sigmoid(ffn_gate_inp_shexp . y)       # 6
        R[:, s] += f * 2*sigmoid(inj[s])

    z = hc_mix_head(R, output_hc)                            # 3.3
    logits = output^T z                                      # 8
    prev2, prev1 = prev1, tok;  n_tokens_so_far += 1
