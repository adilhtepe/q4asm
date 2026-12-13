// q4g.cl: the kernels of gpu/q4g.c, a forward pass of qwen4exp with every layer on the iGPU.
// The mathematics is SPEC.md's; section numbers below refer to it.  Activations of quantized
// products are quantized as llama.cpp and q4asm do (Q8_0 scheme for Q8_0 weights, Q8_K for the
// K formats); float sums are in this file's own order, so results equal q4asm's up to rounding.
//
// Weights and int8 activations are read as 32-bit words wherever their layout allows: byte
// loads run at half the rate on this GPU (LLM-opti/results/first-speed.jsonl, 2026-12-11).
//
// Built with -DG=<tokens per work item of a Q8 product> -DGE=<tokens per work item of an expert>.
#pragma OPENCL FP_CONTRACT OFF

#define EPS 1e-6f
inline float sum16(float16 v) { float8 a = v.lo + v.hi; float4 b = a.lo + a.hi; float2 c = b.lo + b.hi; return c.x + c.y; }
inline float max16(float16 v) { float8 a = fmax(v.lo, v.hi); float4 b = fmax(a.lo, a.hi); float2 c = fmax(b.lo, b.hi); return fmax(c.x, c.y); }
inline int isum16(int16 v) { int8 a = v.lo + v.hi; int4 b = a.lo + a.hi; int2 c = b.lo + b.hi; return c.x + c.y; }
inline float sgm(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float16 sgm16(float16 x) { return 1.0f / (1.0f + exp(-x)); }
inline float16 silu16(float16 x) { return x / (1.0f + exp(-x)); }

// The value a quantizer reads: 0 x, 1 silu(0.25 x) (mixer bottleneck, 3.1 step 3),
// 2 silu(x) * x2 (swiglu), 3 x * sigmoid(x2) (output gates).
inline float16 ldv(int op, const __global float *s, const __global float *s2, int i) {
  float16 v = vload16(i, s);
  if (op == 1) v = silu16(0.25f * v);
  else if (op == 2) v = silu16(v) * vload16(i, s2);
  else if (op == 3) v = v * sgm16(vload16(i, s2));
  return v;
}

// The scales of Q8_0 activations: block b of token t at ad[b * TS + t], so that the scales of
// a group of neighbouring tokens are one load (ADT 0: at ad[t * blocks + b], one load a token).
#ifndef TS
#define TS 512
#endif
#ifndef ADT
#define ADT 1
#endif
#if ADT
#define ADI(t, b, nb) ((b) * TS + (t))
#else
#define ADI(t, b, nb) ((long) (t) * (nb) + (b))
#endif

// ---- quantizers --------------------------------------------------------------------------

// Q8_0 scheme: per block of 32, d = max|x| / 127, q = round(x / d).  Work item (block, token).
__kernel void q80(__global const float *src, int sbase, int sts, __global const float *src2, int s2base, int s2ts,
                  int op, int n, __global char *aq, __global float *ad) {
  int b = get_global_id(0), t = get_global_id(1);
  const __global float *s = src + (long) t * sts + sbase + 32 * b, *s2 = src2 + (long) t * s2ts + s2base + 32 * b;
  float16 v0 = ldv(op, s, s2, 0), v1 = ldv(op, s, s2, 1);
  float mx = max16(fmax(fabs(v0), fabs(v1)));
  float id = mx == 0.0f ? 0.0f : 127.0f / mx;
  __global char *q = aq + (long) t * n + 32 * b;
  vstore16(convert_char16_sat(convert_int16_rte(v0 * id)), 0, q);
  vstore16(convert_char16_sat(convert_int16_rte(v1 * id)), 1, q);
  ad[ADI(t, b, n >> 5)] = mx / 127.0f;
}

// Q8_K scheme: per block of 256, d = max|x| / 127, q = round(x / d), sums of q per 16.
// Work item (block, token).
__kernel void q8k(__global const float *src, int sbase, int sts, __global const float *src2, int s2base, int s2ts,
                  int op, int n, __global char *aq, __global float *ad, __global short *bs) {
  int b = get_global_id(0), t = get_global_id(1);
  const __global float *s = src + (long) t * sts + sbase + 256 * b, *s2 = src2 + (long) t * s2ts + s2base + 256 * b;
  float16 m = (float16) 0.0f;
  for (int i = 0; i < 16; i++) m = fmax(m, fabs(ldv(op, s, s2, i)));
  float mx = max16(m), id = mx == 0.0f ? 0.0f : 127.0f / mx;
  __global char *q = aq + (long) t * n + 256 * b;
  __global short *sb = bs + (long) t * (n >> 4) + 16 * b;
  for (int i = 0; i < 16; i++) {
    int16 qi = convert_int16_rte(ldv(op, s, s2, i) * id);
    qi = clamp(qi, -127, 127);
    vstore16(convert_char16(qi), i, q);
    sb[i] = (short) isum16(qi);
  }
  ad[(long) t * (n >> 8) + b] = mx / 127.0f;
}

// ---- products ----------------------------------------------------------------------------

#define D8(x, a) (dot(as_char4((x).s0), as_char4((a).s0)) + dot(as_char4((x).s1), as_char4((a).s1)) + dot(as_char4((x).s2), as_char4((a).s2)) + dot(as_char4((x).s3), as_char4((a).s3)) \
                + dot(as_char4((x).s4), as_char4((a).s4)) + dot(as_char4((x).s5), as_char4((a).s5)) + dot(as_char4((x).s6), as_char4((a).s6)) + dot(as_char4((x).s7), as_char4((a).s7)))
#define DU8(x, a) (dot(as_uchar4((x).s0), as_char4((a).s0)) + dot(as_uchar4((x).s1), as_char4((a).s1)) + dot(as_uchar4((x).s2), as_char4((a).s2)) + dot(as_uchar4((x).s3), as_char4((a).s3)) \
                 + dot(as_uchar4((x).s4), as_char4((a).s4)) + dot(as_uchar4((x).s5), as_char4((a).s5)) + dot(as_uchar4((x).s6), as_char4((a).s6)) + dot(as_uchar4((x).s7), as_char4((a).s7)))

// Q8 rows (per row n/32 half scales, then n int8) times the Q8_0 activations of T tokens.
// Work item (row, group of G tokens).  y[t * yts + ybase + row].
// Rows in blocks: the range is (rb rows of a block, tg token groups times the blocks), so that
// the token groups go over one block of rows before the next block is touched.
#define ROWTOK(GG) int i1 = get_global_id(1), r = get_global_id(0) + (i1 / tg) * rb, t0 = (i1 % tg) * GG; if (r >= rows) return;
__kernel void q8p(__global const int *w, __global const int *aq, __global const float *ad,
                  __global float *y, int ybase, int yts, int n, int T, int rows, int rb, int tg) {
  ROWTOK(G)
  int nb = n >> 5, nw = n >> 2;
  const __global int *grw = w + (long) (r >> 3) * (4 * nb + 2 * n), *val = grw + 4 * nb + (r & 7) * nw;   // the group of 8 rows: scales, then values
  int tt[G];
  float acc[G];
  for (int g = 0; g < G; g++) { tt[g] = min(t0 + g, T - 1); acc[g] = 0.0f; }
  for (int b = 0; b < nb; b++) {
    int8 x = vload8(b, val);
    float sw = vload_half(b * 8 + (r & 7), (const __global half *) grw);
#if ADT && G == 16
    float16 dv = vload16(0, ad + b * TS + t0) * sw;
#define TK(g, c) { int8 a = vload8(b, aq + (long) tt[g] * nw); acc[g] += (float) D8(x, a) * dv.c; }
    TK(0, s0) TK(1, s1) TK(2, s2) TK(3, s3) TK(4, s4) TK(5, s5) TK(6, s6) TK(7, s7)
    TK(8, s8) TK(9, s9) TK(10, sa) TK(11, sb) TK(12, sc) TK(13, sd) TK(14, se) TK(15, sf)
#else
#ifndef ABL
#define ABL 0
#endif
    for (int g = 0; g < G; g++) {                 // ABL: development, parts left out to see what they cost (wrong results)
#if ABL == 1
      int8 a = x + (int8) g;
#else
      int8 a = vload8(b, aq + (long) tt[g] * nw);
#endif
#if ABL == 2
      acc[g] += (float) (dot(as_char4(x.s0), as_char4(a.s0)) + dot(as_char4(x.s1), as_char4(a.s1)) + dot(as_char4(x.s2), as_char4(a.s2)) + dot(as_char4(x.s3), as_char4(a.s3))) * (sw * ad[ADI(tt[g], b, nb)]);
#elif ABL == 3
      acc[g] += (float) D8(x, a) * (sw * (float) g);
#elif ABL == 4
      acc[g] += (float) (a.s0 + a.s1 + a.s2 + a.s3 + a.s4 + a.s5 + a.s6 + a.s7 + x.s0) * (sw * ad[ADI(tt[g], b, nb)]);
#else
      acc[g] += (float) D8(x, a) * (sw * ad[ADI(tt[g], b, nb)]);
#endif
    }
#endif
  }
  for (int g = 0; g < G; g++) if (t0 + g < T) y[(long) (t0 + g) * yts + ybase + r] = acc[g];
}

// As q8p for two neighbouring rows per work item (row / 2, group of G2 tokens): an activation
// is loaded once for both rows.  The sums are formed as in q8p, so the results are the same.
#ifndef G2
#define G2 16
#endif
__kernel void q8p2(__global const int *w, __global const int *aq, __global const float *ad,
                   __global float *y, int ybase, int yts, int n, int T, int rows, int rb, int tg) {
  int i1 = get_global_id(1), r = (get_global_id(0) + (i1 / tg) * rb) * 2, t0 = (i1 % tg) * G2, nb = n >> 5, nw = n >> 2, rl = (2 * nb + n) >> 2;
  if (r >= rows) return;
  const __global int *grw = w + (long) (r >> 3) * (4 * nb + 2 * n), *val = grw + 4 * nb + (r & 7) * nw, *val1 = val + nw;
  int tt[G2];
  float acc[G2], acc1[G2];
  for (int g = 0; g < G2; g++) { tt[g] = min(t0 + g, T - 1); acc[g] = 0.0f; acc1[g] = 0.0f; }
  for (int b = 0; b < nb; b++) {
    int8 x = vload8(b, val), x1 = vload8(b, val1);
    float sw = vload_half(b * 8 + (r & 7), (const __global half *) grw), sw1 = vload_half(b * 8 + (r & 7) + 1, (const __global half *) grw);
    for (int g = 0; g < G2; g++) {
      int8 a = vload8(b, aq + (long) tt[g] * nw);
      float da = ad[ADI(tt[g], b, nb)];
      acc[g] += (float) D8(x, a) * (sw * da); acc1[g] += (float) D8(x1, a) * (sw1 * da);
    }
  }
  for (int g = 0; g < G2; g++) if (t0 + g < T) { y[(long) (t0 + g) * yts + ybase + r] = acc[g]; y[(long) (t0 + g) * yts + ybase + r + 1] = acc1[g]; }
}

// As q8p for NR neighbouring rows per work item (rows / NR, group of G2 tokens): an activation
// is loaded once for NR rows.  The loads of the activations are what bounds these products
// (leaving them out made the kernel 45% faster, leaving the dot products out did nothing).
// The sums are formed as in q8p, so the results are the same.
// The same product with Intel's sub-group matrix multiply-accumulate (the XMX/DPAS instruction of
// Arrow Lake's Xe-LPG+; cl_intel_subgroup_matrix_multiply_accumulate, sub-groups of 8 on this device).
// A sub-group is the 8 rows of a weight group (a lane a row); a work item handles 8 * XNA tokens.  One
// call is 8 tokens x 8 rows x a block of 32: a = the 8 tokens (components), 4 bytes a lane; b = the
// lane's row, 32 bytes.  The sums and their order are those of q8pn.  Work item (row, token group).
#ifdef XNA
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
__attribute__((intel_reqd_sub_group_size(8))) __attribute__((reqd_work_group_size(8, 1, 1)))
__kernel void q8x(__global const int *w, __global const int *aq, __global const float *ad,
                  __global float *y, int ybase, int yts, int n, int T, int rows, int rb, int tg) {
  int i1 = get_global_id(1), r = get_global_id(0) + (i1 / tg) * rb, t0 = (i1 % tg) * 8 * XNA, nb = n >> 5, nw = n >> 2, lane = r & 7;
  if ((r & ~7) >= rows) return;                                              // every lane of the sub-group takes the same path
  const __global int *grw = w + (long) (r >> 3) * (4 * nb + 2 * n), *wr = grw + 4 * nb + (long) lane * nw;
  long to[XNA][8];
  float8 acc[XNA];
  for (int i = 0; i < XNA; i++) { acc[i] = (float8) 0.0f; for (int g = 0; g < 8; g++) to[i][g] = (long) min(t0 + i * 8 + g, T - 1) * nw + lane; }
  for (int b = 0; b < nb; b++) {
    int8 bv = vload8(b, wr);
    float sw = vload_half(b * 8 + lane, (const __global half *) grw);
    for (int i = 0; i < XNA; i++) {
      int8 af = (int8) (aq[to[i][0] + b * 8], aq[to[i][1] + b * 8], aq[to[i][2] + b * 8], aq[to[i][3] + b * 8],
                        aq[to[i][4] + b * 8], aq[to[i][5] + b * 8], aq[to[i][6] + b * 8], aq[to[i][7] + b * 8]);
      float8 dv = vload8(0, ad + b * TS + t0 + i * 8);
      acc[i] += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(af, bv, (int8) 0)) * (sw * dv);
    }
  }
  if (r >= rows) return;
  for (int i = 0; i < XNA; i++) { float v[8]; vstore8(acc[i], 0, v);
    for (int g = 0; g < 8; g++) if (t0 + i * 8 + g < T) y[(long) (t0 + i * 8 + g) * yts + ybase + r] = v[g]; }
}
#endif

// q8x with every load and store one contiguous block for the sub-group (Q4G_XL: the weights of a group of
// 8 rows are stored [block][row] float scales, then [block][word][row] values, so a block's 8 x 8 words, a
// token's 32 bytes and the 8 results of a token are each one read or write).  Work item (row, token group).
#ifdef XNA
__attribute__((intel_reqd_sub_group_size(8))) __attribute__((reqd_work_group_size(8, 1, 1)))
__kernel void q8xb(__global const uint *w, __global const uint *aq, __global const float *ad,
                   __global float *y, int ybase, int yts, int n, int T, int rows, int rb, int tg) {
  int i1 = get_global_id(1), r = (get_global_id(0) + (i1 / tg) * rb) & ~7, t0 = (i1 % tg) * 8 * XNA, nb = n >> 5, nw = n >> 2;
  if (r >= rows) return;
  const __global uint *grw = w + (long) (r >> 3) * (nb * 72), *wq = grw + nb * 8;
  float8 acc[XNA];
  for (int i = 0; i < XNA; i++) acc[i] = (float8) 0.0f;
  for (int b = 0; b < nb; b++) {
    int8 bv = as_int8(intel_sub_group_block_read8(wq + b * 64));
    float sw = as_float(intel_sub_group_block_read(grw + b * 8));
    for (int i = 0; i < XNA; i++) {
      int tb = t0 + i * 8;
      int8 af;
#define XLD(g, c) af.c = (int) intel_sub_group_block_read(aq + (long) min(tb + g, T - 1) * nw + b * 8);
      XLD(0, s0) XLD(1, s1) XLD(2, s2) XLD(3, s3) XLD(4, s4) XLD(5, s5) XLD(6, s6) XLD(7, s7)
      float8 dv = vload8(0, ad + b * TS + tb);
      acc[i] += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(af, bv, (int8) 0)) * (sw * dv);
    }
  }
  // (no block writes: they gave rare wrong results, see kqx)
  int lane = get_sub_group_local_id();
  if (r + lane < rows) for (int i = 0; i < XNA; i++) { float v[8]; vstore8(acc[i], 0, v);
    for (int g = 0; g < 8; g++) if (t0 + i * 8 + g < T) y[(long) (t0 + i * 8 + g) * yts + ybase + r + lane] = v[g]; }
}
#endif

#ifndef NR
#define NR 4
#endif
__kernel void q8pn(__global const int *w, __global const int *aq, __global const float *ad,
                   __global float *y, int ybase, int yts, int n, int T, int rows, int rb, int tg) {
  int i1 = get_global_id(1), r = (get_global_id(0) + (i1 / tg) * rb) * NR, t0 = (i1 % tg) * G2, nb = n >> 5, nw = n >> 2, rl = (2 * nb + n) >> 2;
  if (r >= rows) return;
  long ro[NR];
  int tt[G2];
  float acc[NR][G2];
  const __global int *grw = w + (long) (r >> 3) * (4 * nb + 2 * n);          // rows past the last are rows of zeros in the group
  for (int i = 0; i < NR; i++) ro[i] = 4 * nb + (long) ((r & 7) + i) * nw;
  for (int g = 0; g < G2; g++) { tt[g] = min(t0 + g, T - 1); for (int i = 0; i < NR; i++) acc[i][g] = 0.0f; }
  for (int b = 0; b < nb; b++) {
    int8 x[NR];
    float sw[NR];
    for (int i = 0; i < NR; i++) x[i] = vload8(b, grw + ro[i]);
#ifdef ABLSW                                     // development: the scales' loads left out (wrong results)
    for (int i = 0; i < NR; i++) sw[i] = 0.01f * (float) (i + 1);
#elif NR == 8
    vstore8(vload_half8(b, (const __global half *) grw), 0, sw);
#else
    for (int i = 0; i < NR; i++) sw[i] = vload_half(b * 8 + (r & 7) + i, (const __global half *) grw);
#endif
#if ADT && G2 == 8
    float dav[8]; vstore8(vload8(0, ad + b * TS + t0), 0, dav);
#endif
    for (int g = 0; g < G2; g++) {
      int8 a = vload8(b, aq + (long) tt[g] * nw);
#if ADT && G2 == 8
      float da = dav[g];
#else
      float da = ad[ADI(tt[g], b, nb)];
#endif
      for (int i = 0; i < NR; i++) acc[i][g] += (float) D8(x[i], a) * (sw[i] * da);
    }
  }
#if !defined(NOVST) && NR == 8
  if (r + NR <= rows) { for (int g = 0; g < G2; g++) if (t0 + g < T)
      vstore8((float8) (acc[0][g], acc[1][g], acc[2][g], acc[3][g], acc[4][g], acc[5][g], acc[6][g], acc[7][g]), 0, y + (long) (t0 + g) * yts + ybase + r);
    return; }
#endif
  for (int i = 0; i < NR; i++) if (r + i < rows) for (int g = 0; g < G2; g++) if (t0 + g < T) y[(long) (t0 + g) * yts + ybase + r + i] = acc[i][g];
}

// Float rows times float vectors.  Work item (row, group of FG tokens).
#ifndef FG
#define FG 4
#endif
__kernel void f32p(__global const float *w, __global const float *x, int xbase, int xts,
                   __global float *y, int ybase, int yts, int n, int T, int rows) {
  int r = get_global_id(0), t0 = get_global_id(1) * FG;
  const __global float *row = w + (long) r * n;
  float16 acc[FG];
  int tt[FG];
  for (int g = 0; g < FG; g++) { tt[g] = min(t0 + g, T - 1); acc[g] = (float16) 0.0f; }
  for (int i = 0; i < (n >> 4); i++) {
    float16 wv = vload16(i, row);
    for (int g = 0; g < FG; g++) acc[g] += wv * vload16(i, x + (long) tt[g] * xts + xbase);
  }
  for (int g = 0; g < FG; g++) if (t0 + g < T) y[(long) (t0 + g) * yts + ybase + r] = sum16(acc[g]);
}

// As f32p for 8 tokens per work item and accumulators of 8 floats: a row of weights is read
// once for twice as many tokens.  f32h reads the weights as halves (the host checks that
// the BF16 values survive the conversion).
#define F8BODY(LOADW) \
  float8 acc[8]; int tt[8]; \
  for (int g = 0; g < 8; g++) { tt[g] = min(t0 + g, T - 1); acc[g] = (float8) 0.0f; } \
  for (int i = 0; i < (n >> 3); i++) { \
    float8 wv = LOADW; \
    for (int g = 0; g < 8; g++) acc[g] += wv * vload8(i, x + (long) tt[g] * xts + xbase); \
  } \
  for (int g = 0; g < 8; g++) if (t0 + g < T) { float4 b = acc[g].lo + acc[g].hi; float2 c = b.lo + b.hi; y[(long) (t0 + g) * yts + ybase + r] = c.x + c.y; }
__kernel void f32w(__global const float *w, __global const float *x, int xbase, int xts,
                   __global float *y, int ybase, int yts, int n, int T, int rows, int rb, int tg) {
  ROWTOK(8)
  const __global float *row = w + (long) r * n;
  F8BODY(vload8(i, row))
}
__kernel void f32h(__global const half *w, __global const float *x, int xbase, int xts,
                   __global float *y, int ybase, int yts, int n, int T, int rows, int rb, int tg) {
  ROWTOK(8)
  const __global half *row = w + (long) r * n;
  F8BODY(vload_half8(i, row))
}

__kernel void f32x(__global const float *w, __global const float *x, int xbase, int xts,
                   __global float *y, int ybase, int yts, int n, int T, int rows, int rb, int tg) {
  ROWTOK(16)
  const __global float *row = w + (long) r * n;
  float4 acc[16]; int tt[16];
  for (int g = 0; g < 16; g++) { tt[g] = min(t0 + g, T - 1); acc[g] = (float4) 0.0f; }
  for (int i = 0; i < (n >> 2); i++) {
    float4 wv = vload4(i, row);
    for (int g = 0; g < 16; g++) acc[g] += wv * vload4(i, x + (long) tt[g] * xts + xbase);
  }
  for (int g = 0; g < 16; g++) if (t0 + g < T) { float2 c = acc[g].lo + acc[g].hi; y[(long) (t0 + g) * yts + ybase + r] = c.x + c.y; }
}

// As f32w for NRF neighbouring rows per work item (rows / NRF, group of 8 tokens): a chunk of
// a token's vector is loaded once for NRF rows.  Every sum is formed as in f32w.
#ifndef NRF
#define NRF 2
#endif
__kernel void f32n(__global const float *w, __global const float *x, int xbase, int xts,
                   __global float *y, int ybase, int yts, int n, int T, int rows, int rb, int tg) {
  int i1 = get_global_id(1), r = (get_global_id(0) + (i1 / tg) * rb) * NRF, t0 = (i1 % tg) * 8;
  if (r >= rows) return;
  long ro[NRF];
  int tt[8];
  float8 acc[NRF][8];
  for (int i = 0; i < NRF; i++) ro[i] = (long) min(r + i, rows - 1) * n;
  for (int g = 0; g < 8; g++) { tt[g] = min(t0 + g, T - 1); for (int i = 0; i < NRF; i++) acc[i][g] = (float8) 0.0f; }
  for (int c = 0; c < (n >> 3); c++) {
    float8 wv[NRF];
    for (int i = 0; i < NRF; i++) wv[i] = vload8(c, w + ro[i]);
    for (int g = 0; g < 8; g++) {
      float8 xv = vload8(c, x + (long) tt[g] * xts + xbase);
      for (int i = 0; i < NRF; i++) acc[i][g] += wv[i] * xv;
    }
  }
  for (int i = 0; i < NRF; i++) if (r + i < rows) for (int g = 0; g < 8; g++) if (t0 + g < T) {
    float4 b = acc[i][g].lo + acc[i][g].hi; float2 c2 = b.lo + b.hi; y[(long) (t0 + g) * yts + ybase + r + i] = c2.x + c2.y; }
}

// Rows of one expert of a Q4_K (BS 144) or Q5_K (BS 176, -DFIVE) stack times the Q8_K
// activations of a group of up to GE tokens that chose it.  grp, per group: expert, count,
// first output slot, GE token indices.  The loops over the tokens of a group run to its count:
// neighbouring work items (rows) are in the same group, so they stay in step.  byslot: the activations are indexed by slot (the
// down projection reads what the pair's own gate and up produced), else by token.
#ifdef FIVE
#define BS 176
#else
#define BS 144
#endif
// kq with Intel's sub-group matrix multiply-accumulate (XMX): a sub-group is 8 rows of the expert (a lane a
// row), one call is the group's 4 tokens x 8 rows x a sub-block of 32.  The weights are stored for it
// (w_kx in q4g.c): per group of 8 rows and block of 256, words [word][row] in the order of the files block (d and dmin, the three
// words of scale codes, (FIVE: the 8 words of fifth bits,) the 32 words of nibbles.  The sums
// are those of kq.  Work item (row, group).  GE must be 4.
#if defined(XE) && (GE == 4 || GE == 8)   // built in programs of their own (-DXE): in the main program these kernels made the others slower
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#if GE == 8
#define XIT int8
#define XVST vstore8
#define XEACH(M) M(0, s0) M(1, s1) M(2, s2) M(3, s3) M(4, s4) M(5, s5) M(6, s6) M(7, s7)
#else
#define XIT int4
#define XVST vstore4
#define XEACH(M) M(0, s0) M(1, s1) M(2, s2) M(3, s3)
#endif
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#ifdef FIVE
#define XW 44
#else
#define XW 36
#endif
__attribute__((intel_reqd_sub_group_size(8))) __attribute__((reqd_work_group_size(8, 1, 1)))
__kernel void kqx(__global const uint *w, __global const uint *aq, __global const float *ad, __global const short *bs,
                  __global const int *grp, __global float *y, int n, int rows, int byslot) {
  int r = get_global_id(0) & ~7;
  const __global int *gp = grp + get_global_id(1) * (GE + 3);
  int e = gp[0], cnt = gp[1], slot = gp[2], nk = n >> 8, nw = n >> 2;
  if (cnt == 0) return;
  const __global uint *p = w + ((ulong) e * (ulong) (rows >> 3) + (ulong) (r >> 3)) * (ulong) (nk * XW * 8);
  int tk[GE];
  float acc[GE];
  for (int g = 0; g < GE; g++) { tk[g] = byslot ? slot + min(g, cnt - 1) : gp[3 + g]; acc[g] = 0.0f; }
  for (int blk = 0; blk < nk; blk++, p += XW * 8) {
    uint4 h = intel_sub_group_block_read4(p);
    float d = (float) as_half((ushort) (h.s0 & 0xFFFFU)), dmin = (float) as_half((ushort) (h.s0 >> 16));
    uchar4 qa = as_uchar4(h.s1), qb = as_uchar4(h.s2), qc = as_uchar4(h.s3);
    int4 scl = convert_int4(qa & (uchar) 63), mnl = convert_int4(qb & (uchar) 63);
    int4 sch = convert_int4(qc & (uchar) 15) | (convert_int4(qa >> (uchar) 6) << 4), mnh = convert_int4(qc >> (uchar) 4) | (convert_int4(qb >> (uchar) 6) << 4);
    int sc[8] = { scl.s0, scl.s1, scl.s2, scl.s3, sch.s0, sch.s1, sch.s2, sch.s3 };
#ifdef FIVE
    uint8 hv = intel_sub_group_block_read8(p + 32);
    const __global uint *qs = p + 96;
#else
    const __global uint *qs = p + 32;
#endif
    XIT si = (XIT) 0;
    for (int j = 0; j < 4; j++) {
      uint8 qv = intel_sub_group_block_read8(qs + j * 64);
      uint8 lo = qv & 0x0F0F0F0FU, hi = (qv >> 4) & 0x0F0F0F0FU;
#ifdef FIVE
      lo |= ((hv >> (uint) (2 * j)) & 0x01010101U) << 4; hi |= ((hv >> (uint) (2 * j + 1)) & 0x01010101U) << 4;
#endif
      XIT a0, a1;
#define XA(g, c) { const __global uint *a = aq + (long) tk[g] * nw + blk * 64 + 16 * j; a0.c = (int) intel_sub_group_block_read(a); a1.c = (int) intel_sub_group_block_read(a + 8); }
      XEACH(XA)
      si += sc[2 * j] * intel_sub_group_i8_u8_matrix_mad_k32(a0, lo, (XIT) 0) + sc[2 * j + 1] * intel_sub_group_i8_u8_matrix_mad_k32(a1, hi, (XIT) 0);
    }
    int sv[GE]; XVST(si, 0, sv);
    for (int g = 0; g < GE; g++) {
      short16 b = vload16(0, bs + (long) tk[g] * (n >> 4) + blk * 16);
      int8 b2 = convert_int8(b.even) + convert_int8(b.odd);             // sums per 32
      int4 m = mnl * b2.lo + mnh * b2.hi;
      acc[g] += ad[(long) tk[g] * nk + blk] * (d * (float) sv[g] - dmin * (float) (m.s0 + m.s1 + m.s2 + m.s3));
    }
  }
  // plain stores a lane: with intel_sub_group_block_write here 3 of 100 passes gave a wrong result (2026-12-12), with these none of 100
  { int ln = get_sub_group_local_id(); for (int g = 0; g < cnt; g++) y[(long) (slot + g) * rows + r + ln] = acc[g]; }
}
#endif

__kernel void kq(__global const int *w, __global const int *aq, __global const float *ad, __global const short *bs,
                 __global const int *grp, __global float *y, int n, int rows, int byslot) {
  int r = get_global_id(0);
  const __global int *gp = grp + get_global_id(1) * (GE + 3);
  int e = gp[0], cnt = gp[1], slot = gp[2], nk = n >> 8, nw = n >> 2;
  if (cnt == 0) return;
  const __global int *p = w + ((ulong) e * (ulong) rows + (ulong) r) * (ulong) (nk * (BS / 4));
  int tk[GE];
  float acc[GE];
  for (int g = 0; g < GE; g++) { tk[g] = byslot ? slot + min(g, cnt - 1) : gp[3 + g]; acc[g] = 0.0f; }
  for (int blk = 0; blk < nk; blk++, p += BS / 4) {
    float d = vload_half(0, (const __global half *) p), dmin = vload_half(1, (const __global half *) p);
    uchar4 qa = as_uchar4(p[1]), qb = as_uchar4(p[2]), qc = as_uchar4(p[3]);
    int4 scl = convert_int4(qa & (uchar) 63), mnl = convert_int4(qb & (uchar) 63);
    int4 sch = convert_int4(qc & (uchar) 15) | (convert_int4(qa >> (uchar) 6) << 4), mnh = convert_int4(qc >> (uchar) 4) | (convert_int4(qb >> (uchar) 6) << 4);
    int sc[8] = { scl.s0, scl.s1, scl.s2, scl.s3, sch.s0, sch.s1, sch.s2, sch.s3 };
#ifdef FIVE
    uint8 hv = as_uint8(vload8(0, p + 4));
    const __global int *qs = p + 12;
#else
    const __global int *qs = p + 4;
#endif
    int si[GE];
    for (int g = 0; g < cnt; g++) si[g] = 0;
    for (int j = 0; j < 4; j++) {
      uint8 qv = as_uint8(vload8(j, qs));
      uint8 lo = qv & 0x0F0F0F0FU, hi = (qv >> 4) & 0x0F0F0F0FU;
#ifdef FIVE
      lo |= ((hv >> (uint) (2 * j)) & 0x01010101U) << 4; hi |= ((hv >> (uint) (2 * j + 1)) & 0x01010101U) << 4;
#endif
      for (int g = 0; g < cnt; g++) {
        const __global int *a = aq + (long) tk[g] * nw + blk * 64 + 16 * j;
        int8 a0 = vload8(0, a), a1 = vload8(1, a);
        si[g] += sc[2 * j] * DU8(lo, a0) + sc[2 * j + 1] * DU8(hi, a1);
      }
    }
    for (int g = 0; g < cnt; g++) {
      short16 b = vload16(0, bs + (long) tk[g] * (n >> 4) + blk * 16);
      int8 b2 = convert_int8(b.even) + convert_int8(b.odd);             // sums per 32
      int4 m = mnl * b2.lo + mnh * b2.hi;
      acc[g] += ad[(long) tk[g] * nk + blk] * (d * (float) si[g] - dmin * (float) (m.s0 + m.s1 + m.s2 + m.s3));
    }
  }
  for (int g = 0; g < cnt; g++) y[(long) (slot + g) * rows + r] = acc[g];
}

// As kq for NRE (2 or 4) neighbouring rows of the expert per work item (rows / NRE, group):
// the activations of a token are loaded once for NRE rows.  The rows are the components of
// the sums' vectors; every component is formed as in kq, so the results are the same.
#ifndef NRE
#define NRE 4
#endif
#if NRE == 4
#define EACH(M) M(0) M(1) M(2) M(3)
#define VEC(T, X) ((T) (X(0), X(1), X(2), X(3)))
#define RVI int4
#define RVF float4
#define RCV convert_float4
#define RST vstore4
#else
#define EACH(M) M(0) M(1)
#define VEC(T, X) ((T) (X(0), X(1)))
#define RVI int2
#define RVF float2
#define RCV convert_float2
#define RST vstore2
#endif
#ifdef FIVE
#define QSO 12
#define KQHV(i) uint8 hv##i = as_uint8(vload8(0, q##i + 4));
#define KQHJ(i) lo##i |= ((hv##i >> (uint) (2 * j)) & 0x01010101U) << 4; hi##i |= ((hv##i >> (uint) (2 * j + 1)) & 0x01010101U) << 4;
#else
#define QSO 4
#define KQHV(i)
#define KQHJ(i)
#endif
inline int isum4(int4 m) { return m.s0 + m.s1 + m.s2 + m.s3; }
#define KHDR(i) const __global int *q##i = p + ((long) i * nk + blk) * (BS / 4); \
    float d##i = vload_half(0, (const __global half *) q##i), dmin##i = vload_half(1, (const __global half *) q##i); \
    uchar4 qa##i = as_uchar4(q##i[1]), qb##i = as_uchar4(q##i[2]), qc##i = as_uchar4(q##i[3]); \
    int4 scl##i = convert_int4(qa##i & (uchar) 63), mnl##i = convert_int4(qb##i & (uchar) 63); \
    int4 sch##i = convert_int4(qc##i & (uchar) 15) | (convert_int4(qa##i >> (uchar) 6) << 4), mnh##i = convert_int4(qc##i >> (uchar) 4) | (convert_int4(qb##i >> (uchar) 6) << 4); \
    int sc##i[8] = { scl##i.s0, scl##i.s1, scl##i.s2, scl##i.s3, sch##i.s0, sch##i.s1, sch##i.s2, sch##i.s3 }; KQHV(i)
#define KDEC(i) uint8 qv##i = as_uint8(vload8(j, q##i + QSO)); uint8 lo##i = qv##i & 0x0F0F0F0FU, hi##i = (qv##i >> 4) & 0x0F0F0F0FU; KQHJ(i)
#define KSA(i) sc##i[2 * j]
#define KSB(i) sc##i[2 * j + 1]
#define KDA(i) DU8(lo##i, a0)
#define KDB(i) DU8(hi##i, a1)
#define KMM(i) isum4(mnl##i * b2.lo + mnh##i * b2.hi)
#define KDD(i) d##i
#define KDM(i) dmin##i
__kernel void kqn(__global const int *w, __global const int *aq, __global const float *ad, __global const short *bs,
                  __global const int *grp, __global float *y, int n, int rows, int byslot) {
  int r = get_global_id(0) * NRE;
  const __global int *gp = grp + get_global_id(1) * (GE + 3);
  int e = gp[0], cnt = gp[1], slot = gp[2], nk = n >> 8, nw = n >> 2;
  if (cnt == 0) return;
  const __global int *p = w + ((ulong) e * (ulong) rows + (ulong) r) * (ulong) (nk * (BS / 4));
  int tk[GE];
  RVF acc[GE];
  for (int g = 0; g < GE; g++) { tk[g] = byslot ? slot + min(g, cnt - 1) : gp[3 + g]; acc[g] = (RVF) 0.0f; }
  for (int blk = 0; blk < nk; blk++) {
    EACH(KHDR)
    RVI si[GE];
    for (int g = 0; g < cnt; g++) si[g] = (RVI) 0;
    for (int j = 0; j < 4; j++) {
      EACH(KDEC)
      RVI sa = VEC(RVI, KSA), sb = VEC(RVI, KSB);
      for (int g = 0; g < cnt; g++) {
        const __global int *a = aq + (long) tk[g] * nw + blk * 64 + 16 * j;
        int8 a0 = vload8(0, a), a1 = vload8(1, a);
        si[g] += sa * VEC(RVI, KDA) + sb * VEC(RVI, KDB);
      }
    }
    RVF dv = VEC(RVF, KDD), dm = VEC(RVF, KDM);
    for (int g = 0; g < cnt; g++) {
      short16 b = vload16(0, bs + (long) tk[g] * (n >> 4) + blk * 16);
      int8 b2 = convert_int8(b.even) + convert_int8(b.odd);
      acc[g] += ad[(long) tk[g] * nk + blk] * (dv * RCV(si[g]) - dm * RCV(VEC(RVI, KMM)));
    }
  }
  for (int g = 0; g < cnt; g++) RST(acc[g], 0, y + (long) (slot + g) * rows + r);
}

// Gate and up rows of one expert in one work item (the two stacks have the same format):
// the activations are loaded once for both.  As kq otherwise; byslot is not needed here.
__kernel void kq2(__global const int *w, __global const int *w2, __global const int *aq, __global const float *ad,
                  __global const short *bs, __global const int *grp, __global float *y, __global float *y2, int n, int rows) {
  int r = get_global_id(0);
  const __global int *gp = grp + get_global_id(1) * (GE + 3);
  int e = gp[0], cnt = gp[1], slot = gp[2], nk = n >> 8, nw = n >> 2;
  if (cnt == 0) return;
  ulong ro = ((ulong) e * (ulong) rows + (ulong) r) * (ulong) (nk * (BS / 4));
  const __global int *p = w + ro, *p2 = w2 + ro;
  int tk[GE];
  float acc[GE], acc2[GE];
  for (int g = 0; g < GE; g++) { tk[g] = gp[3 + g]; acc[g] = 0.0f; acc2[g] = 0.0f; }
  for (int blk = 0; blk < nk; blk++, p += BS / 4, p2 += BS / 4) {
    float d = vload_half(0, (const __global half *) p), dmin = vload_half(1, (const __global half *) p);
    float d2 = vload_half(0, (const __global half *) p2), dmin2 = vload_half(1, (const __global half *) p2);
    uchar4 qa = as_uchar4(p[1]), qb = as_uchar4(p[2]), qc = as_uchar4(p[3]);
    int4 scl = convert_int4(qa & (uchar) 63), mnl = convert_int4(qb & (uchar) 63);
    int4 sch = convert_int4(qc & (uchar) 15) | (convert_int4(qa >> (uchar) 6) << 4), mnh = convert_int4(qc >> (uchar) 4) | (convert_int4(qb >> (uchar) 6) << 4);
    int sc[8] = { scl.s0, scl.s1, scl.s2, scl.s3, sch.s0, sch.s1, sch.s2, sch.s3 };
    qa = as_uchar4(p2[1]); qb = as_uchar4(p2[2]); qc = as_uchar4(p2[3]);
    int4 scl2 = convert_int4(qa & (uchar) 63), mnl2 = convert_int4(qb & (uchar) 63);
    int4 sch2 = convert_int4(qc & (uchar) 15) | (convert_int4(qa >> (uchar) 6) << 4), mnh2 = convert_int4(qc >> (uchar) 4) | (convert_int4(qb >> (uchar) 6) << 4);
    int sc2[8] = { scl2.s0, scl2.s1, scl2.s2, scl2.s3, sch2.s0, sch2.s1, sch2.s2, sch2.s3 };
#ifdef FIVE
    uint8 hv = as_uint8(vload8(0, p + 4)), hv2 = as_uint8(vload8(0, p2 + 4));
    const __global int *qs = p + 12, *qs2 = p2 + 12;
#else
    const __global int *qs = p + 4, *qs2 = p2 + 4;
#endif
    int si[GE], si2[GE];
    for (int g = 0; g < cnt; g++) { si[g] = 0; si2[g] = 0; }
    for (int j = 0; j < 4; j++) {
#if EABL == 3
      uint8 qv = (uint8) (uint) (r + j + blk), qv2 = (uint8) (uint) (r * 3 + j);
#else
      uint8 qv = as_uint8(vload8(j, qs)), qv2 = as_uint8(vload8(j, qs2));
#endif
      uint8 lo = qv & 0x0F0F0F0FU, hi = (qv >> 4) & 0x0F0F0F0FU, lo2 = qv2 & 0x0F0F0F0FU, hi2 = (qv2 >> 4) & 0x0F0F0F0FU;
#ifdef FIVE
      lo |= ((hv >> (uint) (2 * j)) & 0x01010101U) << 4; hi |= ((hv >> (uint) (2 * j + 1)) & 0x01010101U) << 4;
      lo2 |= ((hv2 >> (uint) (2 * j)) & 0x01010101U) << 4; hi2 |= ((hv2 >> (uint) (2 * j + 1)) & 0x01010101U) << 4;
#endif
      for (int g = 0; g < cnt; g++) {
#ifndef EABL
#define EABL 0
#endif
#if EABL == 1                                    // development: parts left out to see what they cost (wrong results)
        int8 a0 = as_int8(lo) + g, a1 = as_int8(hi2) + g;
#else
        const __global int *a = aq + (long) tk[g] * nw + blk * 64 + 16 * j;
        int8 a0 = vload8(0, a), a1 = vload8(1, a);
#endif
#if EABL == 2
        si[g] += sc[2 * j] * (a0.s0 + a0.s7 + (int) lo.s3) + sc[2 * j + 1] * (a1.s1 + (int) hi.s2);
        si2[g] += sc2[2 * j] * (a0.s2 + a0.s5 + (int) lo2.s1) + sc2[2 * j + 1] * (a1.s3 + (int) hi2.s6);
#else
        si[g] += sc[2 * j] * DU8(lo, a0) + sc[2 * j + 1] * DU8(hi, a1);
        si2[g] += sc2[2 * j] * DU8(lo2, a0) + sc2[2 * j + 1] * DU8(hi2, a1);
#endif
      }
    }
    for (int g = 0; g < cnt; g++) {
#ifdef NOMIN
      int4 m = (int4) 0, m2 = (int4) 0;
#else
      short16 b = vload16(0, bs + (long) tk[g] * (n >> 4) + blk * 16);
      int8 b2 = convert_int8(b.even) + convert_int8(b.odd);
      int4 m = mnl * b2.lo + mnh * b2.hi, m2 = mnl2 * b2.lo + mnh2 * b2.hi;
#endif
      float sa = ad[(long) tk[g] * nk + blk];
      acc[g] += sa * (d * (float) si[g] - dmin * (float) (m.s0 + m.s1 + m.s2 + m.s3));
      acc2[g] += sa * (d2 * (float) si2[g] - dmin2 * (float) (m2.s0 + m2.s1 + m2.s2 + m2.s3));
    }
  }
  for (int g = 0; g < cnt; g++) { y[(long) (slot + g) * rows + r] = acc[g]; y2[(long) (slot + g) * rows + r] = acc2[g]; }
}

// Output layer: a row of Q6_K (blocks of 210 bytes: 128 low nibbles, 64 bytes of high bit
// pairs, 16 int8 scales, half d) times the Q8_K activation of token t.  Work item (row).
#define DU16(x, a) (dot((x).s0123, (a).s0123) + dot((x).s4567, (a).s4567) + dot((x).s89ab, (a).s89ab) + dot((x).scdef, (a).scdef))
__kernel void q6k(__global const uchar *w, __global const char *aq, __global const float *ad, __global const short *bs,
                  __global float *y, int n, int t) {
  int v = get_global_id(0), nk = n >> 8;
  const __global uchar *p = w + (ulong) v * (ulong) (nk * 210);
  float acc = 0.0f;
  for (int blk = 0; blk < nk; blk++, p += 210) {
    const __global uchar *ql = p, *qh = p + 128;
    char16 sc = vload16(0, (const __global char *) (p + 192));
    int scv[16];
    vstore16(convert_int16(sc), 0, scv);
    float d = vload_half(0, (const __global half *) (p + 208));
    const __global char *a = aq + (long) t * n + blk * 256;
    int sumi = 0;
    for (int ip = 0; ip < 2; ip++, ql += 64, qh += 32, a += 128)
      for (int l = 0; l < 2; l++) {
        uchar16 L0 = vload16(l, ql), L1 = vload16(l, ql + 32), H = vload16(l, qh);
        uchar16 q1 = (L0 & (uchar) 15) | ((H & (uchar) 3) << (uchar) 4), q2 = (L1 & (uchar) 15) | (((H >> (uchar) 2) & (uchar) 3) << (uchar) 4);
        uchar16 q3 = (L0 >> (uchar) 4) | (((H >> (uchar) 4) & (uchar) 3) << (uchar) 4), q4 = (L1 >> (uchar) 4) | ((H >> (uchar) 6) << (uchar) 4);
        int is = ip * 8 + l;
        sumi += scv[is] * DU16(q1, vload16(l, a)) + scv[is + 2] * DU16(q2, vload16(l, a + 32))
              + scv[is + 4] * DU16(q3, vload16(l, a + 64)) + scv[is + 6] * DU16(q4, vload16(l, a + 96));
      }
    short16 b = vload16(0, bs + (long) t * (n >> 4) + blk * 16);
    sumi -= 32 * isum16(convert_int16(sc) * convert_int16(b));
    acc += d * ad[(long) t * nk + blk] * (float) sumi;
  }
  y[v] = acc;
}

// The output layer for every position of a pass (generation with drafts): rows in blocks as in
// the dense products, 8 tokens a work item, the same sums as q6k.  y[t*nv + row].
__kernel void q6kh(__global const uchar *w, __global const char *aq, __global const float *ad, __global const short *bs,
                   __global float *y, int n, int T, int rows, int rb, int tg) {
  ROWTOK(8)
  int nk = n >> 8;
  const __global uchar *p = w + (ulong) r * (ulong) (nk * 210);
  float acc[8];
  int tt[8];
  int ng = min(8, T - t0);                 // the tokens of this group that exist
  for (int g = 0; g < 8; g++) { acc[g] = 0.0f; tt[g] = min(t0 + g, T - 1); }
  for (int blk = 0; blk < nk; blk++, p += 210) {
    const __global uchar *ql = p, *qh = p + 128;
    char16 sc = vload16(0, (const __global char *) (p + 192));
    int scv[16];
    vstore16(convert_int16(sc), 0, scv);
    float d = vload_half(0, (const __global half *) (p + 208));
    int sumi[8];
    for (int g = 0; g < 8; g++) sumi[g] = 0;
    for (int ip = 0; ip < 2; ip++, ql += 64, qh += 32)
      for (int l = 0; l < 2; l++) {
        uchar16 L0 = vload16(l, ql), L1 = vload16(l, ql + 32), H = vload16(l, qh);
        uchar16 q1 = (L0 & (uchar) 15) | ((H & (uchar) 3) << (uchar) 4), q2 = (L1 & (uchar) 15) | (((H >> (uchar) 2) & (uchar) 3) << (uchar) 4);
        uchar16 q3 = (L0 >> (uchar) 4) | (((H >> (uchar) 4) & (uchar) 3) << (uchar) 4), q4 = (L1 >> (uchar) 4) | ((H >> (uchar) 6) << (uchar) 4);
        int is = ip * 8 + l;
        for (int g = 0; g < ng; g++) {
          const __global char *a = aq + (long) tt[g] * n + blk * 256 + ip * 128;
          sumi[g] += scv[is] * DU16(q1, vload16(l, a)) + scv[is + 2] * DU16(q2, vload16(l, a + 32))
                   + scv[is + 4] * DU16(q3, vload16(l, a + 64)) + scv[is + 6] * DU16(q4, vload16(l, a + 96));
        }
      }
    for (int g = 0; g < ng; g++) {
      short16 b = vload16(0, bs + (long) tt[g] * (n >> 4) + blk * 16);
      int si = sumi[g] - 32 * isum16(convert_int16(sc) * convert_int16(b));
      acc[g] += d * ad[(long) tt[g] * nk + blk] * (float) si;
    }
  }
  for (int g = 0; g < ng; g++) y[(long) (t0 + g) * rows + r] = acc[g];
}
// The largest of each 256th of a token's logits and where it is (the first of equals).  Work item (part, token).
__kernel void amaxc(__global const float *y, __global float *mv, __global int *mi, int nv) {
  int c = get_global_id(0), t = get_global_id(1), len = nv / 256, lo = c * len, bi = lo;
  const __global float *z = y + (long) t * nv;
  float m = z[lo];
  for (int i = lo + 1; i < lo + len; i++) if (z[i] > m) { m = z[i]; bi = i; }
  mv[t * 256 + c] = m; mi[t * 256 + c] = bi;
}

// ---- norms and the mixer (section 3) -------------------------------------------------------

// rmsnorm of group g of token t: n values at src[t*sts + sbase + g*sgs], times mul, times
// gamma at gam[g*ggs] when usegam.  Work item (group, token).  In place is allowed.
__kernel void rmsn(__global const float *src, int sbase, int sts, int sgs, __global float *dst, int dbase, int dts, int dgs,
                   __global const float *gam, int ggs, int usegam, int n, float eps, float mul) {
  int g = get_global_id(0), t = get_global_id(1);
  const __global float *s = src + (long) t * sts + sbase + g * sgs;
  __global float *o = dst + (long) t * dts + dbase + g * dgs;
  float16 acc = (float16) 0.0f;
  for (int i = 0; i < (n >> 4); i++) { float16 v = vload16(i, s); acc += v * v; }
  float rs = mul / sqrt(sum16(acc) / (float) n + eps);
  for (int i = 0; i < (n >> 4); i++) {
    float16 v = vload16(i, s) * rs;
    if (usegam) v *= vload16(i, gam + g * ggs);
    vstore16(v, i, o);
  }
}

// 3.1 step 5: mixed[d] = 0.25 * sum over the streams of xn * sigmoid(gate).  Work item (d / 16, token).
__kernel void hc_mix(__global const float *xn, __global const float *gate, __global float *mixed) {
  int i = get_global_id(0), t = get_global_id(1);
  float16 acc = (float16) 0.0f;
  for (int s = 0; s < 4; s++) acc += vload16(i, xn + (long) t * 8192 + s * 2048) * sgm16(vload16(i, gate + (long) t * 8192 + s * 2048));
  vstore16(0.25f * acc, i, mixed + (long) t * 2048);
}

// The mixer without the normed streams as a buffer of their own: rss finds the factor of
// every stream, q80n quantizes R * factor * gamma, hc_mix2 forms the gated mean from R.
__kernel void rss(__global const float *R, __global float *rs) {          // work item (stream, token)
  int g = get_global_id(0), t = get_global_id(1);
  const __global float *s = R + (long) t * 8192 + g * 2048;
  float16 acc = (float16) 0.0f;
  for (int i = 0; i < 128; i++) { float16 v = vload16(i, s); acc += v * v; }
  rs[t * 4 + g] = 1.0f / sqrt(sum16(acc) / 2048.0f + EPS);
}
__kernel void q80n(__global const float *R, __global const float *gam, __global const float *rs,
                   __global char *aq, __global float *ad) {                 // work item (block of 32, token)
  int b = get_global_id(0), t = get_global_id(1);
  const __global float *s = R + (long) t * 8192 + 32 * b, *gm = gam + 32 * b;
  float r = rs[t * 4 + (b >> 6)];
  float16 v0 = vload16(0, s) * r * vload16(0, gm), v1 = vload16(1, s) * r * vload16(1, gm);
  float mx = max16(fmax(fabs(v0), fabs(v1)));
  float id = mx == 0.0f ? 0.0f : 127.0f / mx;
  __global char *q = aq + (long) t * 8192 + 32 * b;
  vstore16(convert_char16_sat(convert_int16_rte(v0 * id)), 0, q);
  vstore16(convert_char16_sat(convert_int16_rte(v1 * id)), 1, q);
  ad[ADI(t, b, 256)] = mx / 127.0f;
}
__kernel void hc_mix2(__global const float *R, __global const float *gam, __global const float *rs,
                      __global const float *gate, __global float *mixed) {  // work item (d / 16, token)
  int i = get_global_id(0), t = get_global_id(1);
  float16 acc = (float16) 0.0f;
  for (int s = 0; s < 4; s++)
    acc += vload16(i, R + (long) t * 8192 + s * 2048) * rs[t * 4 + s] * vload16(i, gam + s * 2048) * sgm16(vload16(i, gate + (long) t * 8192 + s * 2048));
  vstore16(0.25f * acc, i, mixed + (long) t * 2048);
}

// 3.2: R[d, s] += b[d] * 2 * sigmoid(inject[s]); inject = li[256 + s] (already times 0.25:
// the product stored the raw sums, so the factor is applied here).  Work item (d / 16, token).
__kernel void hc_comb(__global float *R, __global const float *b, __global const float *li) {
  int i = get_global_id(0), t = get_global_id(1);
  float16 bv = vload16(i, b + (long) t * 2048);
  for (int s = 0; s < 4; s++) {
    float w = 2.0f * sgm(0.25f * li[(long) t * 260 + 256 + s]);
    __global float *r = R + (long) t * 8192 + s * 2048;
    vstore16(vload16(i, r) + bv * w, i, r);
  }
}

// ---- causal convolutions (5 step 3, 7.3 step 6) --------------------------------------------

// Depthwise, kernel 4, dilation dil, over the tokens of the batch and the window of the
// ncols = 3 * dil columns before it (win[col][8192], oldest first).  w[k][8192].
// mode 0: dst[t][c] = silu(conv).  mode 1: dst[t][c] += add[t][c] + silu(conv).
// Work item (channel / 16, token).
__kernel void conv4(__global const float *win, int ncols, int dil, __global const float *src, int sts,
                    __global const float *w, __global float *dst, int dts, __global const float *add, int mode) {
  int i = get_global_id(0), t = get_global_id(1);
  float16 acc = (float16) 0.0f;
  for (int k = 0; k < 4; k++) {
    int tp = t - dil * (3 - k);
    float16 x = tp >= 0 ? vload16(i, src + (long) tp * sts) : vload16(i, win + (long) (ncols + tp) * 8192);
    acc += vload16(i, w + k * 8192) * x;
  }
  acc = silu16(acc);
  __global float *o = dst + (long) t * dts;
  if (mode) acc += vload16(i, o) + vload16(i, add + (long) t * 8192);
  vstore16(acc, i, o);
}

// The window after the batch: the last ncols columns of [window | the batch].  Work item (channel / 16).
__kernel void win_upd(__global float *win, int ncols, __global const float *src, int sts, int T) {
  int i = get_global_id(0);
  for (int k = 0; k < ncols; k++) {
    int tp = T - ncols + k;
    float16 v = tp >= 0 ? vload16(i, src + (long) tp * sts) : vload16(i, win + (long) (k + T) * 8192);
    vstore16(v, i, win + (long) k * 8192);
  }
}

#ifdef USEMAD
#define MAD(a, b, c) mad(a, b, c)
#else
#define MAD(a, b, c) ((a) * (b) + (c))
#endif
// ---- linear attention: the gated delta rule (5 step 7) -------------------------------------

// Column j of the state of value head hv (128 numbers, S[.][j]) goes through the T tokens of
// the batch in order; columns do not depend on each other.  Work item (j, hv).
// st[(hv*128 + j)*128 + i] = S[i][j].  qk[t][4096]: q heads, then k heads (L2-normalized).
// cv[t][8192]: v at 4096 + 128*hv.  ba[t][64].  out[t][4096].
// The column is read from and written to memory in every step: kept in the work item's
// registers (128 floats per item) the kernel took 135 ms per 128-token pass instead of 85.
__kernel void delta(__global float *st, __global const float *ba, __global const float *dtb, __global const float *ssa,
                    __global const float *qk, __global const float *cv, __global float *out, int T) {
  int j = get_global_id(0), hv = get_global_id(1), hk = hv & 15;
  __global float *sp = st + ((long) hv * 128 + j) * 128;
  float db = dtb[hv], a = ssa[hv];
  for (int t = 0; t < T; t++) {
    float beta = sgm(ba[t * 64 + hv]), x = ba[t * 64 + 32 + hv] + db;
    float dec = exp((x > 20.0f ? x : log1p(exp(x))) * a);
    const __global float *q = qk + (long) t * 4096 + hk * 128, *k = q + 2048;
    float16 acc = (float16) 0.0f;
    for (int m = 0; m < 8; m++) acc += vload16(m, sp) * vload16(m, k);
    float dl = (cv[(long) t * 8192 + 4096 + hv * 128 + j] - dec * sum16(acc)) * beta;
    acc = (float16) 0.0f;
    for (int m = 0; m < 8; m++) { float16 r = vload16(m, sp) * dec + vload16(m, k) * dl; vstore16(r, m, sp); acc += r * vload16(m, q); }
    out[(long) t * 4096 + hv * 128 + j] = sum16(acc) * 0.08838834764831845f;
  }
}

// The same in two kernels: dprep turns ba[t][hv] into beta and ba[t][32 + hv] into the decay
// (once a token and head instead of once a token and column); delta_p reads them, and forms
// its sums with fused multiply-adds.  Work item of dprep (hv, t).
__kernel void dprep(__global float *ba, __global const float *dtb, __global const float *ssa) {
  int hv = get_global_id(0), t = get_global_id(1);
  float x = ba[t * 64 + 32 + hv] + dtb[hv];
  ba[t * 64 + hv] = sgm(ba[t * 64 + hv]);
  ba[t * 64 + 32 + hv] = exp((x > 20.0f ? x : log1p(exp(x))) * ssa[hv]);
}
__kernel void delta_p(__global float *st, __global const float *ba, __global const float *qk, __global const float *cv,
                      __global float *out, int T) {
  int j = get_global_id(0), hv = get_global_id(1), hk = hv & 15;
  __global float *sp = st + ((long) hv * 128 + j) * 128;
  for (int t = 0; t < T; t++) {
    float beta = ba[t * 64 + hv], dec = ba[t * 64 + 32 + hv];
    const __global float *q = qk + (long) t * 4096 + hk * 128, *k = q + 2048;
    float16 acc = (float16) 0.0f;
    for (int m = 0; m < 8; m++) acc = MAD(vload16(m, sp), vload16(m, k), acc);
    float dl = (cv[(long) t * 8192 + 4096 + hv * 128 + j] - dec * sum16(acc)) * beta;
    acc = (float16) 0.0f;
    for (int m = 0; m < 8; m++) { float16 kv = vload16(m, k), r = MAD(vload16(m, sp), (float16) dec, kv * dl); vstore16(r, m, sp); acc = MAD(r, vload16(m, q), acc); }
    out[(long) t * 4096 + hv * 128 + j] = sum16(acc) * 0.08838834764831845f;
  }
}

// The delta rule in chunks of CH tokens (the chunk form of flash-linear-attention's gated delta rule, without
// an explicit inverse): with G the running sum of log(decay) inside a chunk and S0 the state entering it,
//   d_i = beta_i v_i - beta_i e^G_i S0^T k_i - sum_{u<i} A[i][u] d_u,   A[i][u] = beta_i e^(G_i - G_u) k_i.k_u
//   o_i = e^G_i S0^T q_i + sum_{u<=i} QK[i][u] d_u,                    QK[i][u] = e^(G_i - G_u) q_i.k_u
//   S   = e^G_last S0 + sum_u e^(G_last - G_u) k_u d_u^T
// The same sums as the token loop in exact arithmetic, in another order.  dchp: the per-head tables of a chunk;
// work item (row i, chunk, head).  delta_c: a column over 4 lanes as delta_l, 32 columns a work group; the
// dot products of a chunk with S0 are independent, so their reductions do not wait on each other.
#ifdef DCH
#pragma OPENCL EXTENSION cl_khr_subgroup_clustered_reduce : enable
#define CH DCH
#define DPS (2 * CH * CH + 3 * CH)            /* floats per (head, chunk): A, QK, e^G, e^(Glast - G), beta */
__kernel void dchp(__global const float *ba, __global const float *qk, __global float *dp, int T, int nch) {
  int i = get_global_id(0), c = get_global_id(1), hv = get_global_id(2), hk = hv & 15, t0 = c * CH, nt = min(CH, T - t0);
  __global float *P = dp + ((long) hv * nch + c) * DPS;
  float Gi = 0.0f, Gl = 0.0f, Gc[CH];   /* (G is the group size macro) */
  for (int u = 0; u < CH; u++) { if (u < nt) Gl += fmax(log(ba[(t0 + u) * 64 + 32 + hv]), -60.0f);   /* a decay of 0 would give -inf - -inf */ Gc[u] = Gl; }
  Gi = i < nt ? Gc[i] : 0.0f;
  float bi = i < nt ? ba[(t0 + i) * 64 + hv] : 0.0f;
  const __global float *qi = qk + (long) (t0 + min(i, nt - 1)) * 4096 + hk * 128, *ki = qi + 2048;
  for (int u = 0; u < CH; u++) {
    float a = 0.0f, b = 0.0f;
    if (i < nt && u <= i) {
      const __global float *ku = qk + (long) (t0 + u) * 4096 + 2048 + hk * 128;
      float16 sa = (float16) 0.0f, sb = (float16) 0.0f;
      for (int m = 0; m < 8; m++) { float16 kv = vload16(m, ku); sa += vload16(m, ki) * kv; sb += vload16(m, qi) * kv; }
      float e = exp(Gi - Gc[u]);
      if (u < i) a = bi * e * sum16(sa);
      b = e * sum16(sb);
    }
    P[i * CH + u] = a; P[CH * CH + i * CH + u] = b;
  }
  P[2 * CH * CH + i] = i < nt ? exp(Gi) : 0.0f;
  P[2 * CH * CH + CH + i] = i < nt ? exp(Gl - Gi) : 0.0f;
  P[2 * CH * CH + 2 * CH + i] = bi;
}
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void delta_c(__global float *st, __global const float *dp, __global const float *qk, __global const float *cv,
                      __global float *out, int T, int nch) {
  int g0 = get_global_id(0), j = g0 >> 2, l = g0 & 3, hv = get_global_id(1), hk = hv & 15, lid = get_local_id(0);
  __local float P[DPS];
  __global float *sp = st + ((long) hv * 128 + j) * 128 + l * 32;
  float16 s0 = vload16(0, sp), s1 = vload16(1, sp);
  for (int c = 0; c < nch; c++) {
    int t0 = c * CH, nt = min(CH, T - t0);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int x = lid; x < DPS; x += 128) P[x] = dp[((long) hv * nch + c) * DPS + x];
    barrier(CLK_LOCAL_MEM_FENCE);
    float pk[CH], pq[CH], d[CH];
    for (int r = 0; r < CH; r++) {
      const __global float *q = qk + (long) (t0 + min(r, nt - 1)) * 4096 + hk * 128 + l * 32, *k = q + 2048;
      pk[r] = sum16(s0 * vload16(0, k) + s1 * vload16(1, k));
      pq[r] = sum16(s0 * vload16(0, q) + s1 * vload16(1, q));
    }
    for (int r = 0; r < CH; r++) { pk[r] = sub_group_clustered_reduce_add(pk[r], 4); pq[r] = sub_group_clustered_reduce_add(pq[r], 4); }
    for (int r = 0; r < CH; r++) {
      float y = r < nt ? P[2 * CH * CH + 2 * CH + r] * (cv[(long) (t0 + r) * 8192 + 4096 + hv * 128 + j] - P[2 * CH * CH + r] * pk[r]) : 0.0f;
      for (int u = 0; u < r; u++) y -= P[r * CH + u] * d[u];
      d[r] = y;
    }
    if (l == 0) for (int r = 0; r < nt; r++) {
      float o = P[2 * CH * CH + r] * pq[r];
      for (int u = 0; u <= r; u++) o += P[CH * CH + r * CH + u] * d[u];
      out[(long) (t0 + r) * 4096 + hv * 128 + j] = o * 0.08838834764831845f;
    }
    float eG_last = nt > 0 ? P[2 * CH * CH + nt - 1] : 1.0f;
    s0 *= eG_last; s1 *= eG_last;
    for (int r = 0; r < nt; r++) {
      const __global float *k = qk + (long) (t0 + r) * 4096 + 2048 + hk * 128 + l * 32;
      float w = P[2 * CH * CH + CH + r] * d[r];
      s0 += vload16(0, k) * w; s1 += vload16(1, k) * w;
    }
  }
  vstore16(s0, 0, sp); vstore16(s1, 1, sp);
}
#endif

// As delta_r with a column of the state split over DL lanes of a sub-group (DL = 4: 32 floats a lane, DL = 8: 16),
// the two dot products reduced across them: 128 * DL work items a head instead of 128, so the GPU is full.
// The sums are added in another order than in delta_r (not the same bits).  Work item (column * DL + lane, head).
#ifdef DL
#pragma OPENCL EXTENSION cl_khr_subgroup_clustered_reduce : enable
#define DR (128 / DL)
#define DV (DR / 16)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void delta_l(__global float *st, __global const float *ba, __global const float *qk, __global const float *cv,
                      __global float *out, int T) {
  int g0 = get_global_id(0), j = g0 / DL, l = g0 % DL, hv = get_global_id(1), hk = hv & 15;
  __global float *sp = st + ((long) hv * 128 + j) * 128 + l * DR;
  float16 s[DV];
  for (int m = 0; m < DV; m++) s[m] = vload16(m, sp);
  for (int t = 0; t < T; t++) {
    float beta = ba[t * 64 + hv], dec = ba[t * 64 + 32 + hv];
    const __global float *q = qk + (long) t * 4096 + hk * 128 + l * DR, *k = q + 2048;
    float16 kv[DV], acc = (float16) 0.0f;
    for (int m = 0; m < DV; m++) { kv[m] = vload16(m, k); acc += s[m] * kv[m]; }
    float sk = sub_group_clustered_reduce_add(sum16(acc), DL);
    float dl = (cv[(long) t * 8192 + 4096 + hv * 128 + j] - dec * sk) * beta;
    acc = (float16) 0.0f;
    for (int m = 0; m < DV; m++) { s[m] = s[m] * dec + kv[m] * dl; acc += s[m] * vload16(m, q); }
    float o = sub_group_clustered_reduce_add(sum16(acc), DL);
    if (l == 0) out[(long) t * 4096 + hv * 128 + j] = o * 0.08838834764831845f;
  }
  for (int m = 0; m < DV; m++) vstore16(s[m], m, sp);
}
#endif

// As delta_p with the column in the work item's registers for the whole batch (128 floats:
// the host builds this kernel with 256 registers a thread).
__kernel void delta_r(__global float *st, __global const float *ba, __global const float *qk, __global const float *cv,
                      __global float *out, int T) {
  int j = get_global_id(0), hv = get_global_id(1), hk = hv & 15;
  __global float *sp = st + ((long) hv * 128 + j) * 128;
  float16 s0 = vload16(0, sp), s1 = vload16(1, sp), s2 = vload16(2, sp), s3 = vload16(3, sp), s4 = vload16(4, sp), s5 = vload16(5, sp), s6 = vload16(6, sp), s7 = vload16(7, sp);
  for (int t = 0; t < T; t++) {
    float beta = ba[t * 64 + hv], dec = ba[t * 64 + 32 + hv];
    const __global float *q = qk + (long) t * 4096 + hk * 128, *k = q + 2048;
    float16 acc = s0 * vload16(0, k) + s1 * vload16(1, k) + s2 * vload16(2, k) + s3 * vload16(3, k) + s4 * vload16(4, k) + s5 * vload16(5, k) + s6 * vload16(6, k) + s7 * vload16(7, k);
    float dl = (cv[(long) t * 8192 + 4096 + hv * 128 + j] - dec * sum16(acc)) * beta;
    acc = (float16) 0.0f;
#define DS(m) s##m = s##m * dec + vload16(m, k) * dl; acc += s##m * vload16(m, q);
    DS(0) DS(1) DS(2) DS(3) DS(4) DS(5) DS(6) DS(7)
    out[(long) t * 4096 + hv * 128 + j] = sum16(acc) * 0.08838834764831845f;
  }
  vstore16(s0, 0, sp); vstore16(s1, 1, sp); vstore16(s2, 2, sp); vstore16(s3, 3, sp); vstore16(s4, 4, sp); vstore16(s5, 5, sp); vstore16(s6, 6, sp); vstore16(s7, 7, sp);
}

// The same for four neighbouring columns per work item (j4, hv): the key and query vectors
// are loaded once for the four.
__kernel void delta4(__global float *st, __global const float *ba, __global const float *dtb, __global const float *ssa,
                     __global const float *qk, __global const float *cv, __global float *out, int T) {
  int j = get_global_id(0) * 4, hv = get_global_id(1), hk = hv & 15;
  __global float *sp = st + ((long) hv * 128 + j) * 128;
  float db = dtb[hv], a = ssa[hv];
  for (int t = 0; t < T; t++) {
    float beta = sgm(ba[t * 64 + hv]), x = ba[t * 64 + 32 + hv] + db;
    float dec = exp((x > 20.0f ? x : log1p(exp(x))) * a);
    const __global float *q = qk + (long) t * 4096 + hk * 128, *k = q + 2048;
    float16 a0 = (float16) 0.0f, a1 = a0, a2 = a0, a3 = a0;
    for (int m = 0; m < 8; m++) {
      float16 kv = vload16(m, k);
      a0 += vload16(m, sp) * kv; a1 += vload16(m, sp + 128) * kv; a2 += vload16(m, sp + 256) * kv; a3 += vload16(m, sp + 384) * kv;
    }
    float4 v = vload4(0, cv + (long) t * 8192 + 4096 + hv * 128 + j);
    float4 dl = (v - dec * (float4) (sum16(a0), sum16(a1), sum16(a2), sum16(a3))) * beta;
    a0 = (float16) 0.0f; a1 = a0; a2 = a0; a3 = a0;
    for (int m = 0; m < 8; m++) {
      float16 kv = vload16(m, k), qv = vload16(m, q), r;
      r = vload16(m, sp) * dec + kv * dl.s0; vstore16(r, m, sp); a0 += r * qv;
      r = vload16(m, sp + 128) * dec + kv * dl.s1; vstore16(r, m, sp + 128); a1 += r * qv;
      r = vload16(m, sp + 256) * dec + kv * dl.s2; vstore16(r, m, sp + 256); a2 += r * qv;
      r = vload16(m, sp + 384) * dec + kv * dl.s3; vstore16(r, m, sp + 384); a3 += r * qv;
    }
    vstore4((float4) (sum16(a0), sum16(a1), sum16(a2), sum16(a3)) * 0.08838834764831845f, 0, out + (long) t * 4096 + hv * 128 + j);
  }
}

// ---- full attention (section 4) ---------------------------------------------------------

// RoPE (section 10) on the first 64 values of group g of token t, position pos0 + t.
// Work item (group, token).
__kernel void rope(__global float *buf, int ts, int gs, int pos0) {
  int g = get_global_id(0), t = get_global_id(1);
  __global float *p = buf + (long) t * ts + g * gs;
  float theta = (float) (pos0 + t);
  const float scale = as_float(0x3f1ab32bU);
  for (int j = 0; j < 32; j++) {
    float c = cos(theta), s = sin(theta), x0 = p[j], x1 = p[j + 32];
    p[j] = x0 * c - x1 * s; p[j + 32] = x0 * s + x1 * c;
    theta *= scale;
  }
}

// Append the batch's n values per token to a half-float cache.  Work item (value / 16, token).
__kernel void st16(__global const float *src, int n, __global half *dst, int pos0) {
  int i = get_global_id(0), t = get_global_id(1);
  vstore_half16(vload16(i, src + (long) t * n), i, (__global half *) (dst + (long) (pos0 + t) * n));
}

// ---- the indexer: which cached cells a token attends to (section 9) ------------------------

inline float16 f16r16(float16 v) { half h[16]; vstore_half16_rte(v, 0, h); return vload_half16(0, h); }

// Pooled key of pool b0 + i (9.2 step 2), as q4asm's qsa_pool: the mean of the four members'
// raw keys (each rounded to half precision), rmsnorm, gamma, RoPE at the first member's
// position, rounded to half precision.  kr[pos][128], pk[pool][128].  Work item (pool).
__kernel void ipool(__global const float *kr, __global const float *gam, __global float *pk, int b0) {
  int b = b0 + get_global_id(0);
  const __global float *s = kr + (long) b * 512;
  float v[128];
  float16 acc = (float16) 0.0f;
  for (int i = 0; i < 8; i++) {
    float16 m = (((f16r16(vload16(i, s)) + f16r16(vload16(i, s + 128))) + f16r16(vload16(i, s + 256))) + f16r16(vload16(i, s + 384))) * 0.25f;
    acc += m * m; vstore16(m, i, v);
  }
  float rs = 1.0f / sqrt(sum16(acc) / 128.0f + EPS);
  for (int i = 0; i < 8; i++) vstore16(vload16(i, v) * rs * vload16(i, gam), i, v);
  float theta = (float) (4 * b);
  const float scale = as_float(0x3f1ab32bU);
  for (int j = 0; j < 32; j++) {
    float c = cos(theta), sn = sin(theta), x0 = v[j], x1 = v[j + 32];
    v[j] = x0 * c - x1 * sn; v[j + 32] = x0 * sn + x1 * c;
    theta *= scale;
  }
  for (int i = 0; i < 8; i++) vstore16(f16r16(vload16(i, v)), i, pk + (long) b * 128);
}

// Score of pool b for token t (9.2 step 4): the sum over the 4 heads of max(q . key, 0),
// times 1 / sqrt(128).  Only for tokens that see more than 512 pools.  iq[t][4][128] is the
// normed, rotated query (rounded to half precision here).  Work item (pool, token).
__kernel void iscore(__global const float *iq, __global const float *pk, __global float *sc, int np, int pos0) {
  int b = get_global_id(0), t = get_global_id(1), nv = (pos0 + t + 1) >> 2;
  if (nv <= 512 || b >= nv) return;
  float16 a0 = (float16) 0.0f, a1 = a0, a2 = a0, a3 = a0;
  const __global float *q = iq + (long) t * 512;
  for (int i = 0; i < 8; i++) {
    float16 k = vload16(i, pk + (long) b * 128);
    a0 += k * f16r16(vload16(i, q)); a1 += k * f16r16(vload16(i, q + 128)); a2 += k * f16r16(vload16(i, q + 256)); a3 += k * f16r16(vload16(i, q + 384));
  }
  sc[(long) t * np + b] = (fmax(sum16(a0), 0.0f) + fmax(sum16(a1), 0.0f) + fmax(sum16(a2), 0.0f) + fmax(sum16(a3), 0.0f)) * 0.08838834764831845f;
}

// The cells token t attends to, as q4asm's qsa_sel: every cell up to itself while it sees
// at most 512 pools; else the members of the 512 best-scoring pools (radix select on the bit
// patterns, ties in pool order) and the cells of the unfinished pool.  idx[t][nc], padded
// with 0 to a multiple of 16; nsel[t].  Work item (token).
__kernel void isel(__global const uint *sc, int np, __global int *idx, __global int *nsel, int nc, int pos0) {
  int t = get_global_id(0), r = pos0 + t, nv = (r + 1) >> 2, m = 0;
  __global int *o = idx + (long) t * nc;
  if (nv <= 512) { for (; m <= r; m++) o[m] = m; }
  else {
    const __global uint *s = sc + (long) t * np;
    uint thr = 0, mask = 0; int take = 512;
    for (int sh = 24; sh >= 0; sh -= 8) {
      int hist[256];
      for (int i = 0; i < 256; i++) hist[i] = 0;
      for (int b = 0; b < nv; b++) if ((s[b] & mask) == thr) hist[(s[b] >> sh) & 255]++;
      int byte = 255;
      while (byte > 0 && hist[byte] < take) { take -= hist[byte]; byte--; }
      thr |= (uint) byte << sh; mask |= 255u << sh;
    }
    for (int b = 0; b < nv; b++) {
      if (s[b] < thr) continue;
      if (s[b] == thr) { if (!take) continue; take--; }
      o[m] = 4 * b; o[m + 1] = 4 * b + 1; o[m + 2] = 4 * b + 2; o[m + 3] = 4 * b + 3; m += 4;
    }
    for (int j = 4 * nv; j <= r; j++) o[m++] = j;
  }
  nsel[t] = m;
  for (int k = m; k < ((m + 15) & ~15); k++) o[k] = 0;
}

// Attention in three kernels, so that the work is spread over many short work items.
// sc[t][h][k], k < nc (a multiple of 16), holds the score, then the probability, of the
// k-th cell of the token's list idx[t][.].
//
// Scores of list entry k for the four query heads 4*hq .. 4*hq+3 of token t (they share
// kv head hq / 2); entries past the list get -inf.  Work item (k, hq, t).
__kernel void att_sc(__global const float *qn, __global const half *kc, __global float *sc, int nc,
                     __global const int *idx, __global const int *nsel) {
  int k_ = get_global_id(0), hq = get_global_id(1), t = get_global_id(2), g = hq >> 1;
  __global float *o = sc + ((long) t * 16 + hq * 4) * nc + k_;
  if (k_ >= nsel[t]) { o[0] = -INFINITY; o[nc] = -INFINITY; o[2 * nc] = -INFINITY; o[3 * nc] = -INFINITY; return; }
  const __global half *k = kc + (long) idx[(long) t * nc + k_] * 512 + g * 256;
  const __global float *q = qn + (long) t * 4096 + hq * 1024;
  float16 a0 = (float16) 0.0f, a1 = a0, a2 = a0, a3 = a0;
  for (int i = 0; i < 16; i++) {
    float16 kv = vload_half16(i, k);
    a0 += kv * vload16(i, q); a1 += kv * vload16(i, q + 256); a2 += kv * vload16(i, q + 512); a3 += kv * vload16(i, q + 768);
  }
  o[0] = 0.0625f * sum16(a0); o[nc] = 0.0625f * sum16(a1); o[2 * nc] = 0.0625f * sum16(a2); o[3 * nc] = 0.0625f * sum16(a3);
}

// The same scores for four list entries and two query heads per work item (k / 4, hp, t):
// a query chunk is loaded once for four cells (12 loads a score instead of 20).
__kernel void att_sc2(__global const float *qn, __global const half *kc, __global float *sc, int nc,
                      __global const int *idx, __global const int *nsel) {
  int k0 = get_global_id(0) * 4, hp = get_global_id(1), t = get_global_id(2), g = hp >> 2, ns = nsel[t];
  __global float *o = sc + ((long) t * 16 + hp * 2) * nc + k0;
  if (k0 >= ns) { vstore4((float4) -INFINITY, 0, o); vstore4((float4) -INFINITY, 0, o + nc); return; }
  int4 iv = vload4(0, idx + (long) t * nc + k0);                 // padded with 0 past the list
  const __global half *c0 = kc + (long) iv.s0 * 512 + g * 256, *c1 = kc + (long) iv.s1 * 512 + g * 256,
                      *c2 = kc + (long) iv.s2 * 512 + g * 256, *c3 = kc + (long) iv.s3 * 512 + g * 256;
  const __global float *q = qn + (long) t * 4096 + hp * 512;
  float16 a0 = (float16) 0.0f, a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
  for (int i = 0; i < 16; i++) {
    float16 qa = vload16(i, q), qb = vload16(i, q + 256), kv;
    kv = vload_half16(i, c0); a0 += kv * qa; b0 += kv * qb;
    kv = vload_half16(i, c1); a1 += kv * qa; b1 += kv * qb;
    kv = vload_half16(i, c2); a2 += kv * qa; b2 += kv * qb;
    kv = vload_half16(i, c3); a3 += kv * qa; b3 += kv * qb;
  }
  float4 ra = 0.0625f * (float4) (sum16(a0), sum16(a1), sum16(a2), sum16(a3)), rb = 0.0625f * (float4) (sum16(b0), sum16(b1), sum16(b2), sum16(b3));
  int4 past = (int4) (k0, k0 + 1, k0 + 2, k0 + 3) >= ns;
  vstore4(select(ra, (float4) -INFINITY, past), 0, o); vstore4(select(rb, (float4) -INFINITY, past), 0, o + nc);
}

// The scores in the shape of f32n: two list entries and the eight query heads of one kv head
// per work item (k / 2, kv head, t); a chunk of a key is loaded once for eight heads and a
// chunk of a query once for two keys.  Built with 256 registers a thread.
__kernel void att_scn(__global const float *qn, __global const half *kc, __global float *sc, int nc,
                      __global const int *idx, __global const int *nsel) {
  int k0 = get_global_id(0) * 2, g = get_global_id(1), t = get_global_id(2), ns = nsel[t];
  __global float *o = sc + ((long) t * 16 + g * 8) * nc + k0;
  if (k0 >= ns) { for (int h = 0; h < 8; h++) vstore2((float2) -INFINITY, 0, o + (long) h * nc); return; }
  int2 iv = vload2(0, idx + (long) t * nc + k0);                 // padded with 0 past the list
  const __global half *c0 = kc + (long) iv.s0 * 512 + g * 256, *c1 = kc + (long) iv.s1 * 512 + g * 256;
  const __global float *q = qn + (long) t * 4096 + g * 2048;
  float8 a0[8], a1[8];
  for (int h = 0; h < 8; h++) { a0[h] = (float8) 0.0f; a1[h] = (float8) 0.0f; }
  for (int i = 0; i < 32; i++) {
    float8 k0v = vload_half8(i, c0), k1v = vload_half8(i, c1);
    for (int h = 0; h < 8; h++) { float8 qv = vload8(i, q + h * 256); a0[h] += k0v * qv; a1[h] += k1v * qv; }
  }
  for (int h = 0; h < 8; h++) {
    float4 b0 = a0[h].lo + a0[h].hi, b1 = a1[h].lo + a1[h].hi; float2 c0s = b0.lo + b0.hi, c1s = b1.lo + b1.hi;
    float2 r = 0.0625f * (float2) (c0s.x + c0s.y, c1s.x + c1s.y);
    if (k0 + 1 >= ns) r.y = -INFINITY;
    vstore2(r, 0, o + (long) h * nc);
  }
}

// Softmax of a row of scores in place.  Work item (head, token).
__kernel void att_sm(__global float *sc, int nc, __global const int *nsel) {
  int h = get_global_id(0), t = get_global_id(1), nv = (nsel[t] + 15) >> 4;
  __global float *r = sc + ((long) t * 16 + h) * nc;
  float16 m = (float16) -INFINITY, acc = (float16) 0.0f;
  for (int i = 0; i < nv; i++) m = fmax(m, vload16(i, r));
  float mx = max16(m);
#ifdef SM2                                       // the exponentials are formed twice (the kernel before SM1)
  for (int i = 0; i < nv; i++) acc += exp(vload16(i, r) - mx);
  float inv = 1.0f / sum16(acc);
  for (int i = 0; i < nv; i++) vstore16(exp(vload16(i, r) - mx) * inv, i, r);
#else
  for (int i = 0; i < nv; i++) { float16 e = exp(vload16(i, r) - mx); acc += e; vstore16(e, i, r); }
  float inv = 1.0f / sum16(acc);
  for (int i = 0; i < nv; i++) vstore16(vload16(i, r) * inv, i, r);
#endif
}

// Sixteen output values of four heads of token t: sum over the listed cells of probability
// times V, then the output gate (4 step 9).  Work item (value / 16, hq, token).
#define AV(K) { float16 v = vload_half16(c, vp + (long) iv.s##K * 512); o0 += p0.s##K * v; o1 += p1.s##K * v; o2 += p2.s##K * v; o3 += p3.s##K * v; }
__kernel void att_out(__global const float *sc, int nc, __global const half *vc, __global const float *qf,
                      __global float *of, __global const int *idx, __global const int *nsel) {
  int c = get_global_id(0), hq = get_global_id(1), t = get_global_id(2), nv = (nsel[t] + 15) >> 4;
  const __global float *r = sc + ((long) t * 16 + hq * 4) * nc;
  const __global half *vp = vc + (hq >> 1) * 256;
  float16 o0 = (float16) 0.0f, o1 = o0, o2 = o0, o3 = o0;
  for (int jb = 0; jb < nv; jb++) {
    float16 p0 = vload16(jb, r), p1 = vload16(jb, r + nc), p2 = vload16(jb, r + 2 * nc), p3 = vload16(jb, r + 3 * nc);
    int16 iv = vload16(jb, idx + (long) t * nc);
    AV(0) AV(1) AV(2) AV(3) AV(4) AV(5) AV(6) AV(7) AV(8) AV(9) AV(a) AV(b) AV(c) AV(d) AV(e) AV(f)
  }
  const __global float *gt = qf + (long) t * 8192 + hq * 2048 + 256;
  __global float *o = of + (long) t * 4096 + hq * 1024;
  vstore16(o0 * sgm16(vload16(c, gt)), c, o); vstore16(o1 * sgm16(vload16(c, gt + 512)), c, o + 256);
  vstore16(o2 * sgm16(vload16(c, gt + 1024)), c, o + 512); vstore16(o3 * sgm16(vload16(c, gt + 1536)), c, o + 768);
}

// ---- feed-forward half (section 6) ---------------------------------------------------------

// Softmax over the 256 router logits, the 8 largest, their weights renormalized.
// lg[t][257] (row 256 is the shared expert's gate).  Work item (token).
// wmin > 0 (lossy, optional): a chosen expert whose weight among the 8 is under wmin is left out
// (sel 256, weight 0, which no group and no sum takes up) and the others' weights are scaled to sum 1.
__kernel void route(__global const float *lg, __global int *sel, __global float *wt, float wmin) {
  int t = get_global_id(0);
  float p[256], mx = -INFINITY, den = 0.0f;
  for (int e = 0; e < 256; e++) { p[e] = lg[t * 257 + e]; mx = fmax(mx, p[e]); }
  for (int e = 0; e < 256; e++) { p[e] = exp(p[e] - mx); den += p[e]; }
  float w[8], sum = 0.0f;
  for (int k = 0; k < 8; k++) {
    int best = 0;
    for (int e = 1; e < 256; e++) if (p[e] > p[best]) best = e;
    sel[t * 8 + k] = best; w[k] = p[best] / den; sum += w[k]; p[best] = -1.0f;
  }
  sum = fmax(sum, 6.103515625e-5f);
  if (wmin > 0.0f) {
    float kept = 0.0f;
    for (int k = 0; k < 8; k++) { w[k] /= sum; if (k == 0 || w[k] >= wmin) kept += w[k]; }
    for (int k = 0; k < 8; k++) { if (k == 0 || w[k] >= wmin) wt[t * 8 + k] = w[k] / kept; else { wt[t * 8 + k] = 0.0f; sel[t * 8 + k] = 256; } }
    return;
  }
  for (int k = 0; k < 8; k++) wt[t * 8 + k] = w[k] / sum;
}

// The token-expert pairs of the batch, sorted by expert into groups of up to GE tokens.
// One work item.  grp as kq reads it (ngmax groups; unused ones get count 0);
// slot_of[t*8 + k] = the output slot of pair (t, k).
__kernel void group(__global const int *sel, int T, __global int *grp, int ngmax, __global int *slot_of) {
  int cnt[256], start[256], gst[256];
  for (int e = 0; e < 256; e++) cnt[e] = 0;
  for (int i = 0; i < T * 8; i++) cnt[sel[i]]++;
  int s = 0, g = 0;
  for (int e = 0; e < 256; e++) {
    start[e] = s; gst[e] = g;
    for (int m = 0; m < cnt[e]; m += GE, g++) {
      __global int *gp = grp + g * (GE + 3);
      gp[0] = e; gp[1] = min(GE, cnt[e] - m); gp[2] = s + m;
    }
    s += cnt[e]; cnt[e] = 0;
  }
  for (; g < ngmax; g++) { grp[g * (GE + 3)] = 0; grp[g * (GE + 3) + 1] = 0; }
  for (int i = 0; i < T * 8; i++) {
    int e = sel[i], m = cnt[e]++;
    __global int *gp = grp + (gst[e] + m / GE) * (GE + 3);
    if (m % GE == 0) for (int z = 0; z < GE; z++) gp[3 + z] = i >> 3;
    gp[3 + m % GE] = i >> 3;
    slot_of[i] = start[e] + m;
  }
}

// The same grouping with a work item for every expert (256): it counts the pairs of smaller
// experts and its own, and writes its groups.  Group g0 + m of expert e (pairs s .. s + c - 1)
// is g0 = s / GE + e, which leaves at most one unused group after an expert; that one gets
// count 0 here.  The pairs of an expert keep their order, so the slots are those of group.
__kernel void group2(__global const int *sel, int T, __global int *grp, int ngmax, __global int *slot_of) {
  int e = get_global_id(0), n = T * 8, nv = n >> 4, s = 0, c = 0;
  for (int i = 0; i < nv; i++) { int16 v = vload16(i, sel); s -= isum16(v < (int16) e); c -= isum16(v == (int16) e); }
  for (int i = nv << 4; i < n; i++) { s += sel[i] < e; c += sel[i] == e; }
  int g0 = s / GE + e, ng = (c + GE - 1) / GE, gend = (s + c) / GE + e + 1;
  for (int m = 0; m < ng; m++) { __global int *gp = grp + (g0 + m) * (GE + 3); gp[0] = e; gp[1] = min(GE, c - m * GE); gp[2] = s + m * GE; }
  for (int g = g0 + ng; g < gend && g < ngmax; g++) { grp[g * (GE + 3)] = 0; grp[g * (GE + 3) + 1] = 0; }
  if (c == 0) return;
  int m = 0;
  for (int i = 0; i < n; i += 16) {
    if (i + 16 <= n) { int16 v = vload16(i >> 4, sel); if (!any(v == (int16) e)) continue; }
    for (int z = i; z < min(i + 16, n); z++) if (sel[z] == e) {
      __global int *gp = grp + (g0 + m / GE) * (GE + 3);
      if (m % GE == 0) for (int y = 0; y < GE; y++) gp[3 + y] = z >> 3;
      gp[3 + m % GE] = z >> 3;
      slot_of[z] = s + m; m++;
    }
  }
}

// f = sum over the 8 chosen experts of weight * output + shared expert * sigmoid(its gate).
// Work item (d / 16, token).
__kernel void ffn_sum(__global const float *ex, __global const int *slot_of, __global const float *wt,
                      __global const float *sh, __global const float *lg, __global float *f) {
  int i = get_global_id(0), t = get_global_id(1);
  float16 acc = (float16) 0.0f;
  for (int k = 0; k < 8; k++) { float w = wt[t * 8 + k]; if (w != 0.0f) acc += w * vload16(i, ex + (long) slot_of[t * 8 + k] * 2048); }
  vstore16(acc + vload16(i, sh + (long) t * 2048) * sgm(lg[t * 257 + 256]), i, f + (long) t * 2048);
}

// ---- n-gram embedding (7.3) ----------------------------------------------------------------

// Step 3: the gate of stream s.  kn, qn [t][8192].  Work item (stream, token).
__kernel void ple_gate(__global const float *kn, __global const float *qn, __global float *gt) {
  int s = get_global_id(0), t = get_global_id(1);
  float16 acc = (float16) 0.0f;
  for (int i = 0; i < 128; i++) acc += vload16(i, kn + (long) t * 8192 + s * 2048) * vload16(i, qn + (long) t * 8192 + s * 2048);
  float sc = sum16(acc) * 0.022097086912079608f;
  float mag = sqrt(fmax(fabs(sc), 1e-6f));
  gt[t * 4 + s] = sgm(sc > 0.0f ? mag : sc < 0.0f ? -mag : 0.0f);
}

// Step 4: gv[d, s] = value[d] * gate[s].  Work item (d / 16, token).
__kernel void ple_gv(__global const float *value, __global const float *gt, __global float *gv) {
  int i = get_global_id(0), t = get_global_id(1);
  float16 v = vload16(i, value + (long) t * 2048);
  for (int s = 0; s < 4; s++) vstore16(v * gt[t * 4 + s], i, gv + (long) t * 8192 + s * 2048);
}

// As kq for a Q6_K stack repacked to word-aligned blocks of 212 bytes: 128 bytes of low
// nibbles, 64 bytes of high bit pairs, 16 int8 scales, half d, 2 bytes unused.
#define DL4(x, a) (dot(as_uchar4((x).s0), as_char4((a).s0)) + dot(as_uchar4((x).s1), as_char4((a).s1)) + dot(as_uchar4((x).s2), as_char4((a).s2)) + dot(as_uchar4((x).s3), as_char4((a).s3)))
#define DH4(x, a) (dot(as_uchar4((x).s4), as_char4((a).s4)) + dot(as_uchar4((x).s5), as_char4((a).s5)) + dot(as_uchar4((x).s6), as_char4((a).s6)) + dot(as_uchar4((x).s7), as_char4((a).s7)))
__kernel void kq6(__global const int *w, __global const int *aq, __global const float *ad, __global const short *bs,
                  __global const int *grp, __global float *y, int n, int rows, int byslot) {
  int r = get_global_id(0);
  const __global int *gp = grp + get_global_id(1) * (GE + 3);
  int e = gp[0], cnt = gp[1], slot = gp[2], nk = n >> 8, nw = n >> 2;
  if (cnt == 0) return;
  const __global int *p = w + ((ulong) e * (ulong) rows + (ulong) r) * (ulong) (nk * 53);
  int tk[GE];
  float acc[GE];
  for (int g = 0; g < GE; g++) { tk[g] = byslot ? slot + min(g, cnt - 1) : gp[3 + g]; acc[g] = 0.0f; }
  for (int blk = 0; blk < nk; blk++, p += 53) {
    char16 scc = vload16(0, (const __global char *) (p + 48));
    float d = vload_half(0, (const __global half *) (p + 52));
    int si[GE];
    for (int g = 0; g < cnt; g++) si[g] = 0;
#ifdef K6ALT
    // the scales as components of a vector (not an array in memory), the high bit pairs moved
    // to their place with one shift and one mask each
    int16 scv = convert_int16(scc);
#define K6IP(ip, S0, S1, S2, S3, S4, S5, S6, S7) { \
      uint8 L0 = as_uint8(vload8(2 * ip, p)), L1 = as_uint8(vload8(2 * ip + 1, p)), H = as_uint8(vload8(ip, p + 32)); \
      uint8 q1 = (L0 & 0x0F0F0F0FU) | ((H << 4) & 0x30303030U), q2 = (L1 & 0x0F0F0F0FU) | ((H << 2) & 0x30303030U); \
      uint8 q3 = ((L0 >> 4) & 0x0F0F0F0FU) | (H & 0x30303030U), q4 = ((L1 >> 4) & 0x0F0F0F0FU) | ((H >> 2) & 0x30303030U); \
      for (int g = 0; g < cnt; g++) { \
        const __global int *a = aq + (long) tk[g] * nw + blk * 64 + ip * 32; \
        int8 a0 = vload8(0, a), a1 = vload8(1, a), a2 = vload8(2, a), a3 = vload8(3, a); \
        si[g] += scv.S0 * DL4(q1, a0) + scv.S1 * DH4(q1, a0) + scv.S2 * DL4(q2, a1) + scv.S3 * DH4(q2, a1) \
               + scv.S4 * DL4(q3, a2) + scv.S5 * DH4(q3, a2) + scv.S6 * DL4(q4, a3) + scv.S7 * DH4(q4, a3); \
      } }
    K6IP(0, s0, s1, s2, s3, s4, s5, s6, s7) K6IP(1, s8, s9, sa, sb, sc, sd, se, sf)
#else
    int sc[16];
    vstore16(convert_int16(scc), 0, sc);
    for (int ip = 0; ip < 2; ip++) {
      uint8 L0 = as_uint8(vload8(2 * ip, p)), L1 = as_uint8(vload8(2 * ip + 1, p)), H = as_uint8(vload8(ip, p + 32));
      uint8 q1 = (L0 & 0x0F0F0F0FU) | ((H & 0x03030303U) << 4), q2 = (L1 & 0x0F0F0F0FU) | (((H >> 2) & 0x03030303U) << 4);
      uint8 q3 = ((L0 >> 4) & 0x0F0F0F0FU) | (((H >> 4) & 0x03030303U) << 4), q4 = ((L1 >> 4) & 0x0F0F0F0FU) | (((H >> 6) & 0x03030303U) << 4);
      int is = ip * 8;
      for (int g = 0; g < cnt; g++) {
        const __global int *a = aq + (long) tk[g] * nw + blk * 64 + ip * 32;
        int8 a0 = vload8(0, a), a1 = vload8(1, a), a2 = vload8(2, a), a3 = vload8(3, a);
        si[g] += sc[is] * DL4(q1, a0) + sc[is + 1] * DH4(q1, a0) + sc[is + 2] * DL4(q2, a1) + sc[is + 3] * DH4(q2, a1)
               + sc[is + 4] * DL4(q3, a2) + sc[is + 5] * DH4(q3, a2) + sc[is + 6] * DL4(q4, a3) + sc[is + 7] * DH4(q4, a3);
      }
    }
#endif
    for (int g = 0; g < cnt; g++) {
      short16 b = vload16(0, bs + (long) tk[g] * (n >> 4) + blk * 16);
      acc[g] += d * ad[(long) tk[g] * nk + blk] * (float) (si[g] - 32 * isum16(convert_int16(scc) * convert_int16(b)));
    }
  }
  for (int g = 0; g < cnt; g++) y[(long) (slot + g) * rows + r] = acc[g];
}

// kq6 with the matrix multiply-accumulate, as kqx: a sub-group is 8 rows, the weights are stored per group of 8
// rows and block as the block's 53 words [word][row] (w_k6x).  Q6_K has a scale per 16 weights and the instruction
// sums 32, so each 32 is multiplied twice, once with its upper half zero and once with its lower half zero.
#if defined(XE) && (GE == 4 || GE == 8)   // built in programs of their own (-DXE): in the main program these kernels made the others slower
__attribute__((intel_reqd_sub_group_size(8))) __attribute__((reqd_work_group_size(8, 1, 1)))
__kernel void kq6x(__global const uint *w, __global const uint *aq, __global const float *ad, __global const short *bs,
                   __global const int *grp, __global float *y, int n, int rows, int byslot) {
  int r = get_global_id(0) & ~7;
  const __global int *gp = grp + get_global_id(1) * (GE + 3);
  int e = gp[0], cnt = gp[1], slot = gp[2], nk = n >> 8, nw = n >> 2;
  if (cnt == 0) return;
  const __global uint *p = w + ((ulong) e * (ulong) (rows >> 3) + (ulong) (r >> 3)) * (ulong) (nk * 53 * 8);
  int tk[GE];
  float acc[GE];
  for (int g = 0; g < GE; g++) { tk[g] = byslot ? slot + min(g, cnt - 1) : gp[3 + g]; acc[g] = 0.0f; }
  for (int blk = 0; blk < nk; blk++, p += 53 * 8) {
    char16 scc = as_char16(intel_sub_group_block_read4(p + 48 * 8));
    float d = (float) as_half((ushort) (intel_sub_group_block_read(p + 52 * 8) & 0xFFFFU));
    int sc[16];
    vstore16(convert_int16(scc), 0, sc);
    XIT si = (XIT) 0;
    for (int ip = 0; ip < 2; ip++) {
      uint8 L0 = intel_sub_group_block_read8(p + 16 * ip * 8), L1 = intel_sub_group_block_read8(p + (16 * ip + 8) * 8), H = intel_sub_group_block_read8(p + (32 + 8 * ip) * 8);
      uint8 q1 = (L0 & 0x0F0F0F0FU) | ((H & 0x03030303U) << 4), q2 = (L1 & 0x0F0F0F0FU) | (((H >> 2) & 0x03030303U) << 4);
      uint8 q3 = ((L0 >> 4) & 0x0F0F0F0FU) | (((H >> 4) & 0x03030303U) << 4), q4 = ((L1 >> 4) & 0x0F0F0F0FU) | (((H >> 6) & 0x03030303U) << 4);
      int is = ip * 8;
      XIT a0, a1, a2, a3;
#define X6A(g, c) { const __global uint *a = aq + (long) tk[g] * nw + blk * 64 + ip * 32; a0.c = (int) intel_sub_group_block_read(a); a1.c = (int) intel_sub_group_block_read(a + 8); \
                    a2.c = (int) intel_sub_group_block_read(a + 16); a3.c = (int) intel_sub_group_block_read(a + 24); }
      XEACH(X6A)
#define X6L(q) ((uint8) ((q).lo, (uint4) 0))
#define X6H(q) ((uint8) ((uint4) 0, (q).hi))
#define X6M(a, q) intel_sub_group_i8_u8_matrix_mad_k32(a, q, (XIT) 0)
      si += sc[is] * X6M(a0, X6L(q1)) + sc[is + 1] * X6M(a0, X6H(q1)) + sc[is + 2] * X6M(a1, X6L(q2)) + sc[is + 3] * X6M(a1, X6H(q2))
          + sc[is + 4] * X6M(a2, X6L(q3)) + sc[is + 5] * X6M(a2, X6H(q3)) + sc[is + 6] * X6M(a3, X6L(q4)) + sc[is + 7] * X6M(a3, X6H(q4));
    }
    int sv[GE]; XVST(si, 0, sv);
    for (int g = 0; g < GE; g++) {
      short16 b = vload16(0, bs + (long) tk[g] * (n >> 4) + blk * 16);
      acc[g] += d * ad[(long) tk[g] * nk + blk] * (float) (sv[g] - 32 * isum16(convert_int16(scc) * convert_int16(b)));
    }
  }
  // plain stores a lane: with intel_sub_group_block_write here 3 of 100 passes gave a wrong result (2026-12-12), with these none of 100
  { int ln = get_sub_group_local_id(); for (int g = 0; g < cnt; g++) y[(long) (slot + g) * rows + r + ln] = acc[g]; }
}
#endif


// Development (Q4G_BW): the rate at which the GPU reads memory.  Work item: 4096 bytes.
__kernel void msum(__global const int *w, __global int *out) {
  size_t i = get_global_id(0);
  int16 acc = (int16) 0;
  for (int k = 0; k < 64; k++) acc += vload16(i * 64 + k, w);
  out[i & 1023] = isum16(acc);
}

// Development (Q4G_SAME): every token chooses experts 0..7, so that the experts' weights stay
// in the cache and the stage shows its arithmetic alone (wrong results).
__kernel void selk(__global int *sel) { int i = get_global_id(0); sel[i] = i & 7; }

// The first use of a buffer on host memory makes the driver pin its pages (1.3 s for the
// 22 GiB of weights): the host has every weight buffer touched while it still loads the next.
__kernel void touch(__global const int *w, __global int *out) { out[0] = w[0]; }

// As kq6 for two neighbouring rows of the expert per work item (rows / 2, group): the
// activations of a token are loaded once for both.  Every component is formed as in kq6.
#define K6DEC(i, ip) uint8 L0##i = as_uint8(vload8(2 * ip, p##i)), L1##i = as_uint8(vload8(2 * ip + 1, p##i)), H##i = as_uint8(vload8(ip, p##i + 32)); \
      uint8 q1##i = (L0##i & 0x0F0F0F0FU) | ((H##i << 4) & 0x30303030U), q2##i = (L1##i & 0x0F0F0F0FU) | ((H##i << 2) & 0x30303030U); \
      uint8 q3##i = ((L0##i >> 4) & 0x0F0F0F0FU) | (H##i & 0x30303030U), q4##i = ((L1##i >> 4) & 0x0F0F0F0FU) | ((H##i >> 2) & 0x30303030U);
#define K6SUM(i, S0, S1, S2, S3, S4, S5, S6, S7) (sv##i.S0 * DL4(q1##i, a0) + sv##i.S1 * DH4(q1##i, a0) + sv##i.S2 * DL4(q2##i, a1) + sv##i.S3 * DH4(q2##i, a1) \
      + sv##i.S4 * DL4(q3##i, a2) + sv##i.S5 * DH4(q3##i, a2) + sv##i.S6 * DL4(q4##i, a3) + sv##i.S7 * DH4(q4##i, a3))
#define K6IP2(ip, S0, S1, S2, S3, S4, S5, S6, S7) { K6DEC(0, ip) K6DEC(1, ip) \
      for (int g = 0; g < cnt; g++) { \
        const __global int *a = aq + (long) tk[g] * nw + blk * 64 + ip * 32; \
        int8 a0 = vload8(0, a), a1 = vload8(1, a), a2 = vload8(2, a), a3 = vload8(3, a); \
        si[g] += (int2) (K6SUM(0, S0, S1, S2, S3, S4, S5, S6, S7), K6SUM(1, S0, S1, S2, S3, S4, S5, S6, S7)); } }
__kernel void kq6n(__global const int *w, __global const int *aq, __global const float *ad, __global const short *bs,
                   __global const int *grp, __global float *y, int n, int rows, int byslot) {
  int r = get_global_id(0) * 2;
  const __global int *gp = grp + get_global_id(1) * (GE + 3);
  int e = gp[0], cnt = gp[1], slot = gp[2], nk = n >> 8, nw = n >> 2;
  if (cnt == 0) return;
  const __global int *p0 = w + ((ulong) e * (ulong) rows + (ulong) r) * (ulong) (nk * 53), *p1 = p0 + nk * 53;
  int tk[GE];
  float2 acc[GE];
  for (int g = 0; g < GE; g++) { tk[g] = byslot ? slot + min(g, cnt - 1) : gp[3 + g]; acc[g] = (float2) 0.0f; }
  for (int blk = 0; blk < nk; blk++, p0 += 53, p1 += 53) {
    char16 sc0 = vload16(0, (const __global char *) (p0 + 48)), sc1 = vload16(0, (const __global char *) (p1 + 48));
    int16 sv0 = convert_int16(sc0), sv1 = convert_int16(sc1);
    float2 dv = (float2) (vload_half(0, (const __global half *) (p0 + 52)), vload_half(0, (const __global half *) (p1 + 52)));
    int2 si[GE];
    for (int g = 0; g < cnt; g++) si[g] = (int2) 0;
    K6IP2(0, s0, s1, s2, s3, s4, s5, s6, s7) K6IP2(1, s8, s9, sa, sb, sc, sd, se, sf)
    for (int g = 0; g < cnt; g++) {
      int16 b = convert_int16(vload16(0, bs + (long) tk[g] * (n >> 4) + blk * 16));
      acc[g] += dv * ad[(long) tk[g] * nk + blk] * convert_float2(si[g] - 32 * (int2) (isum16(sv0 * b), isum16(sv1 * b)));
    }
  }
  for (int g = 0; g < cnt; g++) vstore2(acc[g], 0, y + (long) (slot + g) * rows + r);
}

// hc_comb that also leaves the sums of squares of what it wrote (16 values each), and the
// stream factors from those: the mixer after it need not read the streams again for its norm.
// The squares are added in another order than in rss (rounding).
__kernel void hc_comb2(__global float *R, __global const float *b, __global const float *li, __global float *ss) {
  int i = get_global_id(0), t = get_global_id(1);
  float16 bv = vload16(i, b + (long) t * 2048);
  for (int s = 0; s < 4; s++) {
    float w = 2.0f * sgm(0.25f * li[(long) t * 260 + 256 + s]);
    __global float *r = R + (long) t * 8192 + s * 2048;
    float16 v = vload16(i, r) + bv * w;
    vstore16(v, i, r);
    ss[((long) t * 4 + s) * 128 + i] = sum16(v * v);
  }
}
__kernel void rss2(__global const float *ss, __global float *rs) {        // work item (stream, token)
  int g = get_global_id(0), t = get_global_id(1);
  const __global float *s = ss + ((long) t * 4 + g) * 128;
  float16 acc = (float16) 0.0f;
  for (int i = 0; i < 8; i++) acc += vload16(i, s);
  rs[t * 4 + g] = 1.0f / sqrt(sum16(acc) / 2048.0f + EPS);
}
