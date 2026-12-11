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
  ad[(long) t * (n >> 5) + b] = mx / 127.0f;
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
__kernel void q8p(__global const int *w, __global const int *aq, __global const float *ad,
                  __global float *y, int ybase, int yts, int n, int T, int rows) {
  int r = get_global_id(0), t0 = get_global_id(1) * G, nb = n >> 5, nw = n >> 2;
  const __global int *row = w + (long) r * ((2 * nb + n) >> 2), *val = row + (nb >> 1);
  int tt[G];
  float acc[G];
  for (int g = 0; g < G; g++) { tt[g] = min(t0 + g, T - 1); acc[g] = 0.0f; }
  for (int b = 0; b < nb; b++) {
    int8 x = vload8(b, val);
    float sw = vload_half(b, (const __global half *) row);
    for (int g = 0; g < G; g++) {
      int8 a = vload8(b, aq + (long) tt[g] * nw);
      acc[g] += (float) D8(x, a) * (sw * ad[(long) tt[g] * nb + b]);
    }
  }
  for (int g = 0; g < G; g++) if (t0 + g < T) y[(long) (t0 + g) * yts + ybase + r] = acc[g];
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
  int r = get_global_id(0), t0 = get_global_id(1) * 8; \
  float8 acc[8]; int tt[8]; \
  for (int g = 0; g < 8; g++) { tt[g] = min(t0 + g, T - 1); acc[g] = (float8) 0.0f; } \
  for (int i = 0; i < (n >> 3); i++) { \
    float8 wv = LOADW; \
    for (int g = 0; g < 8; g++) acc[g] += wv * vload8(i, x + (long) tt[g] * xts + xbase); \
  } \
  for (int g = 0; g < 8; g++) if (t0 + g < T) { float4 b = acc[g].lo + acc[g].hi; float2 c = b.lo + b.hi; y[(long) (t0 + g) * yts + ybase + r] = c.x + c.y; }
__kernel void f32w(__global const float *w, __global const float *x, int xbase, int xts,
                   __global float *y, int ybase, int yts, int n, int T, int rows) {
  const __global float *row = w + (long) get_global_id(0) * n;
  F8BODY(vload8(i, row))
}
__kernel void f32h(__global const half *w, __global const float *x, int xbase, int xts,
                   __global float *y, int ybase, int yts, int n, int T, int rows) {
  const __global half *row = w + (long) get_global_id(0) * n;
  F8BODY(vload_half8(i, row))
}

__kernel void f32x(__global const float *w, __global const float *x, int xbase, int xts,
                   __global float *y, int ybase, int yts, int n, int T, int rows) {
  const __global float *row = w + (long) get_global_id(0) * n;
  int r = get_global_id(0), t0 = get_global_id(1) * 16;
  float4 acc[16]; int tt[16];
  for (int g = 0; g < 16; g++) { tt[g] = min(t0 + g, T - 1); acc[g] = (float4) 0.0f; }
  for (int i = 0; i < (n >> 2); i++) {
    float4 wv = vload4(i, row);
    for (int g = 0; g < 16; g++) acc[g] += wv * vload4(i, x + (long) tt[g] * xts + xbase);
  }
  for (int g = 0; g < 16; g++) if (t0 + g < T) { float2 c = acc[g].lo + acc[g].hi; y[(long) (t0 + g) * yts + ybase + r] = c.x + c.y; }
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
      uint8 qv = as_uint8(vload8(j, qs)), qv2 = as_uint8(vload8(j, qs2));
      uint8 lo = qv & 0x0F0F0F0FU, hi = (qv >> 4) & 0x0F0F0F0FU, lo2 = qv2 & 0x0F0F0F0FU, hi2 = (qv2 >> 4) & 0x0F0F0F0FU;
#ifdef FIVE
      lo |= ((hv >> (uint) (2 * j)) & 0x01010101U) << 4; hi |= ((hv >> (uint) (2 * j + 1)) & 0x01010101U) << 4;
      lo2 |= ((hv2 >> (uint) (2 * j)) & 0x01010101U) << 4; hi2 |= ((hv2 >> (uint) (2 * j + 1)) & 0x01010101U) << 4;
#endif
      for (int g = 0; g < cnt; g++) {
        const __global int *a = aq + (long) tk[g] * nw + blk * 64 + 16 * j;
        int8 a0 = vload8(0, a), a1 = vload8(1, a);
        si[g] += sc[2 * j] * DU8(lo, a0) + sc[2 * j + 1] * DU8(hi, a1);
        si2[g] += sc2[2 * j] * DU8(lo2, a0) + sc2[2 * j + 1] * DU8(hi2, a1);
      }
    }
    for (int g = 0; g < cnt; g++) {
      short16 b = vload16(0, bs + (long) tk[g] * (n >> 4) + blk * 16);
      int8 b2 = convert_int8(b.even) + convert_int8(b.odd);
      int4 m = mnl * b2.lo + mnh * b2.hi, m2 = mnl2 * b2.lo + mnh2 * b2.hi;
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
  ad[(long) t * 256 + b] = mx / 127.0f;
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

// Softmax of a row of scores in place.  Work item (head, token).
__kernel void att_sm(__global float *sc, int nc, __global const int *nsel) {
  int h = get_global_id(0), t = get_global_id(1), nv = (nsel[t] + 15) >> 4;
  __global float *r = sc + ((long) t * 16 + h) * nc;
  float16 m = (float16) -INFINITY, acc = (float16) 0.0f;
  for (int i = 0; i < nv; i++) m = fmax(m, vload16(i, r));
  float mx = max16(m);
  for (int i = 0; i < nv; i++) acc += exp(vload16(i, r) - mx);
  float inv = 1.0f / sum16(acc);
  for (int i = 0; i < nv; i++) vstore16(exp(vload16(i, r) - mx) * inv, i, r);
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
__kernel void route(__global const float *lg, __global int *sel, __global float *wt) {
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

// f = sum over the 8 chosen experts of weight * output + shared expert * sigmoid(its gate).
// Work item (d / 16, token).
__kernel void ffn_sum(__global const float *ex, __global const int *slot_of, __global const float *wt,
                      __global const float *sh, __global const float *lg, __global float *f) {
  int i = get_global_id(0), t = get_global_id(1);
  float16 acc = (float16) 0.0f;
  for (int k = 0; k < 8; k++) acc += wt[t * 8 + k] * vload16(i, ex + (long) slot_of[t * 8 + k] * 2048);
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
    int sc[16];
    vstore16(convert_int16(scc), 0, sc);
    float d = vload_half(0, (const __global half *) (p + 52));
    int si[GE];
    for (int g = 0; g < cnt; g++) si[g] = 0;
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
    for (int g = 0; g < cnt; g++) {
      short16 b = vload16(0, bs + (long) tk[g] * (n >> 4) + blk * 16);
      acc[g] += d * ad[(long) tk[g] * nk + blk] * (float) (si[g] - 32 * isum16(convert_int16(scc) * convert_int16(b)));
    }
  }
  for (int g = 0; g < cnt; g++) y[(long) (slot + g) * rows + r] = acc[g];
}
