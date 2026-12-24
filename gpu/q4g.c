// q4g: a forward pass of qwen4exp with every layer on the iGPU (OpenCL).  Stage 1 of
// LLM-opti/input/ideas/igpu-full-pass-design.md: the trunk from an empty state, contexts up
// to 16384 tokens (block-sparse attention above 2051), logits of the last token of every batch.
// The mathematics is SPEC.md's; the kernels are gpu/q4g.cl.
//
// One pass enqueues the kernels of all blocks and waits once (unless -p or -d).
//
//   gcc -O2 -o build/q4g gpu/q4g.c -l:libOpenCL.so.1 -lm
//   build/q4g [-n blocks] [-b batch] [-d dumpfile] [-p] [-r repeats] <id,id,...> <model part 1> <model part 2>
//     -n  load and run only the first n blocks (development; the logits are then meaningless)
//     -b  tokens per batch (default 128, up to 512)
//     -d  write q4asm's dump format (40-byte header, floats) for bench/dump_cmp.py
//     -p  wait after every stage and print where the time goes
//     -a  print the argmax of every position and its margin over the second (checks; slow)
//     -r  run the ids this many times, each from an empty state (timing)
//     -k  write the state after the ids as a file of kept conversations for `q4asm serve -k`
//     -M  the draft-block file the server is started with (it is part of the file's model id)
#define _GNU_SOURCE
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

// OpenCL through libOpenCL.so.1; the headers are not installed on the laptop.
typedef struct _p *cl_platform_id; typedef struct _d *cl_device_id; typedef struct _c *cl_context;
typedef struct _q *cl_command_queue; typedef struct _m *cl_mem; typedef struct _g *cl_program;
typedef struct _k *cl_kernel; typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong;
cl_int clGetPlatformIDs(cl_uint, cl_platform_id *, cl_uint *);
cl_int clGetDeviceIDs(cl_platform_id, cl_ulong, cl_uint, cl_device_id *, cl_uint *);
cl_context clCreateContext(const intptr_t *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
cl_command_queue clCreateCommandQueue(cl_context, cl_device_id, cl_ulong, cl_int *);
cl_mem clCreateBuffer(cl_context, cl_ulong, size_t, void *, cl_int *);
cl_program clCreateProgramWithSource(cl_context, cl_uint, const char **, const size_t *, cl_int *);
cl_int clBuildProgram(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
cl_int clGetProgramBuildInfo(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
cl_kernel clCreateKernel(cl_program, const char *, cl_int *);
cl_int clSetKernelArg(cl_kernel, cl_uint, size_t, const void *);
cl_int clEnqueueNDRangeKernel(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, void *, void *);
cl_int clEnqueueReadBuffer(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, void *, void *);
cl_int clGetDeviceInfo(cl_device_id, cl_uint, size_t, void *, size_t *);
cl_int clEnqueueCopyBuffer(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, cl_uint, void *, void *);
void *clEnqueueMapBuffer(cl_command_queue, cl_mem, cl_uint, cl_ulong, size_t, size_t, cl_uint, void *, void *, cl_int *);
cl_int clEnqueueUnmapMemObject(cl_command_queue, cl_mem, void *, cl_uint, void *, void *);
cl_int clEnqueueWriteBuffer(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *, cl_uint, void *, void *);
cl_int clFinish(cl_command_queue);
cl_int clFlush(cl_command_queue);
enum { CL_RW = 1, CL_RO = 4, CL_USE_HOST = 8, CL_COPY_HOST = 32 };

enum { TMAX = 1024, CTX = 16384, NCMAX = 2064, GEMAX = 16, NVOC = 248320 };
static int G = 16, GE = 4, FG = 4;                    // tokens per work item of an expert product, of a float product
static cl_context ctx; static cl_command_queue q; static cl_device_id dev;
static int T, TG, NG, prof, all; static FILE *dumpf;
static int opt_ple = 4, opt_rt = 2, NRF = 2; static cl_kernel k_f32w, k_f32h, k_f32x, k_f32n;   // opt_ple 4, opt_rt 2: f32n (NRF rows a work item)
static int opt_r2 = 2, G2 = 8, NR = 8; static cl_kernel k_q8p2, k_q8pn;   // opt_r2: 0 q8p, 1 q8p2, 2 q8pn (NR rows a work item)
static int opt_ss = 1, ss_valid; static cl_kernel k_hc_comb2, k_rss2; static cl_mem bSS;     // Q4G_SS: the stream norms from sums that hc_comb2 leaves
static int serve;                            // -S: after the first prompt the process stays, and takes further prompts from standard input
static cl_program prog0; static cl_kernel k_att_scn, k_kq6n;        // opt_k6 2: kq6n (two rows a work item)
static int opt_k6 = 0, opt_k5 = 0; static cl_kernel k_kq6a, k_kq5a, k_kq25a;      // development: other builds of the expert kernels (Q4G_K6OPT, Q4G_K5OPT), Q4G_AB=k6, k5
static int opt_sg = 1;     // passes of up to sgt tokens: Q8 products with the kernel for a row and 4 tokens
static double opt_wmin = 0; static int wstat; static long wst[2];   // Q4G_WMIN (lossy): experts under this weight are left out; Q4G_WSTAT counts them
static int opt_xm = 0; static int opt_extra = 0, opt_xq = 0;   // opt_xq: development, every Q8_0 quantisation outside the mixer runs twice (its cost = the most that fusing it into the kernel before it could save)
static int opt_gp = 1; static cl_kernel k_group2;
static int opt_en = 3, NRE = 4; static cl_kernel k_kqn4, k_kqn5;       // opt_en: kqn (NRE rows a work item) for 1 the Q5_K down product, 2 Q5_K gate and up, 4 Q4_K gate and up
static int opt_dc = 0, dc0 = 16; static cl_kernel k_dchp, k_delta_c; static cl_mem bDP;   // opt_dc: the delta rule in chunks of opt_dc tokens (Q4G_DC)
static int opt_dp = 3, opt_dl = 4, dl0 = 4; static cl_kernel k_dprep, k_delta_p[4], k_delta_l;   // opt_dl: delta_l with a column over opt_dl lanes (Q4G_DL; 0 = delta_r).
// 4 lanes built with 256 registers: 512 tokens 1.585 -> 1.35 s (2026-12-13; with 128 registers 15% slower than delta_r); perplexity 11.35 / 7.31
// against q4asm 11.31 / 7.36, inside the error; 8 lanes 1.45 s, 2 lanes 1.81 s
// opt_fuse: gate and up of an expert in one kernel: 1 for Q4_K stacks only (the fused Q5_K kernel runs out of registers
// and takes 315 ms for 16 blocks instead of 223), 2 for both
static int opt_fuse = 1, opt_d4 = 0, opt_g4 = 0, opt_att = 2, opt_mx = 1;      // development switches (Q4G_FUSE, Q4G_D4, Q4G_G4 = 0 turns one off)

static void die(const char *fmt, ...) { va_list ap; va_start(ap, fmt); fputs("q4g: ", stderr); vfprintf(stderr, fmt, ap); fputc('\n', stderr); exit(1); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// ---- GGUF ----------------------------------------------------------------------------------
typedef struct { char name[80]; uint32_t type, nd; uint64_t d[4], size; const uint8_t *data; } tens;
static tens tt[1024]; static int ntt;
enum { F32 = 0, F16 = 1, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ4_NL = 20, BF16 = 30 };
static uint64_t r64(const uint8_t **p) { uint64_t v; memcpy(&v, *p, 8); *p += 8; return v; }
static uint32_t r32(const uint8_t **p) { uint32_t v; memcpy(&v, *p, 4); *p += 4; return v; }
static void skip(const uint8_t **p, uint32_t t) {
    static const int sz[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (t == 8) { uint64_t n = r64(p); *p += n; }
    else if (t == 9) { uint32_t et = r32(p); uint64_t n = r64(p); if (et == 8 || et == 9) for (uint64_t i = 0; i < n; i++) skip(p, et); else *p += n * sz[et]; }
    else if (t < 13) *p += sz[t];
    else die("unknown metadata type %u", t);
}
static void gguf(const char *path) {
    int fd = open(path, O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st)) die("cannot open %s", path);
    // Q4G_FMAP (development): mapped private and writable, the form the driver may take as a buffer without a copy
    const uint8_t *m = getenv("Q4G_FMAP") ? mmap(0, st.st_size, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0) : mmap(0, st.st_size, PROT_READ, MAP_SHARED, fd, 0), *p = m;
    if (m == MAP_FAILED) die("cannot map %s", path);
    if (r32(&p) != 0x46554747) die("%s is not a GGUF file", path);
    r32(&p); uint64_t nt = r64(&p), nkv = r64(&p), align = 32; int first = ntt;
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl = r64(&p); const char *k = (const char *) p; p += kl; uint32_t t = r32(&p);
        if (kl == 17 && !memcmp(k, "general.alignment", 17) && t == 4) { const uint8_t *z = p; align = r32(&z); }
        skip(&p, t);
    }
    for (uint64_t i = 0; i < nt; i++) {
        tens *x = &tt[ntt++]; uint64_t nl = r64(&p);
        if (ntt > 1024 || nl >= sizeof x->name) die("tensor table");
        memcpy(x->name, p, nl); x->name[nl] = 0; p += nl; x->nd = r32(&p);
        uint64_t n = 1; for (uint32_t j = 0; j < x->nd; j++) { x->d[j] = r64(&p); n *= x->d[j]; }
        x->type = r32(&p); x->data = (const uint8_t *) r64(&p);
        int bb = x->type == F32 ? 4 : x->type == F16 || x->type == BF16 ? 2 : x->type == Q8_0 ? 34 : x->type == Q4_K ? 144 : x->type == Q5_K ? 176
               : x->type == Q6_K ? 210 : x->type == IQ4_NL ? 18 : 0, vb = x->type == F32 || x->type == F16 || x->type == BF16 ? 1 : x->type == Q8_0 || x->type == IQ4_NL ? 32 : 256;
        x->size = bb ? n / vb * bb : 0;
    }
    uint64_t base = ((uint64_t) (p - m) + align - 1) / align * align;
    for (int i = first; i < ntt; i++) tt[i].data = m + base + (uint64_t) tt[i].data;
}
static tens *find(const char *fmt, ...) {
    char name[96]; va_list ap; va_start(ap, fmt); vsnprintf(name, sizeof name, fmt, ap);
    for (int i = 0; i < ntt; i++) if (!strcmp(tt[i].name, name)) return &tt[i];
    die("the model has no tensor %s", name); return 0;
}

// ---- weights -------------------------------------------------------------------------------
static size_t pg(size_t n) { return (n + 4095) & ~(size_t) 4095; }
static size_t host_bytes;                    // the blocks are loaded by several threads
static int opt_thp = 0, opt_drop = 1;        // Q4G_THP=1 asks for huge pages for the weights: no faster, and loading takes twice as long
static void *amap(size_t n) { void *p = mmap(0, pg(n), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (p == MAP_FAILED) die("out of memory");
    if (opt_thp) madvise(p, pg(n), MADV_HUGEPAGE); __atomic_add_fetch(&host_bytes, pg(n), __ATOMIC_RELAXED); return p; }
static cl_mem hb[8192]; static size_t hbn[8192]; static int nhb;      // the weight buffers and their sizes, for the thread that has the GPU read them once
static cl_mem hostbuf(void *p, size_t n) { cl_int e; cl_mem m = clCreateBuffer(ctx, CL_RO | CL_USE_HOST, pg(n), p, &e); if (e) die("the driver refused a buffer of %zu bytes (%d)", n, e);
    int i = __atomic_fetch_add(&nhb, 1, __ATOMIC_SEQ_CST); if (i < 8192) { hbn[i] = pg(n); __atomic_store_n(&hb[i], m, __ATOMIC_SEQ_CST); } return m; }
static cl_mem rwbuf(size_t n) {              // zeroed
    cl_int e; cl_mem m = clCreateBuffer(ctx, CL_RW, n, 0, &e); if (e) die("buffer of %zu bytes (%d)", n, e);
    void *z = calloc(1, n); clEnqueueWriteBuffer(q, m, 1, 0, n, z, 0, 0, 0); free(z); return m;
}
// Q8_0 [n, rows] -> groups of 8 rows, word-aligned: per block of 32 the 8 rows' half scales
// (so that a kernel loads the scales of 8 rows at once), then the 8 rows of n int8.  The last
// group is filled up with rows of zeros.
static int opt_xl;
static cl_mem w_q8(tens *x) {
    if (x->type != Q8_0 || x->nd != 2 || x->d[0] % 64) die("%s: not a Q8_0 matrix this engine can repack", x->name);
    size_t n = x->d[0], rows = x->d[1], nb = n / 32, gb = opt_xl ? 9 * n : 16 * nb + 8 * n, ng = (rows + 7) / 8; uint8_t *dst = amap(ng * gb); const uint8_t *s = x->data;
    if (opt_xl) {                        // Q4G_XL: for q8xb, a group is [block][row] float scales, then [block][word][row] values
        for (size_t r = 0; r < rows; r++) { uint8_t *g = dst + r / 8 * gb; size_t ri = r % 8;
            for (size_t b = 0; b < nb; b++, s += 34) { _Float16 h; memcpy(&h, s, 2); float f = (float) h; memcpy(g + (b * 8 + ri) * 4, &f, 4);
                for (size_t j = 0; j < 8; j++) memcpy(g + 32 * nb + (b * 64 + j * 8 + ri) * 4, s + 2 + 4 * j, 4); } }
        return hostbuf(dst, ng * gb); }
    for (size_t r = 0; r < rows; r++) { uint8_t *g = dst + r / 8 * gb; size_t ri = r % 8;
        for (size_t b = 0; b < nb; b++, s += 34) { memcpy(g + (b * 8 + ri) * 2, s, 2); memcpy(g + 16 * nb + ri * n + 32 * b, s + 2, 32); } }
    return hostbuf(dst, ng * gb);
}
// The pages of the file that were copied are let go: they would only wait to be reclaimed.
static void drop(tens *x) { uintptr_t a = ((uintptr_t) x->data + 4095) & ~(uintptr_t) 4095, e = ((uintptr_t) x->data + x->size) & ~(uintptr_t) 4095; if (opt_drop && e > a) madvise((void *) a, e - a, MADV_DONTNEED); }
// Q6_K blocks of 210 bytes -> 212, so that every block starts on a word.
static cl_mem w_k6(tens *x) { size_t nb = x->size / 210; uint8_t *dst = amap(nb * 212);
    for (size_t i = 0; i < nb; i++) memcpy(dst + i * 212, x->data + i * 210, 210);
    drop(x); return hostbuf(dst, nb * 212); }
// Q4G_XE: a Q4_K or Q5_K expert stack in the layout of kqx: per expert, group of 8 rows and block of 256 weights,
// the block's words [word][row] (the same size as in the file: 1152 or 1408 bytes for 8 rows, whole cache lines).
static int opt_xe;
static cl_mem w_kx(tens *x) { int five = x->type != Q4_K; size_t bsz = five ? 176 : 144, xw = five ? 44 : 36, n = x->d[0], rows = x->d[1], ne = x->d[2], nk = n / 256;
    if (x->nd != 3 || rows % 8 || x->size != ne * rows * nk * bsz) die("%s: not an expert stack this engine can lay out for kqx", x->name);
    uint32_t *dst = amap(ne * rows * nk * xw * 4);
    for (size_t e = 0; e < ne; e++) for (size_t r = 0; r < rows; r++) for (size_t b = 0; b < nk; b++) {
        const uint8_t *s = x->data + ((e * rows + r) * nk + b) * bsz; uint32_t *g = dst + ((e * (rows / 8) + r / 8) * nk + b) * xw * 8 + r % 8;
        for (size_t c = 0; c < xw; c++) memcpy(&g[c * 8], s + 4 * c, 4); }
    drop(x); return hostbuf(dst, ne * rows * nk * xw * 4); }
// Q4G_XE & 4: a Q6_K stack for kq6x: per expert, group of 8 rows and block, the block's 53 words (low nibbles, high bit pairs, scales, d) [word][row].
static cl_mem w_k6x(tens *x) { size_t n = x->d[0], rows = x->d[1], ne = x->d[2], nk = n / 256;
    if (x->nd != 3 || rows % 8 || x->size != ne * rows * nk * 210) die("%s: not an expert stack this engine can lay out for kq6x", x->name);
    uint32_t *dst = amap(ne * rows * nk * 212);
    for (size_t e = 0; e < ne; e++) for (size_t r = 0; r < rows; r++) for (size_t b = 0; b < nk; b++) {
        const uint8_t *s = x->data + ((e * rows + r) * nk + b) * 210; uint32_t *g = dst + ((e * (rows / 8) + r / 8) * nk + b) * 53 * 8 + r % 8;
        for (size_t c = 0; c < 52; c++) memcpy(&g[c * 8], s + 4 * c, 4);
        uint16_t h; memcpy(&h, s + 208, 2); g[52 * 8] = h; }
    drop(x); return hostbuf(dst, ne * rows * nk * 212); }
static cl_mem w_raw(tens *x) { void *dst = amap(x->size); memcpy(dst, x->data, x->size); drop(x); return hostbuf(dst, x->size); }
static float *t_f32(tens *x, size_t *count) {
    size_t n = 1; for (uint32_t j = 0; j < x->nd; j++) n *= x->d[j];
    float *f = malloc(n * 4); if (count) *count = n;
    if (x->type == F32) memcpy(f, x->data, n * 4);
    else if (x->type == F16) for (size_t i = 0; i < n; i++) { _Float16 h; memcpy(&h, x->data + 2 * i, 2); f[i] = (float) h; }
    else if (x->type == BF16) for (size_t i = 0; i < n; i++) { uint16_t h; memcpy(&h, x->data + 2 * i, 2); uint32_t u = (uint32_t) h << 16; memcpy(&f[i], &u, 4); }
    else die("%s: not a float tensor", x->name);
    return f;
}
static cl_mem fbuf(const float *f, size_t n) { cl_int e; cl_mem m = clCreateBuffer(ctx, CL_RO | CL_COPY_HOST, n * 4, (void *) f, &e); if (e) die("buffer (%d)", e); return m; }
static uint16_t f2h(float f) { uint32_t u; memcpy(&u, &f, 4); uint32_t s = u >> 16 & 0x8000, m = u & 0x7fffff; int e = (int) (u >> 23 & 255) - 127 + 15;
    if (e >= 31) return s | 0x7c00; if (e <= 0) { if (e < -10) return s; m |= 0x800000; return s | (m >> (14 - e)); } return s | e << 10 | m >> 13; }
static float h2f(uint16_t h) { int e = h >> 10 & 31; uint32_t m = h & 1023; float v = e ? ldexpf((float) (m | 1024), e - 25) : ldexpf((float) m, -24); return h & 0x8000 ? -v : v; }
// a float tensor as halves; reports how many values the conversion changes
static cl_mem w_half(tens *x) { size_t n; float *f = t_f32(x, &n); uint16_t *h = malloc(n * 2); size_t bad = 0;
    for (size_t i = 0; i < n; i++) { h[i] = f2h(f[i]); if (h2f(h[i]) != f[i]) bad++; }
    printf("q4g: %s as halves: %zu of %zu values change\n", x->name, bad, n);
    cl_int e; cl_mem m = clCreateBuffer(ctx, CL_RO | CL_COPY_HOST, n * 2, h, &e); if (e) die("buffer (%d)", e); free(f); free(h); return m; }
static cl_mem w_f32(tens *x) { size_t n; float *f = t_f32(x, &n); cl_mem m = fbuf(f, n); free(f); return m; }
// conv weights [4, 8192] (flat k + 4c) -> [k][8192]
static cl_mem w_conv(tens *x) { size_t n; float *f = t_f32(x, &n), *g = malloc(n * 4);
    for (int c = 0; c < 8192; c++) for (int k = 0; k < 4; k++) g[k * 8192 + c] = f[k + 4 * c];
    cl_mem m = fbuf(g, n); free(f); free(g); return m; }

static cl_kernel k_kq4, k_kq5, k_kq6, k_kq24, k_kq25, k_kqx4, k_kqx5, k_kq6x;
typedef struct {
    int lin, xg, xd;                                             // xg, xd: the gate/up and the down stacks are in the layout of kqx (Q4G_XE)
    cl_mem an, adi, aup, fn, fdi, fup, router, eg, eu, ed, sg, su, sd;
    cl_kernel kg, kd, kg2;                                       // the expert kernels for this block's formats
    cl_mem qkvg, ba, conv, dtb, ssa, snorm, sout, S, CW;      // linear attention
    cl_mem aq, ak, av, ao, qnorm, knorm, Kc, Vc;              // full attention
    cl_mem ikp, iqp, ikn, iqn, Kr, Pk; float *iknorm;                            // indexer: key projection, raw keys [CTX][128], norm gamma
} blk;
static blk B[40]; static int NB = 40;
static cl_mem ple_keyh, ple_valueh, ple_key, ple_value, ple_nk, ple_nq, ple_nc, ple_conv, PH, o_norm, o_down, o_up, o_w;
static tens *t_embd, *t_ple; static int blk0;
static void args(cl_kernel k, const char *f, ...); static void run(cl_kernel k, size_t g0, size_t g1);
static cl_kernel k_touch, k_msum; static cl_mem b_touch; static int pin_done, opt_pin = 0;      // opt_pin 2: every byte is read, not just the first word
static void *pin_thread(void *arg) { (void) arg;
    for (int i = 0;;) { int n = __atomic_load_n(&nhb, __ATOMIC_SEQ_CST); if (n > 8192) n = 8192;
        cl_mem m = i < n ? __atomic_load_n(&hb[i], __ATOMIC_SEQ_CST) : 0;
        if (m) { if (opt_pin == 2) { args(k_msum, "mm", m, b_touch); run(k_msum, hbn[i] / 4096, 0); } else { args(k_touch, "mm", m, b_touch); run(k_touch, 1, 0); } clFlush(q); i++; continue; }
        if (__atomic_load_n(&pin_done, __ATOMIC_SEQ_CST) && i >= n) break;
        struct timespec ts = { 0, 2000000 }; nanosleep(&ts, 0); }
    return 0; }
static void load_block(int il);
static int load_next;
static void *load_thread(void *arg) { (void) arg; for (;;) { int il = __atomic_fetch_add(&load_next, 1, __ATOMIC_RELAXED); if (il >= NB) return 0; load_block(il); } }

// The kernel is asked to read the experts of block il + ahead while this block is copied: the
// copy then waits less for the disk (Q4G_AHEAD, 0 = no request).
static int opt_ahead = 1;
static void ahead(int il) {
    static const char *nm[3] = { "blk.%d.ffn_gate_exps.weight", "blk.%d.ffn_up_exps.weight", "blk.%d.ffn_down_exps.weight" };
    if (!opt_ahead || il + blk0 >= 40 || il >= NB) return;
    for (int i = 0; i < 3; i++) { tens *x = find(nm[i], il + blk0); uintptr_t a = (uintptr_t) x->data & ~(uintptr_t) 4095; madvise((void *) a, pg(x->size + ((uintptr_t) x->data - a)), MADV_WILLNEED); }
}
static void load_block(int il) {
    blk *b = &B[il]; b->lin = il % 4 != 3;
    if (il == 0) for (int i = 0; i < opt_ahead; i++) ahead(i);
    ahead(il + opt_ahead);
#define WP(n) find("blk.%d." n ".weight", il)
#define W(n) find("blk.%d." n ".weight", il + blk0)      // Q4G_BLK0 (development): block il of the pass is block il + blk0 of the file, to time the later blocks (wrong results)
    b->an = w_f32(W("hc_attn_norm")); b->adi = w_q8(W("hc_attn_down_inject")); b->aup = w_q8(W("hc_attn_up"));
    b->fn = w_f32(W("hc_ffn_norm")); b->fdi = w_q8(W("hc_ffn_down_inject")); b->fup = w_q8(W("hc_ffn_up"));
    float *r = malloc(257 * 2048 * 4), *a = t_f32(W("ffn_gate_inp"), 0), *s = t_f32(W("ffn_gate_inp_shexp"), 0);
    memcpy(r, a, 256 * 2048 * 4); memcpy(r + 256 * 2048, s, 2048 * 4); b->router = fbuf(r, 257 * 2048); free(r); free(a); free(s);
    tens *g = W("ffn_gate_exps"), *u = W("ffn_up_exps"), *d = W("ffn_down_exps");
    if (g->type != u->type || (g->type != Q4_K && g->type != Q5_K) || (d->type != Q5_K && d->type != Q6_K)) die("block %d: expert formats this engine has no kernel for", il);
    if (getenv("Q4G_TYPES")) fprintf(stderr, "block %d: gate/up %s, down %s\n", il + blk0, g->type == Q4_K ? "Q4_K" : "Q5_K", d->type == Q6_K ? "Q6_K" : "Q5_K");
    b->xg = opt_xe & 1; b->xd = d->type == Q6_K ? (opt_xe & 4) != 0 : (opt_xe & 2) != 0;
    b->eg = b->xg ? w_kx(g) : w_raw(g); b->eu = b->xg ? w_kx(u) : w_raw(u); b->ed = d->type == Q6_K ? (b->xd ? w_k6x(d) : w_k6(d)) : b->xd ? w_kx(d) : w_raw(d);
    b->kg = g->type == Q4_K ? k_kq4 : k_kq5; b->kg2 = g->type == Q4_K ? k_kq24 : k_kq25; b->kd = d->type == Q6_K ? k_kq6 : k_kq5;
    if (b->xg) b->kg = g->type == Q4_K ? k_kqx4 : k_kqx5; if (b->xd) b->kd = d->type == Q6_K ? k_kq6x : k_kqx5;
    b->sg = w_q8(W("ffn_gate_shexp")); b->su = w_q8(W("ffn_up_shexp")); b->sd = w_q8(W("ffn_down_shexp"));
    if (b->lin) {
        b->qkvg = w_q8(W("attn_qkv_gate")); b->ba = w_q8(W("ssm_beta_alpha")); b->conv = w_conv(W("ssm_conv1d"));
        b->dtb = w_f32(find("blk.%d.ssm_dt.bias", il)); b->ssa = w_f32(find("blk.%d.ssm_a", il));
        b->snorm = w_f32(W("ssm_norm")); b->sout = w_q8(W("ssm_out"));
        b->S = rwbuf(32 * 128 * 128 * 4); b->CW = rwbuf(3 * 8192 * 4);
    } else {
        b->aq = w_q8(W("attn_q")); b->ak = w_q8(W("attn_k")); b->av = w_q8(W("attn_v")); b->ao = w_q8(W("attn_output"));
        b->qnorm = w_f32(W("attn_q_norm")); b->knorm = w_f32(W("attn_k_norm"));
        b->Kc = rwbuf((size_t) CTX * 512 * 2); b->Vc = rwbuf((size_t) CTX * 512 * 2);
        b->ikp = w_f32(W("indexer.k_proj")); b->iknorm = t_f32(W("indexer.k_norm"), 0); b->Kr = rwbuf((size_t) CTX * 128 * 4);
        b->iqp = w_f32(W("indexer.q_proj")); b->ikn = w_f32(W("indexer.k_norm")); b->iqn = w_f32(W("indexer.q_norm")); b->Pk = rwbuf((size_t) CTX / 4 * 128 * 4);
    }
    if (il == 1) {
        ple_key = w_f32(WP("ple_key")); if (opt_ple == 2 || getenv("Q4G_AB")) { ple_keyh = w_half(WP("ple_key")); ple_valueh = w_half(WP("ple_value")); } ple_value = w_f32(WP("ple_value")); ple_nk = w_f32(WP("ple_norm_key"));
        ple_nq = w_f32(WP("ple_norm_query")); ple_nc = w_f32(WP("ple_norm_conv")); ple_conv = w_conv(WP("ple_conv1d")); PH = rwbuf(9 * 8192 * 4);
    }
#undef W
}

// ---- kernels -------------------------------------------------------------------------------
static cl_kernel k_q80, k_q8k, k_q8p, k_f32p, k_kq4, k_kq5, k_kq6, k_q6k, k_rmsn, k_hc_mix, k_hc_comb, k_conv4, k_win_upd, k_delta,
                 k_rope, k_st16, k_att_sc, k_att_sm, k_att_out, k_ipool, k_iscore, k_isel, k_kq24, k_kq25, k_q8p4, k_delta4, k_att_sc2, k_rss, k_q80n, k_hc_mix2, k_route, k_group, k_ffn_sum, k_ple_gate, k_ple_gv;
// Q4G_IFPALL=1 (development): -cl-no-subgroup-ifp for every program (no gain measured, see NOIFP in main).
static cl_program build(const char *src, const char *opt0) {
    static char opt[1024]; snprintf(opt, sizeof opt, "%s%s", opt0, getenv("Q4G_IFPALL") && atoi(getenv("Q4G_IFPALL")) ? " -cl-no-subgroup-ifp" : "");
    cl_int e; cl_program p = clCreateProgramWithSource(ctx, 1, &src, 0, &e);
    if (clBuildProgram(p, 1, &dev, opt, 0, 0)) { static char log[1 << 18]; clGetProgramBuildInfo(p, dev, 0x1183, sizeof log, log, 0); fputs(log, stderr); die("the kernels did not compile"); }
    return p;
}
static cl_kernel kern(cl_program p, const char *name) { cl_int e; cl_kernel k = clCreateKernel(p, name, &e); if (e) die("no kernel %s (%d)", name, e); return k; }
// Set the arguments of a kernel: per letter m a buffer, i an int, f a float.
static void args(cl_kernel k, const char *f, ...) {
    va_list ap; va_start(ap, f); cl_int e = 0;
    for (int i = 0; f[i] && !e; i++) {
        if (f[i] == 'm') { cl_mem m = va_arg(ap, cl_mem); e = clSetKernelArg(k, i, sizeof m, &m); }
        else if (f[i] == 'i') { cl_int v = va_arg(ap, int); e = clSetKernelArg(k, i, 4, &v); }
        else { float v = (float) va_arg(ap, double); e = clSetKernelArg(k, i, 4, &v); }
        if (e) die("kernel argument %d (%d)", i, e);
    }
    va_end(ap);
}
static void run(cl_kernel k, size_t g0, size_t g1) { size_t g[2] = { g0, g1 }; cl_int e = clEnqueueNDRangeKernel(q, k, g1 ? 2 : 1, 0, g, 0, 0, 0, 0); if (e) die("enqueue (%d)", e); }

// A product in blocks of rows (Q4G_RB, Q4G_RBF = kilobytes of weights per block for the Q8
// and the float products, 0 = no blocks): the rows of a block stay in the GPU's cache while
// the token groups go over them.  ai: the index of the kernel's arguments rb and tg.
// Q4G_ENQ=1: one range per block instead of one range in block order.
static int opt_rb = 4096, opt_rbf = 1024, opt_enq = 0;
static void runk(cl_kernel k, size_t g0, size_t g1, size_t rowbytes, int kb, int ai) {
    size_t nr = kb ? (size_t) kb * 1024 / rowbytes : g0; if (nr < 16) nr = 16; nr &= ~(size_t) 15; if (nr > g0) nr = g0;
    cl_int rb = opt_enq ? (cl_int) g0 : (cl_int) nr, tg = (cl_int) g1; size_t nblk = (g0 + nr - 1) / nr;
    if (clSetKernelArg(k, ai, 4, &rb) || clSetKernelArg(k, ai + 1, 4, &tg)) die("kernel arguments rb, tg");
    if (!opt_enq || nblk == 1) { run(k, nr, g1 * nblk); return; }
    for (size_t r0 = 0; r0 < g0; r0 += nr) { size_t off[2] = { r0, 0 }, g[2] = { g0 - r0 < nr ? g0 - r0 : nr, g1 };
        cl_int e = clEnqueueNDRangeKernel(q, k, 2, off, g, 0, 0, 0, 0); if (e) die("enqueue (%d)", e); }
}
static void runc(cl_kernel k, size_t g0, size_t g1, size_t rowbytes) { runk(k, g0, g1, rowbytes, opt_rb, 9); }

// ---- profile and dump ----------------------------------------------------------------------
static struct { const char *name; double s; } st[64]; static int nst, cur = -1; static double tlast;
static void stage(const char *name) {
    if (!prof) return;
    clFinish(q); double t = now(); if (cur >= 0) st[cur].s += t - tlast;
    for (cur = 0; cur < nst && strcmp(st[cur].name, name); cur++);
    if (cur == nst) { st[nst].name = name; st[nst++].s = 0; }
    tlast = now();
}
static int pos0; static float *dtmp;
static void dump(const char *name, int il, int half, cl_mem buf, int base, int stride, int n) {
    if (!dumpf) return;
    clFinish(q);
    if (clEnqueueReadBuffer(q, buf, 1, 0, (size_t) T * stride * 4, dtmp, 0, 0, 0)) die("dump read %s", name);
    for (int t = 0; t < T; t++) {
        char h[40] = {0}; strncpy(h, name, 23); int32_t v[4] = { il, half, pos0 + t, n }; memcpy(h + 24, v, 16);
        fwrite(h, 1, 40, dumpf); fwrite(dtmp + (size_t) t * stride + base, 4, n, dumpf);
    }
}

// ---- the pass ------------------------------------------------------------------------------
static cl_mem bR, bXn, bLi, bAq, bAd, bGate, bX, bPz, bCv, bQk, bBa, bDo, bOn, bA, bKf, bVf, bQn, bKn, bOf,
              bLg, bSc, bSc2, bIdx, bNsel, bIq, bSel, bWt, bSlot, bGrp, bAq2, bAd2, bBs2, bGt, bUp, bAq3, bAd3, bBs3, bEx, bSg, bSu, bSh, bF, bPle, bG4, bG4x, bLogits;
#define EPSF 1e-6

// A Q8 product bAq, bAd -> y with one of the kernels: 0 q8p (a row, 16 tokens), 1 q8p with 4
// tokens, 2 q8pn (NR rows, G2 tokens), 3 q8pn of a second shape (NRm rows, G2m tokens), 4 q8p2.
static int NRm = 2, G2m = 8, opt_dnk = -1, opt_upk = -1; static cl_kernel k_q8pm, k_q8p1, k_q8x; static cl_kernel k_q8xb; static int opt_x8 = 0, XNA = 4, x8t = 97, x8n = 2048, x8r = 0;   // opt_x8: Q8 products of passes of x8t tokens or more with the XMX kernel q8x (8 * XNA tokens a work item)
static void q8prod(int kind, cl_mem w, cl_mem y, int yts, int n, int rows) {
    if (opt_xl) kind = 7; if (kind == 6 && (n < x8n || rows < x8r)) kind = 2;      // the XMX kernel only for wide products (measured)
    cl_kernel k = kind == 7 ? k_q8xb : kind == 6 ? k_q8x : kind == 5 ? k_q8p1 : kind == 0 ? k_q8p : kind == 1 ? k_q8p4 : kind == 2 ? k_q8pn : kind == 3 ? k_q8pm : k_q8p2;
    int nr = kind == 2 ? NR : kind == 3 ? NRm : kind == 4 ? 2 : 1, g = kind >= 6 ? 8 * XNA : kind == 5 ? 1 : kind == 0 ? G : kind == 1 ? 4 : kind == 3 ? G2m : G2;
    args(k, "mmmmiiiii", w, bAq, bAd, y, 0, yts, n, T, rows); runk(k, kind >= 6 ? (size_t) ((rows + 7) & ~7) : (size_t) (rows + nr - 1) / nr, (T + g - 1) / g, (size_t) nr * n * (opt_xl ? 18 : 17) / 16, opt_rb, 9);
}
static int sgk = 1;                // development (Q4G_SGK): the kernel of small passes, 1 a row and 4 tokens, 3 the second shape of q8pn (Q4G_NRM, Q4G_G2M)
static int sgt2 = 96;               // passes of sgt + 1 to sgt2 tokens: q8pn with 2 rows and 8 tokens (NRm, G2m); 5.7% and 7.0% faster at 64 and 96 tokens, 5.5% slower at 128
static int sgt = 48, sg1 = 0;     // measured 2026-12-12: 30% faster at 1-8 tokens, 13-20% at 12-24, 6% at 32, 2.5% at 48, 8% slower at 64; the one-token kernel (sg1) is no faster
static int q8kind(void) { return opt_x8 && k_q8x && T >= x8t ? 6 : opt_sg && T == 1 && sg1 ? 5 : opt_sg && T <= sgt ? sgk : opt_sg && T <= sgt2 ? 3 : opt_r2 == 2 ? 2 : opt_r2 == 1 ? 4 : opt_g4 ? 1 : 0; }

// 3.1: bR -> out (2048 per token) and bLi (the raw sums of the 260 rows).
static void mix(cl_mem norm, cl_mem di, cl_mem up, cl_mem out, int head) {
    int rows = head ? 256 : 260, fused = opt_mx && (!dumpf || getenv("Q4G_DUMPMX"));   // a dump shows the normed streams, which the fused path does not form
    if (fused) {
        if (opt_ss && ss_valid) { args(k_rss2, "mm", bSS, bG4x); run(k_rss2, 4, T); } else { args(k_rss, "mm", bR, bG4x); run(k_rss, 4, T); }
        args(k_q80n, "mmmmm", bR, norm, bG4x, bAq, bAd); run(k_q80n, 256, T);
        if (opt_xm & 1) run(k_q80n, 256, T); if ((opt_xm & 8) && opt_ss && ss_valid) { run(k_rss2, 4, T); }   // development: the mixer's own kernels once more (what fusing them further could save at most)
    } else {
        args(k_rmsn, "miiimiiimiiiff", bR, 0, 8192, 2048, bXn, 0, 8192, 2048, norm, 2048, 1, 2048, EPSF, 1.0); run(k_rmsn, 4, T);
        args(k_q80, "miimiiiimm", bXn, 0, 8192, bXn, 0, 0, 0, 8192, bAq, bAd); run(k_q80, 256, T);
    }
    stage("mixer: down");
    q8prod(opt_dnk >= 0 ? opt_dnk : q8kind(), di, bLi, 260, 8192, rows);
    stage("mixer: up");
    args(k_q80, "miimiiiimm", bLi, 0, 260, bLi, 0, 0, 1, 256, bAq, bAd); run(k_q80, 8, T); if (opt_xm & 2) run(k_q80, 8, T);
    q8prod(opt_upk >= 0 ? opt_upk : q8kind(), up, bGate, 8192, 256, 8192);
    stage("mixer: gate");
    if (fused) { args(k_hc_mix2, "mmmmm", bR, norm, bG4x, bGate, out); run(k_hc_mix2, 128, T); if (opt_xm & 4) run(k_hc_mix2, 128, T); }
    else { args(k_hc_mix, "mmm", bXn, bGate, out); run(k_hc_mix, 128, T); }
}
static void prod(cl_mem w, cl_mem y, int yts, int n, int rows) { q8prod(opt_g4 && rows <= 512 && opt_r2 != 2 ? 1 : q8kind(), w, y, yts, n, rows); }
static void quant(cl_mem src, int sts, cl_mem src2, int s2base, int s2ts, int op, int n) {
    args(k_q80, "miimiiiimm", src, 0, sts, src2, s2base, s2ts, op, n, bAq, bAd); run(k_q80, n / 32, T); if (opt_xq) run(k_q80, n / 32, T);
}


// Development: dequantize one row of n values of a Q4_K or Q5_K tensor (ggml's formulas).
static void deq_k(const uint8_t *p, int type, int n, float *y) {
    for (int b = 0; b < n / 256; b++, p += type == Q4_K ? 144 : 176, y += 256) {
        _Float16 hd, hm; memcpy(&hd, p, 2); memcpy(&hm, p + 2, 2); const uint8_t *sc = p + 4, *qh = p + 16, *qs = type == Q4_K ? p + 16 : p + 48;
        for (int j = 0; j < 8; j++) {
            int s_ = j < 4 ? sc[j] & 63 : (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4), m_ = j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            for (int l = 0; l < 32; l++) { int qv = j & 1 ? qs[32 * (j / 2) + l] >> 4 : qs[32 * (j / 2) + l] & 15;
                if (type == Q5_K && (qh[l] >> j & 1)) qv += 16;
                y[32 * j + l] = (float) hd * s_ * qv - (float) hm * m_; }
        }
    }
}
// Development (Q4G_TRUE=1, blocks whose experts are Q4_K / Q4_K / Q5_K): the experts' part of
// token t in float arithmetic, weights dequantized, activations not quantized.
static void moe_true(int il, int t, const float *x, const int32_t *sel, const float *wt, float *mo) {
    tens *g = find("blk.%d.ffn_gate_exps.weight", il), *u = find("blk.%d.ffn_up_exps.weight", il), *d = find("blk.%d.ffn_down_exps.weight", il);
    static float row[2048], hh[512]; memset(mo, 0, 2048 * 4);
    for (int k = 0; k < 8; k++) { int e = sel[t * 8 + k];
        for (int r = 0; r < 512; r++) { double a = 0, b = 0;
            deq_k(g->data + ((size_t) e * 512 + r) * 1152, Q4_K, 2048, row); for (int i = 0; i < 2048; i++) a += row[i] * (double) x[t * 2048 + i];
            deq_k(u->data + ((size_t) e * 512 + r) * 1152, Q4_K, 2048, row); for (int i = 0; i < 2048; i++) b += row[i] * (double) x[t * 2048 + i];
            hh[r] = (float) (a / (1 + exp(-a)) * b); }
        for (int r = 0; r < 2048; r++) { double a = 0; deq_k(d->data + ((size_t) e * 2048 + r) * 352, Q5_K, 512, row);
            for (int i = 0; i < 512; i++) a += row[i] * (double) hh[i];
            mo[r] += wt[t * 8 + k] * (float) a; }
    }
}

// Development check (Q4G_CHECK=1): the gate product of the first group of block il against the
// same sums formed here from the file's bytes, and against the product with the float activation.
static void check_kq(int il) {
    static int8_t aq[TMAX * 2048]; static float ad[TMAX * 8], gt[TMAX * 8 * 512], x[TMAX * 2048]; static int16_t bs[TMAX * 128]; static int32_t grp[(TMAX * 8 + 256) * (GEMAX + 3)];
    clFinish(q);
    clEnqueueReadBuffer(q, bAq2, 1, 0, T * 2048, aq, 0, 0, 0); clEnqueueReadBuffer(q, bAd2, 1, 0, T * 8 * 4, ad, 0, 0, 0);
    clEnqueueReadBuffer(q, bBs2, 1, 0, T * 128 * 2, bs, 0, 0, 0); clEnqueueReadBuffer(q, bGrp, 1, 0, sizeof grp, grp, 0, 0, 0);
    clEnqueueReadBuffer(q, bGt, 1, 0, (size_t) T * 8 * 512 * 4, gt, 0, 0, 0); clEnqueueReadBuffer(q, bX, 1, 0, (size_t) T * 2048 * 4, x, 0, 0, 0);
    tens *g = find("blk.%d.ffn_gate_exps.weight", il);
    double e1 = 0, e2 = 0, nn = 0;
    for (int gi = 0; gi < 3; gi++) { int *gp = grp + gi * (GE + 3), e = gp[0], tk = gp[3], slot = gp[2]; if (!gp[1]) continue;
      for (int r = 0; r < 512; r++) {
        const uint8_t *p = g->data + ((size_t) e * 512 + r) * 1152; float acc = 0, facc = 0;
        for (int b = 0; b < 8; b++, p += 144) {
            _Float16 hd, hm; memcpy(&hd, p, 2); memcpy(&hm, p + 2, 2); const uint8_t *sc = p + 4, *qs = p + 16; int si = 0, sm = 0;
            for (int j = 0; j < 8; j++) {
                int s_ = j < 4 ? sc[j] & 63 : (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4), m_ = j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
                int d32 = 0;
                for (int l = 0; l < 32; l++) { int qv = j & 1 ? qs[32 * (j / 2) + l] >> 4 : qs[32 * (j / 2) + l] & 15;
                    d32 += qv * aq[tk * 2048 + b * 256 + 32 * j + l];
                    facc += ((float) hd * s_ * qv - (float) hm * m_) * x[tk * 2048 + b * 256 + 32 * j + l]; }
                si += s_ * d32; sm += m_ * (bs[tk * 128 + b * 16 + 2 * j] + bs[tk * 128 + b * 16 + 2 * j + 1]);
            }
            acc += ad[tk * 8 + b] * ((float) hd * si - (float) hm * sm);
        }
        float k = gt[(size_t) slot * 512 + r];
        e1 += (k - acc) * (double) (k - acc); e2 += (k - facc) * (double) (k - facc); nn += facc * (double) facc;
      } }
    fprintf(stderr, "check block %d gate: kernel against host integer sums %.2e, against float activations %.2e (relative L2)\n", il, sqrt(e1 / nn), sqrt(e2 / nn));
}

// -a: the argmax of a position, its margin over the second, and -log p of the token that follows.
static void report(int pos, const float *lg, int next) {
    int best = 0; for (int i = 1; i < NVOC; i++) if (lg[i] > lg[best]) best = i;
    float second = -1e30f; double se = 0;
    for (int i = 0; i < NVOC; i++) { if (i != best && lg[i] > second) second = lg[i]; se += exp((double) lg[i] - lg[best]); }
    printf("pos %d: argmax %d margin %.3f", pos, best, lg[best] - second);
    if (next >= 0) printf(" nll %.4f", log(se) - ((double) lg[next] - lg[best]));
    putchar('\n');
}

// ---- the delta rule on the CPU (Q4G_CD=1, off by default: no faster) -------------------------
// The GPU runs this stage at a tenth of its arithmetic rate: a column's steps wait for one
// another and every step loads its key and query again.  The CPU's cores do the 32 heads of
// a block in parallel with everything in their own caches, and work that only computes does
// not slow the GPU (8 busy threads: no change in a pass).  The sums are formed as in the
// kernel delta_r (16 partial sums, no fused multiply-add), so the results are the same bits.
// Measured: 9.4 ms a block on 12 threads (47 ms on one) plus 1 ms of copies, against 8.4 ms
// for the kernel: a pass is 6% slower with it.
static int opt_cd = 0, cd_nt = 12, cd_T, cd_next, cd_gen, cd_left; static pthread_mutex_t cd_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cd_go = PTHREAD_COND_INITIALIZER, cd_done = PTHREAD_COND_INITIALIZER;
static float *cd_st; static const float *cd_ba, *cd_qk, *cd_cv; static float *cd_out;
__attribute__((target("avx2"))) static inline float cd_sum16(__m256 lo, __m256 hi) {
    __m256 a = _mm256_add_ps(lo, hi); __m128 b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    __m128 c = _mm_add_ps(b, _mm_movehl_ps(b, b)); return _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps(c, c, 1)));
}
// Blocks of CDB tokens, and within a block column after column: a column (512 bytes) and the
// keys and queries of the block stay in the first-level cache.  A column still goes through
// its tokens in order.
enum { CDB = 16 };
static int cd_fast;                          // Q4G_CD=2: four chains of sums instead of two (faster, not the kernel's rounding)
__attribute__((target("avx2"))) static void cd_head(int unit) {
    int hv = unit >> 3, j0 = (unit & 7) * 16, hk = hv & 15;      // a unit of work: 16 columns of a head
    for (int tb = 0; tb < cd_T; tb += CDB) { int te = tb + CDB < cd_T ? tb + CDB : cd_T;
        for (int j = j0; j < j0 + 16; j++) { float *sp = cd_st + ((size_t) hv * 128 + j) * 128;
            __m256 s0 = _mm256_loadu_ps(sp), s1 = _mm256_loadu_ps(sp + 8), s2 = _mm256_loadu_ps(sp + 16), s3 = _mm256_loadu_ps(sp + 24), s4 = _mm256_loadu_ps(sp + 32), s5 = _mm256_loadu_ps(sp + 40), s6 = _mm256_loadu_ps(sp + 48), s7 = _mm256_loadu_ps(sp + 56),
                   s8 = _mm256_loadu_ps(sp + 64), s9 = _mm256_loadu_ps(sp + 72), sa = _mm256_loadu_ps(sp + 80), sb = _mm256_loadu_ps(sp + 88), sc = _mm256_loadu_ps(sp + 96), sd = _mm256_loadu_ps(sp + 104), se = _mm256_loadu_ps(sp + 112), sf = _mm256_loadu_ps(sp + 120);
            for (int t = tb; t < te; t++) {
                float beta = cd_ba[t * 64 + hv], dec = cd_ba[t * 64 + 32 + hv];
                const float *q = cd_qk + (size_t) t * 4096 + hk * 128, *k = q + 2048;
#define CK(m) _mm256_loadu_ps(k + 8 * m)
#define CQ(m) _mm256_loadu_ps(q + 8 * m)
#define M(a, b) _mm256_mul_ps(a, b)
#define A(a, b) _mm256_add_ps(a, b)
                // 16 partial sums: lo holds elements 0-7 of every 16, hi elements 8-15, added in the order of the chunks
                __m256 lo, hi;
                if (cd_fast) { lo = A(A(A(A(M(s0, CK(0)), M(s2, CK(2))), M(s4, CK(4))), M(s6, CK(6))), A(A(A(M(s8, CK(8)), M(sa, CK(10))), M(sc, CK(12))), M(se, CK(14))));
                    hi = A(A(A(A(M(s1, CK(1)), M(s3, CK(3))), M(s5, CK(5))), M(s7, CK(7))), A(A(A(M(s9, CK(9)), M(sb, CK(11))), M(sd, CK(13))), M(sf, CK(15)))); } else {
                lo = A(A(A(A(A(A(A(M(s0, CK(0)), M(s2, CK(2))), M(s4, CK(4))), M(s6, CK(6))), M(s8, CK(8))), M(sa, CK(10))), M(sc, CK(12))), M(se, CK(14)));
                hi = A(A(A(A(A(A(A(M(s1, CK(1)), M(s3, CK(3))), M(s5, CK(5))), M(s7, CK(7))), M(s9, CK(9))), M(sb, CK(11))), M(sd, CK(13))), M(sf, CK(15))); }
                float dl = (cd_cv[(size_t) t * 8192 + 4096 + hv * 128 + j] - dec * cd_sum16(lo, hi)) * beta; __m256 vdec = _mm256_set1_ps(dec), vdl = _mm256_set1_ps(dl);
#define U(sx, m) sx = A(M(sx, vdec), M(CK(m), vdl));
                U(s0, 0) U(s1, 1) U(s2, 2) U(s3, 3) U(s4, 4) U(s5, 5) U(s6, 6) U(s7, 7) U(s8, 8) U(s9, 9) U(sa, 10) U(sb, 11) U(sc, 12) U(sd, 13) U(se, 14) U(sf, 15)
                if (cd_fast) { lo = A(A(A(A(M(s0, CQ(0)), M(s2, CQ(2))), M(s4, CQ(4))), M(s6, CQ(6))), A(A(A(M(s8, CQ(8)), M(sa, CQ(10))), M(sc, CQ(12))), M(se, CQ(14))));
                    hi = A(A(A(A(M(s1, CQ(1)), M(s3, CQ(3))), M(s5, CQ(5))), M(s7, CQ(7))), A(A(A(M(s9, CQ(9)), M(sb, CQ(11))), M(sd, CQ(13))), M(sf, CQ(15)))); } else {
                lo = A(A(A(A(A(A(A(A(_mm256_setzero_ps(), M(s0, CQ(0))), M(s2, CQ(2))), M(s4, CQ(4))), M(s6, CQ(6))), M(s8, CQ(8))), M(sa, CQ(10))), M(sc, CQ(12))), M(se, CQ(14)));
                hi = A(A(A(A(A(A(A(A(_mm256_setzero_ps(), M(s1, CQ(1))), M(s3, CQ(3))), M(s5, CQ(5))), M(s7, CQ(7))), M(s9, CQ(9))), M(sb, CQ(11))), M(sd, CQ(13))), M(sf, CQ(15))); }
                cd_out[(size_t) t * 4096 + hv * 128 + j] = cd_sum16(lo, hi) * 0.08838834764831845f;
#undef U
#undef A
#undef M
#undef CQ
#undef CK
            }
            _mm256_storeu_ps(sp, s0); _mm256_storeu_ps(sp + 8, s1); _mm256_storeu_ps(sp + 16, s2); _mm256_storeu_ps(sp + 24, s3); _mm256_storeu_ps(sp + 32, s4); _mm256_storeu_ps(sp + 40, s5); _mm256_storeu_ps(sp + 48, s6); _mm256_storeu_ps(sp + 56, s7);
            _mm256_storeu_ps(sp + 64, s8); _mm256_storeu_ps(sp + 72, s9); _mm256_storeu_ps(sp + 80, sa); _mm256_storeu_ps(sp + 88, sb); _mm256_storeu_ps(sp + 96, sc); _mm256_storeu_ps(sp + 104, sd); _mm256_storeu_ps(sp + 112, se); _mm256_storeu_ps(sp + 120, sf);
        }
    }
}
static void cd_work(void) { for (;;) { int u = __atomic_fetch_add(&cd_next, 1, __ATOMIC_RELAXED); if (u >= 256) return; cd_head(u); } }
static void *cd_thread(void *arg) { (void) arg; int seen = 0;
    for (;;) { pthread_mutex_lock(&cd_mu); while (cd_gen == seen) pthread_cond_wait(&cd_go, &cd_mu); seen = cd_gen; pthread_mutex_unlock(&cd_mu);
        cd_work();
        pthread_mutex_lock(&cd_mu); if (--cd_left == 0) pthread_cond_signal(&cd_done); pthread_mutex_unlock(&cd_mu); }
    return 0; }
// S, and what dprep, the norms and the convolution left in bBa, bQk and bCv -> bDo and S.
// The inputs are read into the host's own memory and the results written back: a mapped
// buffer is write-combining memory on this machine, which the CPU reads very slowly (the
// same rule took 46.7 ms on one core and 10.1 ms on twelve when it read the mappings).
static void cpu_delta(cl_mem S, cl_mem bBa_, cl_mem bQk_, cl_mem bCv_, cl_mem bDo_, int T_) {
    static int started; static float *hs, *hba, *hqk, *hcv, *ho; static double tm[3]; static int ncall; double t0 = now();
    if (!started) { started = 1; for (int i = 1; i < cd_nt; i++) { pthread_t th; if (pthread_create(&th, 0, cd_thread, 0)) die("pthread_create"); }
        hs = malloc(32 * 128 * 128 * 4); hba = malloc((size_t) TMAX * 64 * 4); hqk = malloc((size_t) TMAX * 4096 * 4); hcv = malloc((size_t) TMAX * 8192 * 4); ho = malloc((size_t) TMAX * 4096 * 4); }
    if (clEnqueueReadBuffer(q, S, 0, 0, 32 * 128 * 128 * 4, hs, 0, 0, 0) || clEnqueueReadBuffer(q, bBa_, 0, 0, (size_t) T_ * 64 * 4, hba, 0, 0, 0) || clEnqueueReadBuffer(q, bQk_, 0, 0, (size_t) T_ * 4096 * 4, hqk, 0, 0, 0)
        || clEnqueueReadBuffer(q, bCv_, 1, 0, (size_t) T_ * 8192 * 4, hcv, 0, 0, 0)) die("reading the inputs of the delta rule");
    double t1 = now();
    cd_st = hs; cd_ba = hba; cd_qk = hqk; cd_cv = hcv; cd_out = ho;
    cd_T = T_; __atomic_store_n(&cd_next, 0, __ATOMIC_SEQ_CST);
    pthread_mutex_lock(&cd_mu); cd_left = cd_nt - 1; cd_gen++; pthread_cond_broadcast(&cd_go); pthread_mutex_unlock(&cd_mu);
    cd_work();
    pthread_mutex_lock(&cd_mu); while (cd_left) pthread_cond_wait(&cd_done, &cd_mu); pthread_mutex_unlock(&cd_mu);
    double t2 = now();
    if (clEnqueueWriteBuffer(q, S, 0, 0, 32 * 128 * 128 * 4, hs, 0, 0, 0) || clEnqueueWriteBuffer(q, bDo_, 1, 0, (size_t) T_ * 4096 * 4, ho, 0, 0, 0)) die("writing the results of the delta rule");
    tm[0] += t1 - t0; tm[1] += t2 - t1; tm[2] += now() - t2;
    if (getenv("Q4G_CDT") && ++ncall % 150 == 0) { fprintf(stderr, "q4g: delta rule on the CPU, mean of 150 calls: wait and read %.2f ms, compute %.2f ms, write %.2f ms\n", tm[0] / 0.15, tm[1] / 0.15, tm[2] / 0.15); tm[0] = tm[1] = tm[2] = 0; }
}

// 7.1: the 16 rows of the n-gram table for a token after prev1 and prev2.
static void ple_rows(int64_t tok, int64_t prev1, int64_t prev2, uint64_t row[16]) {
    static const uint64_t pm[3] = { 23703573157769ull, 20109073645365ull, 8052911324071ull };
    static const uint64_t poff[16] = { 0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747 };
    static const uint64_t pvoc[16] = { 10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339 };
    int64_t c[3] = { tok, 0, 0 }, pr[3] = { 0, prev1, prev2 }; int cut = 0;
    for (int s = 1; s < 3; s++) { int64_t x = cut ? -1 : pr[s]; cut = cut || x < 0 || x == 248044; c[s] = cut ? 248044 : x; }
    uint64_t m2 = (uint64_t) c[0] * pm[0] ^ (uint64_t) c[1] * pm[1], m3 = m2 ^ (uint64_t) c[2] * pm[2];
    for (int g = 0; g < 16; g++) row[g] = (g < 8 ? m2 : m3) % pvoc[g] + poff[g];
}
// The rows of the two embedding tables that the prompt needs (2304 bytes a token), copied by
// a thread of its own while the weights load.  They lie all over a table of 11 GB that the
// load of the weights pushes out of the page cache: read in the first pass they cost 1.4 s
// for 512 tokens (17 reads of the disk a token).
static const int32_t *raw_ids; static int raw_n; static uint8_t *raw_e, *raw_p; static pthread_t raw_th; static int raw_on;
// Eight threads share the tokens (the rows of a token depend on the two ids before it only):
// the reads are spread over the table, and the disk serves several at a time.
static int raw_next;
static void *raw_work(void *arg) { (void) arg;
    for (;;) { int t0 = __atomic_fetch_add(&raw_next, 32, __ATOMIC_RELAXED); if (t0 >= raw_n) return 0;
        for (int t = t0; t < t0 + 32 && t < raw_n; t++) { uint64_t row[16];
            if (raw_ids[t] < 0 || raw_ids[t] >= NVOC) die("token id %d is outside the vocabulary", raw_ids[t]);
            memcpy(raw_e + (size_t) t * 1152, t_embd->data + (size_t) raw_ids[t] * 1152, 1152);
            ple_rows(raw_ids[t], t > 0 ? raw_ids[t - 1] : -1, t > 1 ? raw_ids[t - 2] : -1, row);
            for (int g = 0; g < 16; g++) memcpy(raw_p + ((size_t) t * 16 + g) * 72, t_ple->data + row[g] * 72, 72); } }
}
static void *raw_thread(void *arg) { (void) arg; pthread_t th[7]; raw_next = 0;
    for (int i = 0; i < 7; i++) if (pthread_create(&th[i], 0, raw_work, 0)) die("pthread_create");
    raw_work(0); for (int i = 0; i < 7; i++) pthread_join(th[i], 0);
    return 0; }

static cl_kernel k_q6kh, k_amaxc; static cl_mem bLogH, bMv, bMi; enum { HMAX = 160 };
// -g: rows of the two embedding tables that were read once stay in memory (the file's pages do not: 22 GiB of weights leave little page cache)
enum { PCN = 1 << 20, ECN = 1 << 15 }; static int pc_on; static uint64_t *pc_k; static uint8_t *pc_v, *ec_v; static int32_t *ec_k;
static const uint8_t *ple_row(uint64_t r, const uint8_t *have) { uint64_t h = (r * 0x9E3779B97F4A7C15ull) >> 44;
    if (pc_k[h] != r + 1) { memcpy(pc_v + h * 72, have ? have : t_ple->data + r * 72, 72); pc_k[h] = r + 1; } return pc_v + h * 72; }
static const uint8_t *emb_row(int tok, const uint8_t *have) { int h = tok & (ECN - 1);
    if (ec_k[h] != tok + 1) { memcpy(ec_v + (size_t) h * 1152, have ? have : t_embd->data + (size_t) tok * 1152, 1152); ec_k[h] = tok + 1; } return ec_v + (size_t) h * 1152; }
static int *gen_am;        // -g: the pass stores the argmax after every position but the last here
static void pass(const int32_t *tok, int64_t *prev1, int64_t *prev2, float *logits) {
    static float *emb, *ple;
    if (!emb) { emb = malloc((size_t) TMAX * 8192 * 4); ple = malloc((size_t) TMAX * 2048 * 4); }
    static const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    ss_valid = 0;
    stage("host: embeddings");
    for (int t = 0; t < T; t++) {
        if (tok[t] < 0 || tok[t] >= NVOC) die("token id %d is outside the vocabulary", tok[t]);
        int rw = raw_on && tok == raw_ids + pos0 && pos0 + t < raw_n;      // the rows were copied ahead
        const uint8_t *p = rw ? raw_e + (size_t) (pos0 + t) * 1152 : pc_on ? emb_row(tok[t], 0) : t_embd->data + (size_t) tok[t] * 1152; float *e = emb + (size_t) t * 8192;
        for (int b = 0; b < 64; b++, p += 18) { _Float16 h; memcpy(&h, p, 2); float d = (float) h;
            for (int j = 0; j < 16; j++) { e[32 * b + j] = d * kv[p[2 + j] & 15]; e[32 * b + 16 + j] = d * kv[p[2 + j] >> 4]; } }
        for (int s = 1; s < 4; s++) memcpy(e + 2048 * s, e, 2048 * 4);
        uint64_t row[16]; if (!rw) ple_rows(tok[t], *prev1, *prev2, row);
        for (int g = 0; g < 16; g++) {
            const uint8_t *z = rw ? raw_p + ((size_t) (pos0 + t) * 16 + g) * 72 : pc_on ? ple_row(row[g], 0) : t_ple->data + row[g] * 72; float *y = ple + (size_t) t * 2048 + 128 * g;
            for (int b = 0; b < 4; b++, z += 18) { _Float16 h; memcpy(&h, z, 2); float d = (float) h;
                for (int j = 0; j < 16; j++) { y[32 * b + j] = d * kv[z[2 + j] & 15]; y[32 * b + 16 + j] = d * kv[z[2 + j] >> 4]; } }
        }
        *prev2 = *prev1; *prev1 = tok[t];
    }
    clEnqueueWriteBuffer(q, bR, 0, 0, (size_t) T * 8192 * 4, emb, 0, 0, 0);
    clEnqueueWriteBuffer(q, bPle, 0, 0, (size_t) T * 2048 * 4, ple, 0, 0, 0);
    dump("ple_embd", 0, 0, bPle, 0, 2048, 2048);

    for (int il = 0; il < NB; il++) {
        blk *b = &B[il];
        if (il == 1) {                                                            // 7.3
            stage("ple");
            if (opt_ple == 4) { args(k_f32n, "mmiimiiiii", ple_key, bPle, 0, 2048, bGate, 0, 8192, 2048, T, 8192); runk(k_f32n, 8192 / NRF + 1, (T + 7) / 8, (size_t) NRF * 8192, opt_rbf, 10);
                args(k_f32n, "mmiimiiiii", ple_value, bPle, 0, 2048, bF, 0, 2048, 2048, T, 2048); runk(k_f32n, 2048 / NRF + 1, (T + 7) / 8, (size_t) NRF * 8192, opt_rbf, 10); } else
            if (opt_ple) { cl_kernel k = opt_ple == 2 ? k_f32h : opt_ple == 3 ? k_f32x : k_f32w; int pg = opt_ple == 3 ? 16 : 8; args(k, "mmiimiiiii", opt_ple == 2 ? ple_keyh : ple_key, bPle, 0, 2048, bGate, 0, 8192, 2048, T, 8192); runk(k, 8192, (T + pg - 1) / pg, opt_ple == 2 ? 4096 : 8192, opt_rbf, 10);
                args(k, "mmiimiiiii", opt_ple == 2 ? ple_valueh : ple_value, bPle, 0, 2048, bF, 0, 2048, 2048, T, 2048); runk(k, 2048, (T + pg - 1) / pg, opt_ple == 2 ? 4096 : 8192, opt_rbf, 10); } else {
            args(k_f32p, "mmiimiiiii", ple_key, bPle, 0, 2048, bGate, 0, 8192, 2048, T, 8192); run(k_f32p, 8192, (T + FG - 1) / FG);
            args(k_f32p, "mmiimiiiii", ple_value, bPle, 0, 2048, bF, 0, 2048, 2048, T, 2048); run(k_f32p, 2048, (T + FG - 1) / FG); }
            args(k_rmsn, "miiimiiimiiiff", bGate, 0, 8192, 2048, bGate, 0, 8192, 2048, ple_nk, 2048, 1, 2048, EPSF, 1.0); run(k_rmsn, 4, T);
            args(k_rmsn, "miiimiiimiiiff", bR, 0, 8192, 2048, bXn, 0, 8192, 2048, ple_nq, 2048, 1, 2048, EPSF, 1.0); run(k_rmsn, 4, T);
            args(k_ple_gate, "mmm", bGate, bXn, bG4); run(k_ple_gate, 4, T);
            args(k_ple_gv, "mmm", bF, bG4, bCv); run(k_ple_gv, 128, T);
            dump("ple_gv", il, 0, bCv, 0, 8192, 8192);
            args(k_rmsn, "miiimiiimiiiff", bCv, 0, 8192, 2048, bXn, 0, 8192, 2048, ple_nc, 2048, 1, 2048, EPSF, 1.0); run(k_rmsn, 4, T);
            args(k_conv4, "miimimmimi", PH, 9, 3, bXn, 8192, ple_conv, bR, 8192, bCv, 1); run(k_conv4, 512, T); ss_valid = 0;
            args(k_win_upd, "mimii", PH, 9, bXn, 8192, T); run(k_win_upd, 512, 0);
        }
        stage("mixer: norm, quantize");
        mix(b->an, b->adi, b->aup, bX, 0);
        dump("hc_norm", il, 0, bXn, 0, 8192, 8192); dump("hc_mixed", il, 0, bX, 0, 2048, 2048);
        if (b->lin) {                                                             // section 5
            stage("linear: products");
            quant(bX, 2048, bX, 0, 0, 0, 2048);
            prod(b->qkvg, bPz, 12288, 2048, 12288); prod(b->ba, bBa, 64, 2048, 64);
            dump("qkvz", il, 0, bPz, 0, 12288, 12288); dump("beta_alpha", il, 0, bBa, 0, 64, 64);
            stage("linear: conv, norm");
            args(k_conv4, "miimimmimi", b->CW, 3, 1, bPz, 12288, b->conv, bCv, 8192, bCv, 0); run(k_conv4, 512, T);
            args(k_win_upd, "mimii", b->CW, 3, bPz, 12288, T); run(k_win_upd, 512, 0);
            args(k_rmsn, "miiimiiimiiiff", bCv, 0, 8192, 128, bQk, 0, 4096, 128, bCv, 0, 0, 128, EPSF / 128, 0.08838834764831845); run(k_rmsn, 32, T);
            dump("conv_silu", il, 0, bCv, 0, 8192, 8192); dump("qk_l2", il, 0, bQk, 0, 4096, 4096);
            stage("linear: delta rule");
            if (opt_dp) { args(k_dprep, "mmm", bBa, b->dtb, b->ssa); run(k_dprep, 32, T);
                if (opt_cd) cpu_delta(b->S, bBa, bQk, bCv, bDo, T); else { if (opt_dc) { int nch = (T + opt_dc - 1) / opt_dc; size_t g3[3] = { opt_dc, nch, 32 }, g2[2] = { 512, 32 }, l2[2] = { 128, 1 };
                        args(k_dchp, "mmmii", bBa, bQk, bDP, T, nch); if (clEnqueueNDRangeKernel(q, k_dchp, 3, 0, g3, 0, 0, 0, 0)) die("enqueue dchp");
                        args(k_delta_c, "mmmmmii", b->S, bDP, bQk, bCv, bDo, T, nch); if (clEnqueueNDRangeKernel(q, k_delta_c, 2, 0, g2, l2, 0, 0, 0)) die("enqueue delta_c"); }
                    else if (opt_dl) { args(k_delta_l, "mmmmmi", b->S, bBa, bQk, bCv, bDo, T); run(k_delta_l, 128 * opt_dl, 32); }
                    else { cl_kernel k = k_delta_p[opt_dp - 1]; args(k, "mmmmmi", b->S, bBa, bQk, bCv, bDo, T); run(k, 128, 32); } } } else
            if (opt_d4) { args(k_delta4, "mmmmmmmi", b->S, bBa, b->dtb, b->ssa, bQk, bCv, bDo, T); run(k_delta4, 32, 32); }
            else { args(k_delta, "mmmmmmmi", b->S, bBa, b->dtb, b->ssa, bQk, bCv, bDo, T); run(k_delta, 128, 32); }
            dump("delta_out", il, 0, bDo, 0, 4096, 4096);
            stage("linear: out");
            args(k_rmsn, "miiimiiimiiiff", bDo, 0, 4096, 128, bOn, 0, 4096, 128, b->snorm, 0, 1, 128, EPSF, 1.0); run(k_rmsn, 32, T);
            quant(bOn, 4096, bPz, 8192, 12288, 3, 4096);
            prod(b->sout, bA, 2048, 4096, 2048);
            dump("lin_out", il, 0, bA, 0, 2048, 2048);
        } else {                                                                  // section 4
            stage("attention: products");
            quant(bX, 2048, bX, 0, 0, 0, 2048);
            prod(b->aq, bPz, 8192, 2048, 8192); prod(b->ak, bKf, 512, 2048, 512); prod(b->av, bVf, 512, 2048, 512);
            args(k_f32p, "mmiimiiiii", b->ikp, bX, 0, 2048, b->Kr, pos0 * 128, 128, 2048, T, 128); run(k_f32p, 128, (T + FG - 1) / FG);   // 9.2 step 1
            stage("attention: norm, rope, cache");
            args(k_rmsn, "miiimiiimiiiff", bPz, 0, 8192, 512, bQn, 0, 4096, 256, b->qnorm, 0, 1, 256, EPSF, 1.0); run(k_rmsn, 16, T);
            args(k_rope, "miii", bQn, 4096, 256, pos0); run(k_rope, 16, T);
            args(k_rmsn, "miiimiiimiiiff", bKf, 0, 512, 256, bKn, 0, 512, 256, b->knorm, 0, 1, 256, EPSF, 1.0); run(k_rmsn, 2, T);
            args(k_rope, "miii", bKn, 512, 256, pos0); run(k_rope, 2, T);
            args(k_st16, "mimi", bKn, 512, b->Kc, pos0); run(k_st16, 32, T);
            args(k_st16, "mimi", bVf, 512, b->Vc, pos0); run(k_st16, 32, T);
            dump("attn_k", il, 0, bKn, 0, 512, 512); dump("attn_v", il, 0, bVf, 0, 512, 512);
            stage("attention: select");
            { int nc = pos0 + T < NCMAX ? (pos0 + T + 15) & ~15 : NCMAX, np = (pos0 + T) / 4, b0 = pos0 / 4; size_t g3[3] = { nc, 4, T };
              if (np > b0) { args(k_ipool, "mmmi", b->Kr, b->ikn, b->Pk, b0); run(k_ipool, np - b0, 0); }            // 9.2 step 2
              if (np > 512) {                                                                                         // steps 3 and 4
                  args(k_f32p, "mmiimiiiii", b->iqp, bX, 0, 2048, bIq, 0, 512, 2048, T, 512); run(k_f32p, 512, (T + FG - 1) / FG);
                  args(k_rmsn, "miiimiiimiiiff", bIq, 0, 512, 128, bIq, 0, 512, 128, b->iqn, 0, 1, 128, EPSF, 1.0); run(k_rmsn, 4, T);
                  args(k_rope, "miii", bIq, 512, 128, pos0); run(k_rope, 4, T);
                  args(k_iscore, "mmmii", bIq, b->Pk, bSc2, CTX / 4, pos0); run(k_iscore, np, T);
              }
              args(k_isel, "mimmii", bSc2, CTX / 4, bIdx, bNsel, nc, pos0); run(k_isel, T, 0);                        // steps 5 and 6
              stage("attention: scores");
              if (opt_att == 2) { size_t g2[3] = { nc / 2, 2, T }; args(k_att_scn, "mmmimm", bQn, b->Kc, bSc, nc, bIdx, bNsel);
                  if (clEnqueueNDRangeKernel(q, k_att_scn, 3, 0, g2, 0, 0, 0, 0)) die("enqueue att_scn"); }
              else if (opt_att) { size_t g2[3] = { nc / 4, 8, T }; args(k_att_sc2, "mmmimm", bQn, b->Kc, bSc, nc, bIdx, bNsel);
                  if (clEnqueueNDRangeKernel(q, k_att_sc2, 3, 0, g2, 0, 0, 0, 0)) die("enqueue att_sc2"); }
              else { args(k_att_sc, "mmmimm", bQn, b->Kc, bSc, nc, bIdx, bNsel);
                  if (clEnqueueNDRangeKernel(q, k_att_sc, 3, 0, g3, 0, 0, 0, 0)) die("enqueue att_sc"); }
              stage("attention: softmax");
              args(k_att_sm, "mim", bSc, nc, bNsel); run(k_att_sm, 16, T);
              stage("attention: values");
              g3[0] = 16; args(k_att_out, "mimmmmm", bSc, nc, b->Vc, bPz, bOf, bIdx, bNsel);
              if (clEnqueueNDRangeKernel(q, k_att_out, 3, 0, g3, 0, 0, 0, 0)) die("enqueue att_out"); }
            dump("attn_gated", il, 0, bOf, 0, 4096, 4096);
            stage("attention: out");
            quant(bOf, 4096, bOf, 0, 0, 0, 4096);
            prod(b->ao, bA, 2048, 4096, 2048);
            dump("attn_out", il, 0, bA, 0, 2048, 2048);
        }
        stage("combine");
        if (opt_ss) { args(k_hc_comb2, "mmmm", bR, bA, bLi, bSS); run(k_hc_comb2, 128, T); ss_valid = 1; } else { args(k_hc_comb, "mmm", bR, bA, bLi); run(k_hc_comb, 128, T); }
        if (opt_extra) for (int i = 0; i < opt_extra; i++) { args(k_rss, "mm", bR, bG4x); run(k_rss, 4, 1); }   // development: the cost of a launch inside a pass
        dump("hc_combine", il, 0, bR, 0, 8192, 8192);
        stage("mixer: norm, quantize");
        mix(b->fn, b->fdi, b->fup, bX, 0);
        dump("hc_norm", il, 1, bXn, 0, 8192, 8192); dump("hc_mixed", il, 1, bX, 0, 2048, 2048);
        stage("ffn: router");                                                     // section 6
        if (opt_rt == 2) { args(k_f32n, "mmiimiiiii", b->router, bX, 0, 2048, bLg, 0, 257, 2048, T, 257); runk(k_f32n, 257 / NRF + 1, (T + 7) / 8, 8192, 0, 10); } else
        if (opt_rt) { args(k_f32w, "mmiimiiiii", b->router, bX, 0, 2048, bLg, 0, 257, 2048, T, 257); runk(k_f32w, 257, (T + 7) / 8, 8192, 0, 10); } else { args(k_f32p, "mmiimiiiii", b->router, bX, 0, 2048, bLg, 0, 257, 2048, T, 257); run(k_f32p, 257, (T + FG - 1) / FG); }
        stage("ffn: top-8, grouping");
        args(k_route, "mmmf", bLg, bSel, bWt, opt_gp ? opt_wmin : 0.0); run(k_route, T, 0);
        if (wstat) { static int32_t se[TMAX * 8]; clEnqueueReadBuffer(q, bSel, 1, 0, T * 8 * 4, se, 0, 0, 0); for (int i = 0; i < T * 8; i++) { wst[1]++; wst[0] += se[i] == 256; } }
        if (getenv("Q4G_SAME")) { static cl_kernel ks; if (!ks) ks = kern(prog0, "selk"); args(ks, "m", bSel); run(ks, T * 8, 0); }
        stage("ffn: grouping");
        if (opt_gp) { args(k_group2, "mimim", bSel, T, bGrp, NG, bSlot); run(k_group2, 256, 0); } else
        { args(k_group, "mimim", bSel, T, bGrp, NG, bSlot); run(k_group, 1, 0); }
        dump("moe_logits", il, 1, bLg, 0, 257, 256);
        stage("ffn: experts");
        stage("ffn: quantize");
        args(k_q8k, "miimiiiimmm", bX, 0, 2048, bX, 0, 0, 0, 2048, bAq2, bAd2, bBs2); run(k_q8k, 8, T);
        stage("ffn: experts");
        if (b->xg) { args(b->kg, "mmmmmmiii", b->eg, bAq2, bAd2, bBs2, bGrp, bGt, 2048, 512, 0); run(b->kg, 512, NG);
            args(b->kg, "mmmmmmiii", b->eu, bAq2, bAd2, bBs2, bGrp, bUp, 2048, 512, 0); run(b->kg, 512, NG); } else
        if (opt_en & (b->kg == k_kq4 ? 4 : 2)) { cl_kernel k = b->kg == k_kq4 ? k_kqn4 : k_kqn5;
            args(k, "mmmmmmiii", b->eg, bAq2, bAd2, bBs2, bGrp, bGt, 2048, 512, 0); run(k, 512 / NRE, NG);
            args(k, "mmmmmmiii", b->eu, bAq2, bAd2, bBs2, bGrp, bUp, 2048, 512, 0); run(k, 512 / NRE, NG); } else
        if (opt_fuse == 2 || (opt_fuse && b->kg == k_kq4)) { args(b->kg2, "mmmmmmmmii", b->eg, b->eu, bAq2, bAd2, bBs2, bGrp, bGt, bUp, 2048, 512); run(b->kg2, 512, NG); }
        else {
            args(b->kg, "mmmmmmiii", b->eg, bAq2, bAd2, bBs2, bGrp, bGt, 2048, 512, 0); run(b->kg, 512, NG);
            args(b->kg, "mmmmmmiii", b->eu, bAq2, bAd2, bBs2, bGrp, bUp, 2048, 512, 0); run(b->kg, 512, NG);
        }
        stage("ffn: experts down");
        if (getenv("Q4G_CHECK") && il < 2) check_kq(il);
        stage("ffn: quantize");
        args(k_q8k, "miimiiiimmm", bGt, 0, 512, bUp, 0, 512, 2, 512, bAq3, bAd3, bBs3); run(k_q8k, 2, T * 8);
        stage("ffn: experts down");
        if (b->xd) { args(b->kd, "mmmmmmiii", b->ed, bAq3, bAd3, bBs3, bGrp, bEx, 512, 2048, 1); run(b->kd, 2048, NG); } else
        if ((opt_en & 1) && b->kd == k_kq5) { args(k_kqn5, "mmmmmmiii", b->ed, bAq3, bAd3, bBs3, bGrp, bEx, 512, 2048, 1); run(k_kqn5, 2048 / NRE, NG); } else
        { cl_kernel k = b->kd == k_kq6 && opt_k6 ? (opt_k6 == 2 ? k_kq6n : k_kq6a) : b->kd == k_kq5 && opt_k5 ? k_kq5a : b->kd; args(k, "mmmmmmiii", b->ed, bAq3, bAd3, bBs3, bGrp, bEx, 512, 2048, 1); run(k, k == k_kq6n ? 1024 : 2048, NG); }
        stage("ffn: shared expert");
        quant(bX, 2048, bX, 0, 0, 0, 2048);
        prod(b->sg, bSg, 512, 2048, 512); prod(b->su, bSu, 512, 2048, 512);
        quant(bSg, 512, bSu, 0, 512, 2, 512);
        prod(b->sd, bSh, 2048, 512, 2048);
        args(k_ffn_sum, "mmmmmm", bEx, bSlot, bWt, bSh, bLg, bF); run(k_ffn_sum, 128, T);
        dump("ffn_out", il, 1, bF, 0, 2048, 2048); dump("moe_topk", il, 1, bSel, 0, 8, 8); dump("moe_weights", il, 1, bWt, 0, 8, 8);
        if (dumpf) {                                                          // the experts' part alone, summed here
            static float ex[TMAX * 8 * 2048], wt[TMAX * 8], mo[2048]; static int32_t sl[TMAX * 8];
            clEnqueueReadBuffer(q, bEx, 1, 0, (size_t) T * 8 * 2048 * 4, ex, 0, 0, 0); clEnqueueReadBuffer(q, bWt, 1, 0, T * 8 * 4, wt, 0, 0, 0); clEnqueueReadBuffer(q, bSlot, 1, 0, T * 8 * 4, sl, 0, 0, 0);
            static float xx[TMAX * 2048], tr[2048]; static int32_t se[TMAX * 8]; int tru = getenv("Q4G_TRUE") && il == 0;
            if (tru) { clEnqueueReadBuffer(q, bX, 1, 0, (size_t) T * 2048 * 4, xx, 0, 0, 0); clEnqueueReadBuffer(q, bSel, 1, 0, T * 8 * 4, se, 0, 0, 0); }
            for (int t = 0; t < T; t++) { memset(mo, 0, sizeof mo);
                for (int k = 0; k < 8; k++) for (int d = 0; d < 2048; d++) mo[d] += wt[t * 8 + k] * ex[(size_t) sl[t * 8 + k] * 2048 + d];
                if (tru) { moe_true(il, t, xx, se, wt, tr); double e = 0, n = 0; for (int d = 0; d < 2048; d++) { e += (mo[d] - tr[d]) * (double) (mo[d] - tr[d]); n += tr[d] * (double) tr[d]; }
                    fprintf(stderr, "block %d token %d: the kernels' experts against float arithmetic: %.5f\n", il, t, sqrt(e / n)); memcpy(mo, tr, sizeof mo); }
                char h[40] = {0}; strcpy(h, "moe_out"); int32_t hv[4] = { il, 1, pos0 + t, 2048 }; memcpy(h + 24, hv, 16); fwrite(h, 1, 40, dumpf); fwrite(mo, 4, 2048, dumpf); }
        }
        stage("combine");
        if (opt_ss) { args(k_hc_comb2, "mmmm", bR, bF, bLi, bSS); run(k_hc_comb2, 128, T); ss_valid = 1; } else { args(k_hc_comb, "mmm", bR, bF, bLi); run(k_hc_comb, 128, T); }
        dump("hc_combine", il, 1, bR, 0, 8192, 8192);
        clFlush(q);
    }
    stage("head");                                                                // section 8
    mix(o_norm, o_down, o_up, bX, 1);
    dump("hc_mixed", 40, 0, bX, 0, 2048, 2048);
    args(k_q8k, "miimiiiimmm", bX, 0, 2048, bX, 0, 0, 0, 2048, bAq2, bAd2, bBs2); run(k_q8k, 8, T);
    if (gen_am) {                                                             // -g: the argmax after every position, the output layer read once
        if (prof) { clFinish(q); stage("head: all positions"); }
        static float mv[HMAX * 256]; static int32_t mi[HMAX * 256];
        args(k_q6kh, "mmmmmiii", o_w, bAq2, bAd2, bBs2, bLogH, 2048, T, NVOC); runk(k_q6kh, NVOC, (T + 7) / 8, 1720, opt_rb, 8);
        args(k_amaxc, "mmmi", bLogH, bMv, bMi, NVOC); run(k_amaxc, 256, T);
        if (prof) { clFinish(q); stage("head: argmax"); }
        if (clEnqueueReadBuffer(q, bMv, 1, 0, (size_t) T * 256 * 4, mv, 0, 0, 0) || clEnqueueReadBuffer(q, bMi, 1, 0, (size_t) T * 256 * 4, mi, 0, 0, 0)) die("reading the argmax");
        for (int t = 0; t < T; t++) { int b = 0; for (int i = 1; i < 256; i++) if (mv[t * 256 + i] > mv[t * 256 + b]) b = i; gen_am[t] = mi[t * 256 + b]; }
        stage("end"); return; }
    for (int t = 0; (all || gen_am) && t < T - 1; t++) {                          // -a, -g: every position
        args(k_q6k, "mmmmmii", o_w, bAq2, bAd2, bBs2, bLogits, 2048, t); run(k_q6k, NVOC, 0);
        if (clEnqueueReadBuffer(q, bLogits, 1, 0, (size_t) NVOC * 4, logits, 0, 0, 0)) die("reading the logits");
        if (gen_am) { int best = 0; for (int i = 1; i < NVOC; i++) if (logits[i] > logits[best]) best = i; gen_am[t] = best; } else report(pos0 + t, logits, tok[t + 1]);
    }
    args(k_q6k, "mmmmmii", o_w, bAq2, bAd2, bBs2, bLogits, 2048, T - 1); run(k_q6k, NVOC, 0);
    if (clEnqueueReadBuffer(q, bLogits, 1, 0, (size_t) NVOC * 4, logits, 0, 0, 0)) die("reading the logits");
    stage("end");
    if (dumpf) { char h[40] = {0}; strcpy(h, "logits"); int32_t v[4] = { 40, 0, pos0 + T - 1, NVOC }; memcpy(h + 24, v, 16); fwrite(h, 1, 40, dumpf); fwrite(logits, 4, NVOC, dumpf); }
}

// ---- hand-over to q4asm: a file of kept conversations (q4asm serve -k), src/gen.s keep_seq ----
// One record: the ids fed and the state after them, no checkpoints.  The draft block's caches
// (block 40) are left zero: they only decide how often drafts are accepted, not the text.
static uint64_t gguf_id; static void gid(const char *path) { struct stat st; if (stat(path, &st)) die("cannot stat %s", path); gguf_id = (gguf_id * 1000003ull + (uint64_t) st.st_size) ^ (uint64_t) st.st_mtime; }
static float f16r(float x) { return (float) (_Float16) x; }
static void rd(cl_mem m, size_t n, void *dst) { if (clEnqueueReadBuffer(q, m, 1, 0, n, dst, 0, 0, 0)) die("reading state back"); }
static void write_keep(const char *path, const int32_t *ids, int n, int64_t prev1, int64_t prev2) {
    enum { MAX_CTX = 98304, N_CK = 8, CW_SIZE = 3 * 8192 * 4, LSTATE = CW_SIZE + 32 * 128 * 128 * 4, O_RING = 30 * LSTATE, SET_SIZE = O_RING + 9 * 8192 * 4 };
    const uint64_t state_size = SET_SIZE + 11 * 32 * 128 * 4 + 8192 * 4 + 16, ctx_size = 11ull * (2ull * MAX_CTX * 1024 + (MAX_CTX / 4) * 512);
    if (NB != 40) die("-k needs all 40 blocks");
    FILE *f = fopen(path, "wb"); if (!f) die("cannot write %s", path);
    uint64_t head[8] = { 0, 1, MAX_CTX, N_CK, state_size, ctx_size, gguf_id, 1 }; memcpy(head, "q4kept01", 8);
    fwrite(head, 8, 8, f);
    uint64_t n64 = n; fwrite(&n64, 8, 1, f);
    uint32_t *pad = calloc(1, ((size_t) 4 * n + 7) & ~(size_t) 7); memcpy(pad, ids, (size_t) 4 * n); fwrite(pad, 1, ((size_t) 4 * n + 7) & ~(size_t) 7, f); free(pad);
    int64_t ck[2 * N_CK]; for (int i = 0; i < N_CK; i++) { ck[i] = -1; ck[N_CK + i] = 0; } fwrite(ck, 8, 2 * N_CK, f);
    uint8_t *st = calloc(1, state_size); float *kr = malloc((size_t) CTX * 128 * 4);
    uint8_t *ctxb = calloc(1, (size_t) 11 * (((size_t) n << 11) + ((((size_t) n + 3) >> 2) << 9))), *cp = ctxb;
    int ab = 0;
    for (int il = 0; il < 40; il++) {
        blk *b = &B[il];
        if (b->lin) { uint8_t *o = st + (size_t) (il - il / 4) * LSTATE; rd(b->CW, CW_SIZE, o); rd(b->S, 32 * 128 * 128 * 4, o + CW_SIZE); continue; }
        rd(b->Kr, (size_t) n * 128 * 4, kr);
        float *ring = (float *) (st + SET_SIZE + (size_t) ab++ * 32 * 128 * 4);
        for (int p = n > 32 ? n - 32 : 0; p < n; p++) for (int c = 0; c < 128; c++) ring[(p & 31) * 128 + c] = f16r(kr[(size_t) p * 128 + c]);
        rd(b->Kc, (size_t) n << 10, cp); cp += (size_t) n << 10; rd(b->Vc, (size_t) n << 10, cp); cp += (size_t) n << 10;
        for (int pool = 0; pool * 4 + 3 < n; pool++) {                            // 9.2 step 2, as qsa_pool
            float pk[128]; double ss = 0; float *o = (float *) cp + (size_t) pool * 128;
            for (int c = 0; c < 128; c++) { const float *s0 = kr + (size_t) pool * 4 * 128 + c;
                pk[c] = (((f16r(s0[0]) + f16r(s0[128])) + f16r(s0[256])) + f16r(s0[384])) * 0.25f; ss += (double) pk[c] * pk[c]; }
            float sc = 1.0f / sqrtf((float) (ss / 128) + 1e-6f), theta = (float) (pool * 4);
            for (int c = 0; c < 128; c++) pk[c] = pk[c] * sc * b->iknorm[c];
            for (int j = 0; j < 32; j++) { float cs = (float) cos((double) theta), sn = (float) sin((double) theta), x0 = pk[j], x1 = pk[j + 32];
                pk[j] = x0 * cs - x1 * sn; pk[j + 32] = x0 * sn + x1 * cs; uint32_t u = 0x3f1ab32b; float th; memcpy(&th, &u, 4); theta *= th; }
            for (int c = 0; c < 128; c++) o[c] = f16r(pk[c]);
        }
        cp += (((size_t) n + 3) >> 2) << 9;
    }
    rd(PH, 9 * 8192 * 4, st + O_RING);
    if (clEnqueueReadBuffer(q, bR, 1, (size_t) (T - 1) * 8192 * 4, 8192 * 4, st + SET_SIZE + 11 * 32 * 128 * 4, 0, 0, 0)) die("reading the hidden state");
    memcpy(st + state_size - 16, &prev1, 8); memcpy(st + state_size - 8, &prev2, 8);
    fwrite(st, 1, state_size, f); fwrite(ctxb, 1, (size_t) 11 * (((size_t) n << 11) + ((((size_t) n + 3) >> 2) << 9)), f);
    if (fclose(f)) die("writing %s", path);
    free(st); free(kr); free(ctxb);
}

static void reset_state(void) {
    void *z = calloc(1, (size_t) CTX * 512 * 2 > 32 * 128 * 128 * 4 ? (size_t) CTX * 512 * 2 : 32 * 128 * 128 * 4);
    for (int il = 0; il < NB; il++) if (B[il].lin) { clEnqueueWriteBuffer(q, B[il].S, 0, 0, 32 * 128 * 128 * 4, z, 0, 0, 0); clEnqueueWriteBuffer(q, B[il].CW, 0, 0, 3 * 8192 * 4, z, 0, 0, 0); }
    if (NB > 1) clEnqueueWriteBuffer(q, PH, 0, 0, 9 * 8192 * 4, z, 0, 0, 0);
    clFinish(q); free(z);
}

// -g n (and "<ids> g<n>" to -S): n greedy tokens after the prompt.  A round is one pass over the tokens that are certain
// but not yet in the state, followed by up to Q4G_KMAX drafts copied from where the last copy went on or from
// the longest earlier match of the text's end (4 at first, 9, 19, ... while every draft is right).  A draft counts
// when it is the argmax after the token before it; after a wrong one the state goes back to the copy made before
// the pass, and the tokens that were right are run again together with the next round.
static void generate(int32_t *ids, int nid, int gen, int batch, int64_t gp1, int64_t gp2, float *logits) {
    static int once; static cl_mem sP;
        int kmax = getenv("Q4G_KMAX") ? atoi(getenv("Q4G_KMAX")) : 63, k0 = getenv("Q4G_K0") ? atoi(getenv("Q4G_K0")) : 4; if (kmax > HMAX - 33) kmax = HMAX - 33; if (batch < HMAX) die("-g needs a batch of %d or more", HMAX);
        if (!once) { k_q6kh = kern(prog0, "q6kh"); k_amaxc = kern(prog0, "amaxc"); bLogH = rwbuf((size_t) HMAX * NVOC * 4); bMv = rwbuf(HMAX * 256 * 4); bMi = rwbuf(HMAX * 256 * 4); } if (k0 > kmax) k0 = kmax;
        if (!once) { pc_k = calloc(PCN, 8); pc_v = malloc((size_t) PCN * 72); ec_k = calloc(ECN, 4); ec_v = malloc((size_t) ECN * 1152); }
        pc_on = 1;
        if (raw_on) for (int t = 0; t < nid && t < raw_n; t++) { uint64_t row[16]; ple_rows(ids[t], t > 0 ? ids[t - 1] : -1, t > 1 ? ids[t - 2] : -1, row);
            for (int g = 0; g < 16; g++) ple_row(row[g], raw_p + ((size_t) t * 16 + g) * 72); emb_row(ids[t], raw_e + (size_t) t * 1152); }
        static int32_t orc[4096]; int norc = 0, ork = getenv("Q4G_OK") ? atoi(getenv("Q4G_OK")) : 3;      // Q4G_ORACLE: a file of the tokens that follow (from a run without drafts): the most that drafts of Q4G_OK tokens a round could give
        if (getenv("Q4G_ORACLE")) { FILE *f = fopen(getenv("Q4G_ORACLE"), "r"); if (!f) die("Q4G_ORACLE"); while (norc < 4096 && fscanf(f, "%d,", &orc[norc]) == 1) norc++; fclose(f); }
        static int am[TMAX]; static cl_mem sS[40], sC[40];
        if (!once) { sP = rwbuf(9 * 8192 * 4); for (int il = 0; il < NB; il++) if (B[il].lin) { sS[il] = rwbuf(32 * 128 * 128 * 4); sC[il] = rwbuf(3 * 8192 * 4); } }
        once = 1;
        double tprev = 0; int cp = -1, n = nid, pend = 1, kd = k0, produced = 0, passes = 0, drafted = 0, accepted = 0, rej = 0, best = 0;
        for (int i = 1; i < NVOC; i++) if (logits[i] > logits[best]) best = i;
        ids[n] = best; int64_t p1 = gp1, p2 = gp2; double tg = now(); gen_am = am;
        while (produced < gen && n + pend + kmax + 1 < CTX) {
            int last = n + pend - 1, k = 0;
            if (kmax > 0 && pend <= 32) {                                         // the source: where the last copy went on, else the longest earlier match of the text's end
                int src = cp > 0 && cp < last && ids[cp] == ids[last] ? cp : -1;
                if (src < 0) { int bl = 2; for (int j = last - 1; j >= 2; j--) if (ids[j] == ids[last] && ids[j - 1] == ids[last - 1] && ids[j - 2] == ids[last - 2]) {
                        int l = 3; while (l < 64 && j - l >= 0 && ids[j - l] == ids[last - l]) l++;
                        if (l > bl) { bl = l; src = j; } } }
                if (src >= 0) { k = kd; for (int i = 0; i < k; i++) ids[last + 1 + i] = ids[src + 1 + i]; cp = src; } else cp = -1; }
            if (norc) { k = 0; while (k < ork && last + 1 + k - nid < norc) { ids[last + 1 + k] = orc[last + 1 + k - nid]; k++; } cp = -1; }   // development: the right tokens as drafts
            if (k) { for (int il = 0; il < NB; il++) if (B[il].lin) { clEnqueueCopyBuffer(q, B[il].S, sS[il], 0, 0, 32 * 128 * 128 * 4, 0, 0, 0); clEnqueueCopyBuffer(q, B[il].CW, sC[il], 0, 0, 3 * 8192 * 4, 0, 0, 0); }
                if (NB > 1) clEnqueueCopyBuffer(q, PH, sP, 0, 0, 9 * 8192 * 4, 0, 0, 0); }
            int64_t q1 = p1, q2 = p2;
            pos0 = n; T = pend + k; TG = (T + G - 1) / G; NG = T * 8 / GE + (T * 8 < 256 && !opt_gp ? T * 8 : 256);
            if (!tprev) tprev = now(); double tp = now(); pass(ids + n, &q1, &q2, logits); clFinish(q); passes++;
            if (getenv("Q4G_GV")) { int mhz = 0; FILE *g = fopen("/sys/class/drm/card1/gt_act_freq_mhz", "r"); if (g) { if (fscanf(g, "%d", &mhz) != 1) mhz = 0; fclose(g); }
                fprintf(stderr, "q4g: pass at %d: %d certain + %d drafts in %.1f ms (host before it %.1f ms), GPU at %d MHz\n", n, pend, k, (now() - tp) * 1e3, (tp - tprev) * 1e3, mhz); } tprev = now();
            int ac = 0; while (ac < k && ids[last + 1 + ac] == am[pend - 1 + ac]) ac++;
            drafted += k; accepted += ac; produced += ac + 1; int nt = am[pend - 1 + ac];
            if (cp >= 0) cp = ac == k && ids[cp + k + 1] == nt ? cp + k + 1 : -1;
            if (ac == k) { n += T; p1 = q1; p2 = q2; ids[n] = nt; pend = 1; if (k) kd = kd * 2 + 1 > kmax ? kmax : kd * 2 + 1; }
            else { for (int il = 0; il < NB; il++) if (B[il].lin) { clEnqueueCopyBuffer(q, sS[il], B[il].S, 0, 0, 32 * 128 * 128 * 4, 0, 0, 0); clEnqueueCopyBuffer(q, sC[il], B[il].CW, 0, 0, 3 * 8192 * 4, 0, 0, 0); }
                if (NB > 1) clEnqueueCopyBuffer(q, sP, PH, 0, 0, 9 * 8192 * 4, 0, 0, 0);
                rej++; pend += ac; ids[n + pend] = nt; pend++; kd = k0; }
        }
        double dt = now() - tg; gen_am = 0;
        printf("generated %d tokens in %.3f s = %.1f tokens/s: %d passes, %d drafts, %d accepted, %d rounds went back\ngenerated ids:", produced, dt, produced / dt, passes, drafted, accepted, rej);
        for (int i = 0; i < produced; i++) printf("%c%d", i ? ',' : ' ', ids[nid + i]); putchar('\n'); fflush(stdout); pc_on = 0;
    }

int main(int c, char **v) {
    int batch = 128, reps = 1, a = 1, gen = 0; int64_t gp1 = -1, gp2 = -1; opt_xl = getenv("Q4G_XL") && atoi(getenv("Q4G_XL")); opt_xe = -1;   /* development: the Q8 weights in the layout of q8xb (the XMX kernel with block reads) and that kernel for every Q8 product */ const char *dumpname = 0, *keepname = 0, *mfile = 0;
    for (; a < c && v[a][0] == '-' && v[a][1] && !(v[a][1] >= '0' && v[a][1] <= '9'); a++) {
        if (!strcmp(v[a], "-p")) prof = 1;
        else if (!strcmp(v[a], "-S")) serve = 1;
        else if (!strcmp(v[a], "-a")) all = 1;
        else if (a + 1 < c && !strcmp(v[a], "-g")) gen = atoi(v[++a]);
        else if (a + 1 < c && !strcmp(v[a], "-n")) NB = atoi(v[++a]);
        else if (a + 1 < c && !strcmp(v[a], "-b")) batch = atoi(v[++a]);
        else if (a + 1 < c && !strcmp(v[a], "-r")) reps = atoi(v[++a]);
        else if (a + 1 < c && !strcmp(v[a], "-d")) dumpname = v[++a];
        else if (a + 1 < c && !strcmp(v[a], "-k")) keepname = v[++a];
        else if (a + 1 < c && !strcmp(v[a], "-M")) mfile = v[++a];
        else die("unknown option %s", v[a]);
    }
    if (c - a != 3 || batch < 1 || batch > TMAX || NB < 1 || NB > 40) die("usage: q4g [-n blocks] [-b batch] [-d dump] [-p] [-r repeats] <ids> <model part 1> <model part 2>");
    static int32_t ids[CTX]; int nid = 0, batch0 = batch; double absum[2] = {0, 0}; int abn[2] = {0, 0};
    for (char *s = v[a]; *s; ) { if (nid == CTX) die("this program takes up to %d tokens", CTX); ids[nid++] = strtol(s, &s, 10); if (*s == ',') s++; else if (*s) die("the ids are numbers separated by commas"); }
    gguf(v[a + 1]); gguf(v[a + 2]); gid(v[a + 1]); gid(v[a + 2]); if (mfile) gid(mfile);
    t_embd = find("token_embd.weight"); t_ple = find("per_layer_token_embd.weight");
    if (t_embd->type != IQ4_NL || t_ple->type != IQ4_NL) die("the embedding tables are not IQ4_NL");
    if (!getenv("Q4G_RAW") || atoi(getenv("Q4G_RAW"))) { raw_ids = ids; raw_n = nid; raw_e = malloc((size_t) CTX * 1152); raw_p = malloc((size_t) CTX * 1152);
        if (!raw_e || !raw_p || pthread_create(&raw_th, 0, raw_thread, 0)) die("the thread for the embedding rows"); raw_on = 1; }

    cl_platform_id pl; cl_int e;
    // The driver's batched dispatch (CsrDispatchMode 2): a kernel launch costs some 17 us instead
    // of 73, and a pass has 40 launches a block.  Its direct submission (Q4G_DS=2) is as fast but
    // gave wrong results now and then when the queue was finished often (-p).  Q4G_DS=0: neither.
    { int ds = getenv("Q4G_DS") ? atoi(getenv("Q4G_DS")) : 1;
      if (ds) setenv("NEOReadDebugKeys", "1", 0);
      if (ds == 1) setenv("CsrDispatchMode", "2", 0); else if (ds == 2) setenv("EnableDirectSubmission", "1", 0); }
    if (clGetPlatformIDs(1, &pl, 0) || clGetDeviceIDs(pl, 1 << 2, 1, &dev, 0)) die("no OpenCL GPU");
    // The expert products use Intel's matrix multiply-accumulate (XMX) where the device has it, with sub-groups of 8 (Arrow Lake's
    // Xe-LPG+): 5-6% faster at 512 tokens, the same sums.  Q4G_XE: 1 gate and up, 2 Q5_K down, 4 Q6_K down; 0 = none.
    { static char ext[16384]; size_t sg[8] = { 0 }, sgn = 0; int has = !clGetDeviceInfo(dev, 0x1030, sizeof ext - 1, ext, 0) && strstr(ext, "cl_intel_subgroup_matrix_multiply_accumulate");
        if (has && (clGetDeviceInfo(dev, 0x4108, sizeof sg, sg, &sgn) || sgn < sizeof sg[0] || sg[0] != 8)) has = 0;        // CL_DEVICE_SUB_GROUP_SIZES_INTEL: the smallest must be 8
        opt_xe = getenv("Q4G_XE") ? atoi(getenv("Q4G_XE")) : has ? 7 : 0; if (opt_xe && !has) die("Q4G_XE: this device has no matrix multiply-accumulate with sub-groups of 8"); }
    ctx = clCreateContext(0, 1, &dev, 0, 0, &e); q = clCreateCommandQueue(ctx, dev, 0, &e);
    char path[4096]; ssize_t pl_ = readlink("/proc/self/exe", path, sizeof path - 32); if (pl_ < 0) die("readlink");
    path[pl_] = 0; strcpy(strrchr(path, '/'), "/../gpu/q4g.cl");
    FILE *f = fopen(path, "rb"); if (!f) die("cannot read %s", path);
    static char src[1 << 17]; src[fread(src, 1, sizeof src - 1, f)] = 0; fclose(f);
    char opt[512]; double t0 = now();
    if (getenv("Q4G_GE")) GE = atoi(getenv("Q4G_GE"));
    if (getenv("Q4G_FUSE")) opt_fuse = atoi(getenv("Q4G_FUSE"));
    if (getenv("Q4G_D4")) opt_d4 = atoi(getenv("Q4G_D4"));
    if (getenv("Q4G_G4")) opt_g4 = atoi(getenv("Q4G_G4"));
    if (getenv("Q4G_FG")) FG = atoi(getenv("Q4G_FG"));
    if (getenv("Q4G_PLE")) opt_ple = atoi(getenv("Q4G_PLE"));
    if (getenv("Q4G_R2")) opt_r2 = atoi(getenv("Q4G_R2"));
    if (getenv("Q4G_G")) G = atoi(getenv("Q4G_G"));
    if (getenv("Q4G_RB")) opt_rb = atoi(getenv("Q4G_RB"));
    if (getenv("Q4G_ENQ")) opt_enq = atoi(getenv("Q4G_ENQ"));
    if (getenv("Q4G_RBF")) opt_rbf = atoi(getenv("Q4G_RBF"));
    int rb0 = opt_rb, rbf0 = opt_rbf, adt = getenv("Q4G_ADT") ? atoi(getenv("Q4G_ADT")) : 1;
    if (getenv("Q4G_G2")) G2 = atoi(getenv("Q4G_G2"));
    if (getenv("Q4G_NR")) NR = atoi(getenv("Q4G_NR"));
    if (getenv("Q4G_R2")) opt_r2 = atoi(getenv("Q4G_R2"));
    int r20 = opt_r2 ? opt_r2 : 2; cl_kernel kna[2] = { 0, 0 }, kao[2] = { 0, 0 };     // Q4G_AB=nalt: q8pn built with the options in Q4G_NALT added (on) against the usual one
    // -cl-no-subgroup-ifp (threads scheduled by age instead of round robin) measured 2026-12-13: no difference
    // (1.56-1.59 s with it on the main programs, the XMX programs, both or neither); not used
#define NOIFP ""
    const char *xo = getenv("Q4G_CLOPT") ? getenv("Q4G_CLOPT") : NOIFP;
    if (GE < 1 || GE > GEMAX || FG < 1 || FG > 8) die("Q4G_GE is 1 to 16, Q4G_FG 1 to 8");
    sprintf(opt, "-cl-std=CL3.0 %s -DG=%d -DGE=%d -DFG=%d -DG2=%d -DTS=%d -DADT=%d -DNR=%d", xo, G, GE, FG, G2, TMAX, adt, NR); cl_program p = build(src, opt);
    prog0 = p;
    strcat(opt, " -DFIVE"); cl_program p5 = build(src, opt);
#define K(n) k_##n = kern(p, #n)
    K(q80); K(q8k); K(q8p); K(f32p); K(q6k); K(rmsn); K(hc_mix); K(hc_comb); K(conv4); K(win_upd); K(delta); K(rope); K(st16); K(att_sc); K(att_sm); K(att_out); K(ipool); K(iscore); K(isel);
    K(route); K(group); K(ffn_sum); K(ple_gate); K(ple_gv); K(f32w); K(f32h); K(f32x); K(q8p2); K(q8pn); K(group2); K(hc_comb2); K(rss2);
    if (opt_xe) { if (GE != 4 && GE != 8) die("Q4G_XE needs groups of 4 or 8 tokens"); char ox[700];
        sprintf(ox, "-cl-std=CL3.0 %s -DXE -DG=%d -DGE=%d -DFG=%d -DG2=%d -DTS=%d -DADT=%d -DNR=%d", getenv("Q4G_XEOPT") ? getenv("Q4G_XEOPT") : NOIFP, G, GE, FG, G2, TMAX, adt, NR);
        cl_program px = build(src, ox); k_kqx4 = kern(px, "kqx"); k_kq6x = kern(px, "kq6x"); strcat(ox, " -DFIVE"); k_kqx5 = kern(build(src, ox), "kqx"); }
    k_kq4 = kern(p, "kq"); k_kq5 = kern(p5, "kq"); k_kq6 = kern(p, "kq6"); k_kq24 = kern(p, "kq2"); k_kq25 = kern(p5, "kq2"); k_delta4 = kern(p, "delta4"); k_att_sc2 = kern(p, "att_sc2"); k_rss = kern(p, "rss"); k_q80n = kern(p, "q80n"); k_hc_mix2 = kern(p, "hc_mix2");
    sprintf(opt, "-cl-std=CL3.0 -DG=4 -DGE=%d -DFG=%d -DTS=%d -DADT=%d", GE, FG, TMAX, adt); k_q8p4 = kern(build(src, opt), "q8p");
    sprintf(opt, "-cl-std=CL3.0 -DG=1 -DGE=%d -DFG=%d -DTS=%d -DADT=%d", GE, FG, TMAX, adt); k_q8p1 = kern(build(src, opt), "q8p");     // a pass of one token
    if (getenv("Q4G_X8")) opt_x8 = atoi(getenv("Q4G_X8")); if (getenv("Q4G_XNA")) XNA = atoi(getenv("Q4G_XNA")); if (getenv("Q4G_X8T")) x8t = atoi(getenv("Q4G_X8T")); if (getenv("Q4G_X8N")) x8n = atoi(getenv("Q4G_X8N")); if (getenv("Q4G_X8R")) x8r = atoi(getenv("Q4G_X8R"));
    if (adt && (opt_x8 || getenv("Q4G_AB"))) { sprintf(opt, "-cl-std=CL3.0 %s -DG=%d -DGE=%d -DFG=%d -DTS=%d -DADT=1 -DXNA=%d", getenv("Q4G_XOPT") ? getenv("Q4G_XOPT") : "-cl-intel-256-GRF-per-thread", G, GE, FG, TMAX, XNA); k_q8x = kern(build(src, opt), "q8x"); }
    if (opt_xl) { sprintf(opt, "-cl-std=CL3.0 %s -DG=%d -DGE=%d -DFG=%d -DTS=%d -DADT=1 -DXNA=%d", getenv("Q4G_XOPT") ? getenv("Q4G_XOPT") : "", G, GE, FG, TMAX, XNA); k_q8xb = kern(build(src, opt), "q8xb"); }
    if (getenv("Q4G_SGT")) sgt = atoi(getenv("Q4G_SGT")); if (getenv("Q4G_SGT2")) sgt2 = atoi(getenv("Q4G_SGT2")); if (getenv("Q4G_SGK")) sgk = atoi(getenv("Q4G_SGK")); if (getenv("Q4G_SG1")) sg1 = atoi(getenv("Q4G_SG1"));     // few rows: smaller groups, more work items
    { char o2[600]; sprintf(o2, "-cl-std=CL3.0 %s -DG=%d -DGE=%d -DFG=%d -DG2=%d -DTS=%d -DADT=%d -DNR=%d", getenv("Q4G_NOPT") ? getenv("Q4G_NOPT") : "-cl-intel-256-GRF-per-thread", G, GE, FG, G2, TMAX, adt, NR); k_q8pn = kern(build(src, o2), "q8pn"); kna[1] = k_q8pn;
        if (getenv("Q4G_NALT")) { strcat(o2, " "); strcat(o2, getenv("Q4G_NALT")); kna[0] = kern(build(src, o2), "q8pn"); } }
    if (getenv("Q4G_NRF")) NRF = atoi(getenv("Q4G_NRF"));
    if (getenv("Q4G_RT")) opt_rt = atoi(getenv("Q4G_RT"));
    int ple0 = opt_ple, rt0 = opt_rt;
    { char o2[600]; sprintf(o2, "-cl-std=CL3.0 %s -DG=%d -DGE=%d -DFG=%d -DTS=%d -DADT=%d -DNRF=%d", getenv("Q4G_FOPT") ? getenv("Q4G_FOPT") : "-cl-intel-256-GRF-per-thread", G, GE, FG, TMAX, adt, NRF); k_f32n = kern(build(src, o2), "f32n"); }
    if (getenv("Q4G_NRM")) NRm = atoi(getenv("Q4G_NRM"));
    if (getenv("Q4G_G2M")) G2m = atoi(getenv("Q4G_G2M"));
    if (getenv("Q4G_DNK")) opt_dnk = atoi(getenv("Q4G_DNK"));
    if (getenv("Q4G_UPK")) opt_upk = atoi(getenv("Q4G_UPK"));
    int dnk0 = opt_dnk, upk0 = opt_upk;
    { char o2[600]; sprintf(o2, "-cl-std=CL3.0 %s -DG=%d -DGE=%d -DFG=%d -DG2=%d -DTS=%d -DADT=%d -DNR=%d", getenv("Q4G_MOPT") ? getenv("Q4G_MOPT") : "-cl-intel-256-GRF-per-thread", G, GE, FG, G2m, TMAX, adt, NRm); k_q8pm = kern(build(src, o2), "q8pn"); }
    if (getenv("Q4G_NRE")) NRE = atoi(getenv("Q4G_NRE"));
    if (getenv("Q4G_EN")) opt_en = atoi(getenv("Q4G_EN"));
    int en0 = opt_en, enoff = getenv("Q4G_ENOFF") ? atoi(getenv("Q4G_ENOFF")) : 0;
    { char o2[600]; sprintf(o2, "-cl-std=CL3.0 %s -DG=%d -DGE=%d -DFG=%d -DG2=%d -DTS=%d -DADT=%d -DNR=%d -DNRE=%d", getenv("Q4G_EOPT") ? getenv("Q4G_EOPT") : "-cl-intel-256-GRF-per-thread", G, GE, FG, G2, TMAX, adt, NR, NRE);
        k_kqn4 = kern(build(src, o2), "kqn"); strcat(o2, " -DFIVE"); k_kqn5 = kern(build(src, o2), "kqn"); }
    { char o2[600]; sprintf(o2, "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -DG=%d -DGE=%d -DFG=%d -DTS=%d -DADT=%d", G, GE, FG, TMAX, adt); cl_program pa = build(src, o2); if (!getenv("Q4G_ATT128")) k_att_sc2 = kern(pa, "att_sc2"); k_att_scn = kern(pa, "att_scn"); kao[0] = k_att_out; kao[1] = kern(pa, "att_out"); if (!getenv("Q4G_AO128")) k_att_out = kao[1]; }
    { char o2[600]; sprintf(o2, "-cl-std=CL3.0 %s -DG=%d -DGE=%d -DFG=%d -DTS=%d -DADT=%d", getenv("Q4G_K6OPT") ? getenv("Q4G_K6OPT") : "-DK6ALT", G, GE, FG, TMAX, adt); k_kq6a = kern(build(src, o2), "kq6");
      sprintf(o2, "-cl-std=CL3.0 %s -DG=%d -DGE=%d -DFG=%d -DTS=%d -DADT=%d -DFIVE", getenv("Q4G_K5OPT") ? getenv("Q4G_K5OPT") : "-DK5ALT", G, GE, FG, TMAX, adt); cl_program pk = build(src, o2); k_kq5a = kern(pk, "kq"); k_kq25a = kern(pk, "kq2"); }
    if (getenv("Q4G_K6")) opt_k6 = atoi(getenv("Q4G_K6"));
    { char o2[600]; sprintf(o2, "-cl-std=CL3.0 %s -DG=%d -DGE=%d -DFG=%d -DTS=%d -DADT=%d", getenv("Q4G_K6NOPT") ? getenv("Q4G_K6NOPT") : "-cl-intel-256-GRF-per-thread", G, GE, FG, TMAX, adt); k_kq6n = kern(build(src, o2), "kq6n"); }
    int k60 = opt_k6 ? opt_k6 : 2;
    if (getenv("Q4G_K5")) opt_k5 = atoi(getenv("Q4G_K5"));
    k_dprep = kern(p, "dprep"); k_delta_p[0] = kern(p, "delta_p"); { char o2[600]; sprintf(o2, "%s -DUSEMAD", opt); k_delta_p[1] = kern(build(src, o2), "delta_p");
        sprintf(o2, "%s -cl-intel-256-GRF-per-thread", opt); k_delta_p[2] = kern(build(src, o2), "delta_r"); k_delta_p[3] = kern(p, "delta_r");
        if (getenv("Q4G_DL")) opt_dl = atoi(getenv("Q4G_DL"));
        if (getenv("Q4G_DC")) opt_dc = atoi(getenv("Q4G_DC"));
        if (opt_dc || (getenv("Q4G_AB") && !strcmp(getenv("Q4G_AB"), "dc"))) { int c0 = opt_dc ? opt_dc : 16; char o3[700];
            sprintf(o3, "-cl-std=CL3.0 -DDCH=%d %s -DG=%d -DGE=%d -DFG=%d -DG2=%d -DTS=%d -DADT=%d -DNR=%d", c0, getenv("Q4G_DCOPT") ? getenv("Q4G_DCOPT") : "-cl-intel-256-GRF-per-thread", G, GE, FG, G2, TMAX, adt, NR);
            cl_program pc = build(src, o3); k_dchp = kern(pc, "dchp"); k_delta_c = kern(pc, "delta_c"); dc0 = c0;
            bDP = rwbuf((size_t) 32 * ((TMAX + c0 - 1) / c0) * (2 * c0 * c0 + 3 * c0) * 4); }
        if (opt_dl || (getenv("Q4G_AB") && !strcmp(getenv("Q4G_AB"), "dl"))) { int dlb = opt_dl ? opt_dl : 4; sprintf(o2, "-cl-std=CL3.0 -DDL=%d %s -DG=%d -DGE=%d -DFG=%d -DG2=%d -DTS=%d -DADT=%d -DNR=%d", dlb, getenv("Q4G_DLOPT") ? getenv("Q4G_DLOPT") : "-cl-intel-256-GRF-per-thread", G, GE, FG, G2, TMAX, adt, NR);   /* its own options: the string opt holds whichever program was built last */ k_delta_l = kern(build(src, o2), "delta_l"); dl0 = dlb; } }
    if (getenv("Q4G_DP")) opt_dp = atoi(getenv("Q4G_DP"));
    int dp0 = opt_dp, dpoff = getenv("Q4G_DPOFF") ? atoi(getenv("Q4G_DPOFF")) : 0;
    if (getenv("Q4G_WMIN")) opt_wmin = atof(getenv("Q4G_WMIN")); wstat = getenv("Q4G_WSTAT") != 0; double wmin0 = opt_wmin;
    cl_kernel kmg[2] = { k_hc_mix2, 0 };            // Q4G_AB=mg: hc_mix2 built with the options in Q4G_MGOPT (default -cl-fast-relaxed-math)
    if (getenv("Q4G_AB") && !strcmp(getenv("Q4G_AB"), "mg")) { sprintf(opt, "-cl-std=CL3.0 %s -DG=%d -DGE=%d -DFG=%d -DTS=%d -DADT=%d", getenv("Q4G_MGOPT") ? getenv("Q4G_MGOPT") : "-cl-fast-relaxed-math", G, GE, FG, TMAX, adt); kmg[1] = kern(build(src, opt), "hc_mix2"); }
    cl_kernel kad[2][4] = { { 0 } }; kad[adt][0] = k_q80; kad[adt][1] = k_q80n; kad[adt][2] = k_q8p; kad[adt][3] = k_q8pn;
    if (getenv("Q4G_AB") && !strcmp(getenv("Q4G_AB"), "adt")) {              // development: the other layout of the scales
        sprintf(opt, "-cl-std=CL3.0 %s -DG=%d -DGE=%d -DFG=%d -DG2=%d -DTS=%d -DADT=%d", xo, G, GE, FG, G2, TMAX, !adt); cl_program pa = build(src, opt);
        kad[!adt][0] = kern(pa, "q80"); kad[!adt][1] = kern(pa, "q80n"); kad[!adt][2] = kern(pa, "q8p");
        sprintf(opt, "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread -DG=%d -DGE=%d -DFG=%d -DG2=%d -DTS=%d -DADT=%d -DNR=%d", G, GE, FG, G2, TMAX, !adt, NR); kad[!adt][3] = kern(build(src, opt), "q8pn"); }
    fprintf(stderr, "q4g: kernels built in %.1f s\n", now() - t0); t0 = now();
    if (getenv("Q4G_BLK0")) blk0 = atoi(getenv("Q4G_BLK0"));
    if (getenv("Q4G_THP")) opt_thp = atoi(getenv("Q4G_THP"));
    if (getenv("Q4G_DROP")) opt_drop = atoi(getenv("Q4G_DROP"));
    if (getenv("Q4G_CD")) opt_cd = atoi(getenv("Q4G_CD"));
    cd_fast = opt_cd == 2; int cd0 = opt_cd ? opt_cd : 1;
    if (getenv("Q4G_CT")) cd_nt = atoi(getenv("Q4G_CT"));
    if (cd_nt < 1) cd_nt = 1;
    if (getenv("Q4G_ATT")) opt_att = atoi(getenv("Q4G_ATT"));
    if (getenv("Q4G_AHEAD")) opt_ahead = atoi(getenv("Q4G_AHEAD"));
    { int nt = getenv("Q4G_LT") ? atoi(getenv("Q4G_LT")) : 4; if (nt < 1) nt = 1; if (nt > 16) nt = 16;     // loading threads (Q4G_LT): 4 load 22 GiB in 11.1 s where one takes 14.5 s; the disk bounds it
      pthread_t th[16], pt; load_next = 0;
      if (getenv("Q4G_PIN")) opt_pin = atoi(getenv("Q4G_PIN"));
      if (opt_pin) { cl_int e; k_touch = kern(p, "touch"); k_msum = kern(p, "msum"); b_touch = clCreateBuffer(ctx, CL_RW, 4096, 0, &e); if (e) die("buffer (%d)", e); if (pthread_create(&pt, 0, pin_thread, 0)) die("pthread_create"); }
      for (int i = 1; i < nt; i++) if (pthread_create(&th[i], 0, load_thread, 0)) die("pthread_create");
      load_thread(0); for (int i = 1; i < nt; i++) pthread_join(th[i], 0);
      if (opt_pin) { __atomic_store_n(&pin_done, 1, __ATOMIC_SEQ_CST); pthread_join(pt, 0); } }
    o_norm = w_f32(find("output_hc_norm.weight")); o_down = w_q8(find("output_hc_down.weight")); o_up = w_q8(find("output_hc_up.weight"));
    tens *ow = find("output.weight"); if (ow->type != Q6_K) die("the output layer is not Q6_K"); o_w = w_raw(ow);
    fprintf(stderr, "q4g: %d blocks, %.2f GiB of weights in %.1f s\n", NB, host_bytes / 1073741824.0, now() - t0);

    // The work buffers are as large as the batches of this run need (TB tokens), not as the largest batch the program takes:
    // with all of them at 1024 tokens the process was 0.3 GiB larger, and the machine has little to spare.
    size_t TB = getenv("Q4G_AB") && !strcmp(getenv("Q4G_AB"), "b2") ? (size_t) batch * 2 : (size_t) batch; if (TB > TMAX) die("batches of up to %d tokens", TMAX); if (TB < 16) TB = 16;
    size_t P = (size_t) TB * 8; NG = 0;
    bR = rwbuf(TB * 8192 * 4); bXn = rwbuf(TB * 8192 * 4); bLi = rwbuf(TB * 260 * 4); bAq = rwbuf(TB * 8192); bAd = rwbuf(TMAX * 256 * 4);
    bGate = rwbuf(TB * 8192 * 4); bX = rwbuf(TB * 2048 * 4); bPz = rwbuf(TB * 12288 * 4); bCv = rwbuf(TB * 8192 * 4); bQk = rwbuf(TB * 4096 * 4);
    bBa = rwbuf(TB * 64 * 4); bDo = rwbuf(TB * 4096 * 4); bOn = rwbuf(TB * 4096 * 4); bA = rwbuf(TB * 2048 * 4); bKf = rwbuf(TB * 512 * 4);
    bVf = rwbuf(TB * 512 * 4); bQn = rwbuf(TB * 4096 * 4); bKn = rwbuf(TB * 512 * 4); bOf = rwbuf(TB * 4096 * 4); bLg = rwbuf(TB * 257 * 4); bSc = rwbuf((size_t) TB * 16 * NCMAX * 4); bSc2 = rwbuf((size_t) TB * (CTX / 4) * 4); bIdx = rwbuf((size_t) TB * NCMAX * 4); bNsel = rwbuf(TB * 4); bIq = rwbuf(TB * 512 * 4);
    bSS = rwbuf(TB * 4 * 128 * 4); if (getenv("Q4G_SS")) opt_ss = atoi(getenv("Q4G_SS"));
    bSel = rwbuf(P * 4); bWt = rwbuf(P * 4); bSlot = rwbuf(P * 4); bGrp = rwbuf((P + 256) * (GEMAX + 3) * 4);
    bAq2 = rwbuf(TB * 2048); bAd2 = rwbuf(TB * 8 * 4); bBs2 = rwbuf(TB * 128 * 2); bGt = rwbuf(P * 512 * 4); bUp = rwbuf(P * 512 * 4);
    bAq3 = rwbuf(P * 512); bAd3 = rwbuf(P * 2 * 4); bBs3 = rwbuf(P * 32 * 2); bEx = rwbuf(P * 2048 * 4); bSg = rwbuf(TB * 512 * 4); bSu = rwbuf(TB * 512 * 4);
    bSh = rwbuf(TB * 2048 * 4); bF = rwbuf(TB * 2048 * 4); bPle = rwbuf(TB * 2048 * 4); bG4 = rwbuf(TB * 4 * 4); bG4x = rwbuf(TB * 4 * 4); bLogits = rwbuf((size_t) NVOC * 4);
    dtmp = malloc((size_t) TMAX * 12288 * 4); float *logits = malloc((size_t) NVOC * 4);
    if (dumpname && !(dumpf = fopen(dumpname, "wb"))) die("cannot write %s", dumpname);
    clFinish(q);

    if (getenv("Q4G_NOP")) { int n = atoi(getenv("Q4G_NOP")); T = 16;       // development: the cost of launching a kernel
        for (int big = 0; big < 2; big++) { double a = now(); for (int i = 0; i < n; i++) { args(k_rss, "mm", bR, bG4x); run(k_rss, 4, big ? 512 : 1); } clFinish(q);
            fprintf(stderr, "q4g: %d launches of rss over %d tokens: %.1f us each\n", n, big ? 512 : 1, (now() - a) * 1e6 / n); } }
    if (getenv("Q4G_FMAP")) {          // development: does the driver take a buffer that is the mapped model file itself, and without a copy?
#define RSSLINE(tag) { FILE *g = fopen("/proc/self/status", "r"); char l[256]; while (g && fgets(l, sizeof l, g)) if (!strncmp(l, "RssAnon", 7) || !strncmp(l, "RssFile", 7)) { l[strlen(l) - 1] = 0; fprintf(stderr, "q4g: %s: %s\n", tag, l); } if (g) fclose(g); }
        tens *x = find("blk.%d.ffn_gate_exps.weight", 0); uintptr_t d = (uintptr_t) x->data, a0 = d & ~(uintptr_t) 4095; size_t len = pg(x->size + (d - a0)); cl_int e; double ta = now();
        RSSLINE("before")
        cl_mem m = clCreateBuffer(ctx, CL_RO | CL_USE_HOST, len, (void *) a0, &e);
        fprintf(stderr, "q4g: buffer of %.0f MB on the file mapping: error %d, %.1f ms\n", len / 1e6, e, (now() - ta) * 1e3);
        RSSLINE("after creating the buffer")
        if (!e) { cl_kernel k = kern(p, "msum"); static int32_t out[1024]; args(k, "mm", m, bLogits); run(k, 1024, 0); clFinish(q);
            clEnqueueReadBuffer(q, bLogits, 1, 0, sizeof out, out, 0, 0, 0); int bad = 0;
            for (int i = 0; i < 1024; i++) { int32_t sum = 0; const int32_t *w = (const int32_t *) a0 + i * 1024; for (int j = 0; j < 1024; j++) sum += w[j]; bad += sum != out[i]; }
            fprintf(stderr, "q4g: 1024 sums of 4096 bytes read by the GPU from the file mapping: %d differ from the host's\n", bad);
            for (int i = 0; i < 3; i++) { ta = now(); run(k, len / 4096, 0); clFinish(q); fprintf(stderr, "q4g: %.0f MB of the file mapping read in %.1f ms\n", len / 1e6, (now() - ta) * 1e3); }
            RSSLINE("after the GPU read it") } }
    if (getenv("Q4G_BW")) { cl_kernel k = kern(p, "msum"); size_t n = (size_t) 256 * 512 * 1152 / 4096;      // development: the gate stacks of blocks 0 and 1, 151 MB each
        for (int i = 0; i < 6; i++) { double a = now(); args(k, "mm", B[i & 1].eg, bLogits); run(k, n, 0); clFinish(q);
            fprintf(stderr, "q4g: %.0f MB read in %.2f ms: %.1f GB/s\n", n * 4096 / 1e6, (now() - a) * 1e3, n * 4096 / 1e9 / (now() - a)); } }
    if (raw_on) pthread_join(raw_th, 0);
    if (getenv("Q4G_WARM") && atoi(getenv("Q4G_WARM")) > 0) {          // a short pass before the first one (then the state is cleared again)
        int nw = atoi(getenv("Q4G_WARM")); if (nw > nid) nw = nid; if (nw > batch) nw = batch; double tw = now(); int64_t p1 = -1, p2 = -1;
        pos0 = 0; T = nw; TG = (T + G - 1) / G; NG = T * 8 / GE + (T * 8 < 256 && !opt_gp ? T * 8 : 256);
        pass(ids, &p1, &p2, logits); clFinish(q); reset_state(); clFinish(q);
        fprintf(stderr, "q4g: warm-up pass of %d tokens in %.1f ms\n", nw, (now() - tw) * 1e3); }
    for (int rep = 0; rep < reps; rep++) {
        if (rep) reset_state();
        const char *ab = getenv("Q4G_AB");                          // development: one switch on in even runs, off in odd runs
        if (ab) { int on = !(rep & 1);
            if (!strcmp(ab, "dc")) opt_dc = on * dc0; else if (!strcmp(ab, "dl")) opt_dl = on * dl0; else if (!strcmp(ab, "x8")) opt_x8 = on; else if (!strcmp(ab, "wm")) opt_wmin = on ? wmin0 : 0; else if (!strcmp(ab, "mg")) k_hc_mix2 = kmg[on]; else if (!strcmp(ab, "xq")) opt_xq = on; else if (!strcmp(ab, "xm")) opt_xm = on * (getenv("Q4G_XMM") ? atoi(getenv("Q4G_XMM")) : 15); else if (!strcmp(ab, "sg")) opt_sg = on; else if (!strcmp(ab, "fuse")) opt_fuse = on; else if (!strcmp(ab, "d4")) opt_d4 = on; else if (!strcmp(ab, "g4")) opt_g4 = on; else if (!strcmp(ab, "att")) opt_att = on; else if (!strcmp(ab, "attn")) opt_att = on * 2; else if (!strcmp(ab, "mx")) opt_mx = on; else if (!strcmp(ab, "rt")) opt_rt = on; else if (!strcmp(ab, "ple1")) opt_ple = on; else if (!strcmp(ab, "ple2")) opt_ple = on * 2; else if (!strcmp(ab, "r2")) opt_r2 = on * r20; else if (!strcmp(ab, "adt")) { k_q80 = kad[on][0]; k_q80n = kad[on][1]; k_q8p = kad[on][2]; k_q8pn = kad[on][3]; } else if (!strcmp(ab, "dp")) opt_dp = on ? dp0 : dpoff; else if (!strcmp(ab, "gp")) opt_gp = on; else if (!strcmp(ab, "ss")) opt_ss = on; else if (!strcmp(ab, "cd")) { opt_cd = on * cd0; cd_fast = opt_cd == 2; } else if (!strcmp(ab, "ao")) k_att_out = kao[on]; else if (!strcmp(ab, "k6")) opt_k6 = on * k60; else if (!strcmp(ab, "k5")) opt_k5 = on; else if (!strcmp(ab, "plen")) opt_ple = on ? 4 : ple0 == 4 ? 1 : ple0; else if (!strcmp(ab, "rtn")) opt_rt = on ? 2 : rt0 == 2 ? 0 : rt0; else if (!strcmp(ab, "dnk")) opt_dnk = on ? dnk0 : -1; else if (!strcmp(ab, "upk")) opt_upk = on ? upk0 : -1; else if (!strcmp(ab, "extra")) opt_extra = on * 20; else if (!strcmp(ab, "nalt")) k_q8pn = kna[!on]; else if (!strcmp(ab, "en")) opt_en = on ? en0 : enoff; else if (!strcmp(ab, "rb")) { opt_rb = on ? rb0 : 0; opt_rbf = on ? rbf0 : 0; }
            else if (!strcmp(ab, "b2")) batch = on ? batch0 * 2 : batch0; else die("Q4G_AB is fuse, d4, g4 or b2"); }
        if (prof) { for (int i = 0; i < nst; i++) st[i].s = 0; cur = -1; }    // the profile shows the last run
        int64_t prev1 = -1, prev2 = -1; double tr = now(), tfirst = 0;
        for (pos0 = 0; pos0 < nid; pos0 += T) {
            T = nid - pos0 < batch ? nid - pos0 : batch; TG = (T + G - 1) / G; NG = T * 8 / GE + (T * 8 < 256 && !opt_gp ? T * 8 : 256);   // groups: at most one partly filled per expert in use
            double tb = now();
            pass(ids + pos0, &prev1, &prev2, logits); clFinish(q);
            int best = 0; for (int i = 1; i < NVOC; i++) if (logits[i] > logits[best]) best = i;
            double dt = now() - tb; if (pos0 == 0) tfirst = dt;
            int mhz = 0; { FILE *g = fopen("/sys/class/drm/card1/gt_act_freq_mhz", "r"); if (g) { if (fscanf(g, "%d", &mhz) != 1) mhz = 0; fclose(g); } }
            if (all) report(pos0 + T - 1, logits, pos0 + T < nid ? ids[pos0 + T] : -1);
            printf("run %d: tokens %d..%d: %.1f ms, %.1f tokens/s, argmax after the last %d (%.3f), GPU at %d MHz\n", rep, pos0, pos0 + T - 1, dt * 1e3, T / dt, best, logits[best], mhz);
        }
        double dt = now() - tr; gp1 = prev1; gp2 = prev2;
        if (rep >= 2) { absum[rep & 1] += dt; abn[rep & 1]++; }
        printf("run %d: %d tokens in %.3f s = %.1f tokens/s", rep, nid, dt, nid / dt);
        if (nid > batch) printf(" (%.1f without the first batch)", (nid - batch) / (dt - tfirst));
        putchar('\n');
        if (dumpf) { fclose(dumpf); dumpf = 0; }
        if (keepname && rep == reps - 1) { double tk = now(); write_keep(keepname, ids, nid, prev1, prev2); fprintf(stderr, "q4g: state of %d tokens written to %s in %.2f s\n", nid, keepname, now() - tk); }
    }
    if (getenv("Q4G_AB") && abn[0] && abn[1])
        printf("A/B %s: on %.3f s (%d runs), off %.3f s (%d runs), on is %.1f%% %s\n", getenv("Q4G_AB"), absum[0] / abn[0], abn[0], absum[1] / abn[1], abn[1],
               100 * fabs(1 - (absum[0] / abn[0]) / (absum[1] / abn[1])), absum[0] / abn[0] < absum[1] / abn[1] ? "faster" : "slower");
    if (gen > 0) generate(ids, nid, gen, batch, gp1, gp2, logits);
    // -S: a line of standard input is "<ids>" or "<ids> <keep file>"; the weights stay loaded, so a
    // prompt costs its pass alone (the load is 11 s, and 22 GiB stay in use until the input ends).
    if (serve) { static char line[CTX * 8]; printf("ready\n"); fflush(stdout);
        while (fgets(line, sizeof line, stdin)) { double tr = now(); char *s2 = line; nid = 0;
            while (*s2 >= '0' && *s2 <= '9') { if (nid == CTX) die("this program takes up to %d tokens", CTX); ids[nid++] = strtol(s2, &s2, 10); if (*s2 == ',') s2++; }
            if (!nid) continue;
            char *kf = 0; while (*s2 == ' ') s2++; if (*s2 && *s2 != '\n') { kf = s2; s2[strcspn(s2, "\n")] = 0; }
            int gn = 0; if (kf && kf[0] == 'g' && kf[1] >= '0' && kf[1] <= '9') { gn = atoi(kf + 1); kf = 0; }       // "<ids> g<n>": generate n tokens after the prompt
            if (raw_e) { raw_n = nid; raw_thread(0); raw_on = 1; } reset_state(); int64_t prev1 = -1, prev2 = -1; int best = 0;
            for (pos0 = 0; pos0 < nid; pos0 += T) {
                T = nid - pos0 < batch ? nid - pos0 : batch; TG = (T + G - 1) / G; NG = T * 8 / GE + (T * 8 < 256 && !opt_gp ? T * 8 : 256);
                pass(ids + pos0, &prev1, &prev2, logits); clFinish(q); }
            for (int i = 1; i < NVOC; i++) if (logits[i] > logits[best]) best = i;
            double dt = now() - tr; if (kf) write_keep(kf, ids, nid, prev1, prev2);
            printf("served %d tokens in %.3f s = %.1f tokens/s, argmax after the last %d (%.3f)%s%s\n", nid, dt, nid / dt, best, logits[best], kf ? ", state written to " : "", kf ? kf : ""); fflush(stdout); 
            if (gn > 0 && nid + gn + HMAX < CTX) generate(ids, nid, gn, batch, prev1, prev2, logits); } }
    if (wstat) fprintf(stderr, "q4g: %ld of %ld token-expert pairs left out (%.1f%%)\n", wst[0], wst[1], 100.0 * wst[0] / (wst[1] ? wst[1] : 1));
    if (prof) { stage("end"); double sum = 0; for (int i = 0; i < nst; i++) sum += st[i].s;
        for (int i = 0; i < nst; i++) if (st[i].s > 0) printf("%-32s %8.1f ms %5.1f%%\n", st[i].name, st[i].s * 1e3, 100 * st[i].s / sum); }
    return 0;
}
