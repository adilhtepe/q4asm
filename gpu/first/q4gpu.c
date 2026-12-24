// q4gpu: the iGPU helper of q4asm (the former laptop branch).  See zgpu.s beside this file
// for the engine's side.  NOT BUILT, and not usable with the engine as it is: it expects
// the Q8R rows of fa0f1f3 (see the head of zgpu.s).  Kept as the record of the first design.
//
// Maps the engine's copy of the weights (/dev/shm/q4asm-w) and the mailbox
// (/dev/shm/q4asm-gpu), then answers requests: rows of a Q8R tensor times T activations.
// The sums are formed exactly as kern_q8r_m (src/qdot.s) forms them: per step of eight
// blocks the integer sums of the blocks, converted to float, times (weight scale *
// activation scale), added to eight accumulators; at the end (lanes 0..3 + lanes 4..7),
// then (x0 + x1) + (x2 + x3).  No fused multiply-add, no reordering: a row is the same
// bit for bit whether a CPU kernel or this program computed it.
//
// OpenCL through libOpenCL.so.1; its few prototypes are declared here because the headers
// are not installed on the laptop.
//   gcc -O2 -o build/q4gpu tools/q4gpu.c -l:libOpenCL.so.1
//   build/q4gpu          (start it after q4asm; it waits for the two files, then removes
//                         their names so the memory goes when both processes end)
#define _GNU_SOURCE
#include <fcntl.h>
#include <sched.h>
#include <linux/futex.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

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
cl_int clEnqueueWriteBuffer(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *, cl_uint, void *, void *);
cl_int clFinish(cl_command_queue);
#define CL_DEVICE_TYPE_GPU (1 << 2)
#define CL_MEM_READ_WRITE (1 << 0)
#define CL_MEM_READ_ONLY (1 << 2)
#define CL_MEM_USE_HOST_PTR (1 << 3)
#define CL_MEM_COPY_HOST_PTR (1 << 5)
#ifndef WMODE
#define WMODE CL_MEM_COPY_HOST_PTR
#endif
#define CL_PROGRAM_BUILD_LOG 0x1183

// The mailbox, as src/zgpu.s lays it out.
enum { MB_READY = 0, MB_REQ = 4, MB_DONE = 8, MB_WOFF = 16, MB_NROWS = 24, MB_NIN = 32, MB_RB = 40,
       MB_T = 48, MB_AKEY = 56, MB_WSIZE = 64, MB_TOFF = 72, MB_TSIZE = 80, MB_ACTQ = 4096, MB_ACTD = 4096 + 256 * 8192,
       MB_RES = 4 << 20, MB_RESMAX = 28 << 20, MB_SIZE = 32 << 20 };

#ifndef G
#define G 16                        // activations per work item (measured: 16 to 32 is best)
#endif
#define STR2(x) #x
#define STR(x) STR2(x)

static const char *src =
"#pragma OPENCL FP_CONTRACT OFF\n"
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"#define G " STR(G) "\n"
"// One block of 32 weights (lane L of the step) against the G activations of the work item.\n"
"#define BLK(L) { \\\n"
"    int b = s * 8 + L; \\\n"
"    char16 x0 = as_char16(vload16(0, val + 32 * b) ^ (uchar16) 0x80); \\\n"
"    char16 x1 = as_char16(vload16(1, val + 32 * b) ^ (uchar16) 0x80); \\\n"
"    float sw = vload_half(b, (const __global half *) row); \\\n"
"    for (int g = 0; g < G; g++) { \\\n"
"      const __global char *a = aq + (long) tt[g] * n + 32 * b; \\\n"
"      char16 a0 = vload16(0, a), a1 = vload16(1, a); \\\n"
"      int sum = dot(x0.s0123, a0.s0123) + dot(x0.s4567, a0.s4567) + dot(x0.s89ab, a0.s89ab) + dot(x0.scdef, a0.scdef) \\\n"
"              + dot(x1.s0123, a1.s0123) + dot(x1.s4567, a1.s4567) + dot(x1.s89ab, a1.s89ab) + dot(x1.scdef, a1.scdef); \\\n"
"      float sc = sw * ad[(long) tt[g] * nb + b]; \\\n"
"      c##L[g] = c##L[g] + (float) sum * sc; \\\n"
"    } }\n"
"__kernel void q8r(__global const uchar *w, ulong woff, __global const char *aq, __global const float *ad,\n"
"                  __global float *y, int n, int rb, int T, int rows) {\n"
"  int r = get_global_id(0), t0 = get_global_id(1) * G;\n"
"  int nb = n >> 5, steps = nb >> 3;\n"
"  const __global uchar *row = w + woff + (ulong) r * (ulong) rb;   // nb half scales, then n values (w + 128)\n"
"  const __global uchar *val = row + 2 * nb;\n"
"  int tt[G];                                                      // past the last activation: the last again\n"
"  float c0[G], c1[G], c2[G], c3[G], c4[G], c5[G], c6[G], c7[G];   // the eight lanes of every activation\n"
"  for (int g = 0; g < G; g++) {\n"
"    tt[g] = min(t0 + g, T - 1);\n"
"    c0[g] = 0.0f; c1[g] = 0.0f; c2[g] = 0.0f; c3[g] = 0.0f; c4[g] = 0.0f; c5[g] = 0.0f; c6[g] = 0.0f; c7[g] = 0.0f;\n"
"  }\n"
"  for (int s = 0; s < steps; s++) { BLK(0) BLK(1) BLK(2) BLK(3) BLK(4) BLK(5) BLK(6) BLK(7) }\n"
"  for (int g = 0; g < G; g++)\n"
"    if (t0 + g < T) {\n"
"      float x0 = c0[g] + c4[g], x1 = c1[g] + c5[g], x2 = c2[g] + c6[g], x3 = c3[g] + c7[g];\n"
"      y[(long) (t0 + g) * rows + r] = (x0 + x1) + (x2 + x3);\n"
"    }\n"
"}\n";

static void die(const char *m) { fprintf(stderr, "q4gpu: %s\n", m); exit(1); }
static void *map_wait(const char *path, int prot, size_t *size) {
    for (int i = 0; i < 1200; i++) {                       // up to two minutes for the engine to load
        int fd = open(path, prot == PROT_READ ? O_RDONLY : O_RDWR);
        struct stat st;
        if (fd >= 0 && !fstat(fd, &st) && st.st_size > 0) {
            void *p = mmap(0, st.st_size, prot, MAP_SHARED, fd, 0);
            if (p == MAP_FAILED) die("cannot map a shared file");
            *size = st.st_size; close(fd); return p;
        }
        if (fd >= 0) close(fd);
        usleep(100000);
    }
    die("the engine's shared files did not appear (is q4asm running with /dev/shm/q4gpu-on?)");
    return 0;
}
static long fut(uint32_t *a, int op, uint32_t v) { return syscall(SYS_futex, a, op, v, 0, 0, 0); }

int main(void) {
    size_t mbsize, wsize;
    { cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(13, &cs); sched_setaffinity(0, sizeof cs, &cs); }   // the free low-power core
    uint8_t *mb = map_wait("/dev/shm/q4asm-gpu", PROT_READ | PROT_WRITE, &mbsize);
    if (mbsize != MB_SIZE) die("the mailbox has another size than this helper was built for");
    // The weights file exists before the engine has filled it; the engine creates the
    // mailbox after it has, so the mailbox is waited for first.
    uint8_t *w = map_wait("/dev/shm/q4asm-w", PROT_READ | PROT_WRITE, &wsize);   // writable: the driver pins it
    unlink("/dev/shm/q4asm-gpu"); unlink("/dev/shm/q4asm-w");
    uint32_t *req = (uint32_t *) (mb + MB_REQ), *done = (uint32_t *) (mb + MB_DONE);
    uint64_t *h = (uint64_t *) mb;

    cl_platform_id pl; cl_device_id dev; cl_int e;
    if (clGetPlatformIDs(1, &pl, 0) || clGetDeviceIDs(pl, CL_DEVICE_TYPE_GPU, 1, &dev, 0)) die("no OpenCL GPU");
    cl_context ctx = clCreateContext(0, 1, &dev, 0, 0, &e);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &e);
    // One buffer per region of rows (a tensor), on the engine's memory, made when first asked for.
    enum { NREG = 1024 };
    static struct { uint64_t off, size; cl_mem m; } reg[NREG]; int nreg = 0;
    cl_mem baq = clCreateBuffer(ctx, CL_MEM_READ_ONLY, 256 * 8192, 0, &e);
    cl_mem bad = clCreateBuffer(ctx, CL_MEM_READ_ONLY, 256 * 1024, 0, &e);
    cl_mem by = clCreateBuffer(ctx, CL_MEM_READ_WRITE, MB_RESMAX, 0, &e);
    cl_program p = clCreateProgramWithSource(ctx, 1, &src, 0, &e);
    if (clBuildProgram(p, 1, &dev, "-cl-std=CL3.0", 0, 0)) {
        static char log[32768]; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, 0);
        fputs(log, stderr); die("the kernel did not compile");
    }
    cl_kernel k = clCreateKernel(p, "q8r", &e);
    clSetKernelArg(k, 2, sizeof baq, &baq);
    clSetKernelArg(k, 3, sizeof bad, &bad); clSetKernelArg(k, 4, sizeof by, &by);

    uint64_t akey = 0, nreq = 0; double busy = 0, kern = 0, work = 0;
    *(uint32_t *) (mb + MB_READY) = 1;
    fprintf(stderr, "q4gpu: ready, %.2f GiB of weights, %d activations per work item\n", wsize / 1073741824.0, G);
    uint32_t last = *done;
    for (;;) {
        while (*req == last) fut(req, FUTEX_WAIT, last);
        uint32_t cur = *req;
        struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
        uint64_t woff = h[MB_WOFF / 8], rows = h[MB_NROWS / 8], n = h[MB_NIN / 8], rb = h[MB_RB / 8], T = h[MB_T / 8];
        uint64_t toff = h[MB_TOFF / 8], tsize = h[MB_TSIZE / 8];
        if (toff + tsize > wsize || woff + rows * rb > tsize || T > 256 || n > 8192 || rows * T * 4 > MB_RESMAX) die("a request outside the limits");
        uint64_t base = toff & ~4095ull, bsize = (toff - base + tsize + 4095) & ~4095ull;
        if (base + bsize > wsize) bsize = wsize - base;
        int ri_ = 0;
        while (ri_ < nreg && !(reg[ri_].off == base && reg[ri_].size >= bsize)) ri_++;
        if (ri_ == nreg) {
            if (nreg == NREG) die("too many regions");
            reg[nreg].off = base; reg[nreg].size = bsize;
            reg[nreg].m = clCreateBuffer(ctx, CL_MEM_READ_ONLY | WMODE, bsize, w + base, &e);
            if (e) die("the driver refused weights as a buffer on host memory");
            nreg++;
        }
        clSetKernelArg(k, 0, sizeof reg[ri_].m, &reg[ri_].m);
        woff += toff - base;
        if (h[MB_AKEY / 8] != akey) {                       // new activations
            akey = h[MB_AKEY / 8];
            clEnqueueWriteBuffer(q, baq, 0, 0, T * n, mb + MB_ACTQ, 0, 0, 0);
            clEnqueueWriteBuffer(q, bad, 0, 0, T * (n / 32) * 4, mb + MB_ACTD, 0, 0, 0);
        }
        cl_ulong woff_cl = woff; cl_int ni = (cl_int) n, rbi = (cl_int) rb, Ti = (cl_int) T, ri = (cl_int) rows;
        clSetKernelArg(k, 1, sizeof woff_cl, &woff_cl); clSetKernelArg(k, 5, sizeof ni, &ni);
        clSetKernelArg(k, 6, sizeof rbi, &rbi); clSetKernelArg(k, 7, sizeof Ti, &Ti); clSetKernelArg(k, 8, sizeof ri, &ri);
        size_t g[2] = { rows, (T + G - 1) / G };
        if ((e = clEnqueueNDRangeKernel(q, k, 2, 0, g, 0, 0, 0, 0))) { fprintf(stderr, "q4gpu: enqueue error %d\n", e); exit(1); }
        struct timespec te; clock_gettime(CLOCK_MONOTONIC, &te);
        clFinish(q);
        if (nreq < 12 || nreq % 97 == 0) { struct timespec tf; clock_gettime(CLOCK_MONOTONIC, &tf);
            fprintf(stderr, "q4gpu: req %lu rows %lu T %lu n %lu: submit %.2f ms, finish %.2f ms\n", (unsigned long) nreq, (unsigned long) rows, (unsigned long) T, (unsigned long) n,
                    ((te.tv_sec - t0.tv_sec) + (te.tv_nsec - t0.tv_nsec) * 1e-9) * 1e3, ((tf.tv_sec - te.tv_sec) + (tf.tv_nsec - te.tv_nsec) * 1e-9) * 1e3); }
        struct timespec tk; clock_gettime(CLOCK_MONOTONIC, &tk);
        kern += (tk.tv_sec - t0.tv_sec) + (tk.tv_nsec - t0.tv_nsec) * 1e-9;
        if ((e = clEnqueueReadBuffer(q, by, 1, 0, rows * T * 4, mb + MB_RES, 0, 0, 0))) { fprintf(stderr, "q4gpu: read error %d\n", e); exit(1); }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        work += (double) rows * T * n;
        busy += (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9; nreq++;
        last = cur; *done = cur; fut(done, FUTEX_WAKE, 1);
        if (nreq % 100 == 0)
            fprintf(stderr, "q4gpu: %lu requests, %.2f s busy (%.2f s up to the end of the kernel), %.2f ms a request, %.0f G multiply-adds/s in the kernel\n",
                    (unsigned long) nreq, busy, kern, busy / nreq * 1e3, work / kern / 1e9);
    }
}
