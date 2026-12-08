// membw: how fast can this machine read memory?  The number that bounds the engine.
//
// T threads, pinned as q4asm pins its threads (the first half on the cores of node 0, the
// second half on the cores of node 1), each sum their own 768 MB of node-local memory four
// times.  Prints the bandwidth of all threads together.
//
//   gcc -O2 -pthread -o build/membw tools/membw.c
//   build/membw <threads> [2 MB pages: 0|1] [software prefetch distance in bytes, 0 = none]
//
// On the target server: 24 threads, 91.5 GB/s (docs/decisions.md, D12).  NODE1 below is the
// number of the first logical processor of the second node; change it for another machine.
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#define NODE1 12
#define SZ (768UL << 20)
static int T, HUGE, PF;
static pthread_barrier_t bar;
static double secs[64];
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void *run(void *a) {
    long id = (long) a;
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(id < T / 2 ? id : NODE1 + (id - T / 2), &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    char *m = aligned_alloc(2UL << 20, SZ);
    if (HUGE) madvise(m, SZ, MADV_HUGEPAGE);
    memset(m, 1, SZ);                               // first touch: the pages land on this node
    pthread_barrier_wait(&bar);
    double t0 = now();
    __m128i acc = _mm_setzero_si128();
    for (int r = 0; r < 4; r++)
        for (size_t i = 0; i < SZ; i += 64) {
            if (PF) _mm_prefetch(m + i + PF, _MM_HINT_T0);
            acc = _mm_add_epi8(acc, _mm_load_si128((__m128i *) (m + i)));
            acc = _mm_add_epi8(acc, _mm_load_si128((__m128i *) (m + i + 16)));
            acc = _mm_add_epi8(acc, _mm_load_si128((__m128i *) (m + i + 32)));
            acc = _mm_add_epi8(acc, _mm_load_si128((__m128i *) (m + i + 48)));
        }
    secs[id] = now() - t0;
    volatile int sink = _mm_cvtsi128_si32(acc);
    (void) sink;
    return 0;
}
int main(int c, char **v) {
    if (c < 2) { fprintf(stderr, "usage: membw <threads> [huge 0|1] [prefetch bytes]\n"); return 1; }
    T = atoi(v[1]); HUGE = c > 2 ? atoi(v[2]) : 0; PF = c > 3 ? atoi(v[3]) : 0;
    if (T < 1 || T > 64) { fprintf(stderr, "membw: 1 to 64 threads\n"); return 1; }
    pthread_t th[64];
    pthread_barrier_init(&bar, 0, T);
    for (long i = 0; i < T; i++) pthread_create(&th[i], 0, run, (void *) i);
    double worst = 0;
    for (int i = 0; i < T; i++) { pthread_join(th[i], 0); if (secs[i] > worst) worst = secs[i]; }
    printf("%d threads, 2 MB pages %d, prefetch %d: %.1f GB/s\n", T, HUGE, PF, T * 4.0 * SZ / worst / 1e9);
    return 0;
}
