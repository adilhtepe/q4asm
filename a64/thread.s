# Worker threads: raw clone, spin-then-sleep dispatch.  AArch64.
#
# This file is not src/thread.s line by line.  That one is written for one machine (on
# main the server: two memory nodes of twelve cores; on the branch laptop its table of P
# and E cores): shares and chunks tuned to it, threads without work fetching the weights
# of the next product, two helper threads for short calls, and words laid out against a
# prefetcher.  It also relies on the order in which an x86 processor makes stores visible
# to other processors, which an ARM processor does not keep.  Here are the same entry points with the same contracts (pool_init, pool_run,
# pool_rows, pool_pair, part_range; pool_n, pool_half) on a plainer pool:
#
#   - a job is announced by job_seq, which is odd while the main thread writes the job and
#     even when it is there.  A worker reads the job between two readings of job_seq that
#     agree.  Every word that two threads read and write without a job between them is read
#     with ldar and written with stlr or an atomic instruction (the LSE ones of ARMv8.1:
#     casal, ldaddal), which keep the order of the accesses of the threads that the x86
#     code gets from its processor;
#   - a row job hands out chunks from one word a node: the sequence of the job in the
#     upper half, the next row nobody has taken in the lower, moved by compare-and-swap.  A
#     thread that is still in the job before sees another sequence and leaves the word
#     alone;
#   - the two "nodes" are kept (the first and the second half of the threads, the first
#     and second part of the rows of a product), because the row jobs are written for
#     them; a thread takes chunks of its own part first and of the other afterwards;
#   - pool_pair runs its calls on the calling thread: what src/ does when its helpers are
#     busy;
#   - thread i runs on logical processor i if there is one, else on any.
#
# What the results are does not depend on which thread computes which row.
.include "defs.inc"

.equ STACK_SIZE, 1 << 20
.equ SPIN, 20000                    // looks at job_seq before a worker sleeps
.equ MAX_THREADS, 64

.bss
.balign 64
.globl pool_n, pool_half
pool_n:     .skip 8                 // number of threads, the caller included
pool_half:  .skip 8                 // threads of node 0: thread indices below this
job:                                // the job, written while job_seq is odd:
job_fn:     .skip 8                 //   the routine
job_kind:   .skip 8                 //   0: every thread runs fn(rdi = index) once; 1: row job
job_rows:   .skip 16                //   row job: rows of node 0, of node 1
job_chunk:  .skip 8                 //   and the rows of a chunk
.balign 64
job_seq:    .skip 8                 // futex word (32 bits)
job_done:   .skip 8                 // threads that finished the current fn-once job
n_sleep:    .skip 8                 // workers inside futex wait
.balign 64
claim:      .skip 16                // row job, per node: sequence << 32 | next unclaimed row
rows_done:  .skip 8                 // rows of the row job that are computed
.balign 64
.globl pool_chunks
pool_chunks: .skip MAX_THREADS*8    // per thread: the chunks it has computed (test-pool reads
                                    // them; each thread writes its own word)

.section .rodata
e_clone:    .asciz "q4asm: cannot start a worker thread\n"
e_nthr:     .asciz "q4asm: thread count must be 1 to 64\n"

.text
.globl pool_init, pool_run, pool_rows, part_range, pool_pair

# Pin the calling thread to the logical processor of thread index rdi (below 64).  If the
# machine has no such processor, the thread may run on any: a worker starts with the
# processor of the thread that made it, the main thread's, and would stay there.
# Clobbers rax, rdx, rsi, rdi, t0.
pin_self:
    mov t0, #1
    lsl t0, t0, rdi
    str t0, [sp, #-16]!
    mov rdi, #0
    mov rsi, #8
    mov rdx, sp
    SYSCALL SYS_setaffinity
    tbz rax, #63, 1f
    mov t0, #-1                     // every processor there is
    str t0, [sp]
    SYSCALL SYS_setaffinity
1:  add sp, sp, #16
    ret

# Start the pool.  rdi = number of threads (1 .. 64).  Call once.
# Clobbers all caller-saved registers.
pool_init:
    stp x30, rbx, [sp, #-16]!
    cbz rdi, 9f
    cmp rdi, #MAX_THREADS
    b.hi 9f
    LA t0, pool_n
    str rdi, [t0]
    add t1, rdi, #1
    lsr t1, t1, #1
    str t1, [t0, #pool_half-pool_n]
    mov rdi, #0
    bl pin_self
    mov rbx, #1
1:  LA t0, pool_n
    ldr t0, [t0]
    cmp rbx, t0
    b.hs 3f
    mov rdi, #STACK_SIZE
    bl alloc
    add rsi, rax, #STACK_SIZE
    sub rsi, rsi, #16
    str rbx, [rsi]                  // the worker finds its index on its stack
    mov rdi, #0x0f00                // VM | FS | FILES | SIGHAND | THREAD | SYSVSEM
    movk rdi, #0x5, lsl #16
    mov rdx, #0
    mov r10, #0
    mov r8, #0
    SYSCALL SYS_clone
    cbz rax, worker
    tbnz rax, #63, 8f
    add rbx, rbx, #1
    b 1b
3:  ldp x30, rbx, [sp], #16
    ret
8:  LA rsi, e_clone
    b die
9:  LA rsi, e_nthr
    b die

# Worker: waits for a new even job_seq, takes a consistent copy of the job, runs it.
# rbx = its index, r12d = the sequence of the last job it saw; its copy of the job is on
# its stack, as rows_work reads it.
worker:
    ldr rbx, [sp]
    sub sp, sp, #48
    mov rdi, rbx
    bl pin_self
    mov r12d, #0
1:  mov r13d, #SPIN
2:  LA t0, job_seq
    ldar eax, [t0]
    tbnz eax, #0, 3f                // odd: a job is being written
    cmp eax, r12d
    b.ne 4f
3:  yield
    subs r13d, r13d, #1
    b.ne 2b
    LA t0, n_sleep
    mov t1w, #1
    ldaddal t1w, t2w, [t0]
    LA rdi, job_seq
    mov rsi, #0                     // FUTEX_WAIT: while job_seq is the sequence seen last
    mov rdx, r12
    mov r10, #0
    SYSCALL SYS_futex
    LA t0, n_sleep
    mov t1w, #-1
    ldaddal t1w, t2w, [t0]
    b 1b
4:  LA t0, job
    ldar t1, [t0]                   // the job, word by word in this order
    str t1, [sp, #8]
    add t2, t0, #job_kind-job
    ldar r14, [t2]
    add t2, t0, #job_rows-job
    ldar t1, [t2]
    str t1, [sp, #16]
    add t2, t0, #job_rows+8-job
    ldar t1, [t2]
    str t1, [sp, #24]
    add t2, t0, #job_chunk-job
    ldar t1, [t2]
    str t1, [sp, #32]
    LA t0, job_seq
    ldar t1w, [t0]
    cmp t1w, eax
    b.ne 1b                         // the job changed while it was read
    mov r12d, eax
    str r12, [sp]
    cbnz r14, 5f
    mov rdi, rbx
    mov esi, r12d
    ldr t0, [sp, #8]
    blr t0
    LA t0, job_done
    mov t1w, #1
    ldaddal t1w, t2w, [t0]
    b 1b
5:  mov rdi, rbx
    mov rsi, sp
    bl rows_work
    b 1b

# The part of one thread in a row job.  rdi = thread index, rsi = the job as the thread
# has it: {sequence, fn, rows of node 0, rows of node 1, rows of a chunk}.  Takes chunks
# of the thread's node while the claim word carries this sequence, then of the other
# node.  fn(rdi = node, rsi = first, rdx = end) keeps rbx, rbp, r12-r15.
# Clobbers all caller-saved registers.
rows_work:
    sub sp, sp, #80
    stp x30, rbx, [sp]
    stp r12, r13, [sp, #16]
    stp r14, r15, [sp, #32]
    str rbp, [sp, #48]              // [sp+56]: rows of the chunk at work, [sp+64]: nodes left,
    str rdi, [sp, #72]              // [sp+72]: the thread index
    mov r14, rsi
    ldr r12, [r14]                  // sequence
    LA t0, pool_half
    ldr t0, [t0]
    cmp rdi, t0
    cset r13, hs                    // node of this thread
    mov t0, #2
    str t0, [sp, #64]
1:  LA r15, claim
    add r15, r15, r13, lsl #3
    add t0, r14, r13, lsl #3
    ldr rbx, [t0, #16]              // rows of the node
    ldr rbp, [r14, #32]             // rows of a chunk
2:  ldar rax, [r15]
    lsr t0, rax, #32
    cmp t0, r12
    b.ne 9f                         // the job is over
    mov edx, eax                    // the next row nobody has taken
    cmp rdx, rbx
    b.hs 3f
    sub t1, rbx, rdx
    cmp t1, rbp
    csel t1, t1, rbp, lo            // rows of this chunk
    add rcx, rax, t1
    mov t2, rax
    casal t2, rcx, [r15]
    cmp t2, rax
    b.ne 2b
    str t1, [sp, #56]
    mov rdi, r13
    mov rsi, rdx
    add rdx, rdx, t1
    ldr t0, [r14, #8]
    blr t0
    LA t0, pool_chunks
    ldr t1, [sp, #72]
    ldr t2, [t0, t1, lsl #3]
    add t2, t2, #1
    str t2, [t0, t1, lsl #3]
    ldr t1, [sp, #56]
    LA t0, rows_done
    ldaddal t1, t2, [t0]
    b 2b
3:  eor r13, r13, #1                // the other node
    ldr t0, [sp, #64]
    subs t0, t0, #1
    str t0, [sp, #64]
    b.ne 1b
9:  ldr rbp, [sp, #48]
    ldp r14, r15, [sp, #32]
    ldp r12, r13, [sp, #16]
    ldp x30, rbx, [sp]
    add sp, sp, #80
    ret

# Wake sleeping workers after job_seq changed.  Clobbers rax, rdx, rsi, rdi, t0, t1.
wake:
    LA t0, n_sleep
    ldar t1w, [t0]
    cbz t1w, 1f
    LA rdi, job_seq
    mov rsi, #1                     // FUTEX_WAKE
    mov rdx, #MAX_THREADS
    SYSCALL SYS_futex
1:  ret

# Run fn(rdi = i) for i = 0 .. n - 1 and return when all calls are done.  src/ shares
# them with two helper threads when those are free and runs them itself when they are
# not; here the calling thread runs them.
# fn may clobber every register.  rdi = fn, rsi = n.  Clobbers all caller-saved registers.
pool_pair:
    sub sp, sp, #96
    stp x30, rbx, [sp]
    stp rbp, r12, [sp, #16]
    stp r13, r14, [sp, #32]
    str r15, [sp, #48]
    str rdi, [sp, #56]
    str rsi, [sp, #64]
    str xzr, [sp, #72]
1:  ldr rdi, [sp, #72]
    ldr t0, [sp, #64]
    cmp rdi, t0
    b.hs 2f
    add t0, rdi, #1
    str t0, [sp, #72]
    ldr t0, [sp, #56]
    blr t0
    b 1b
2:  ldr r15, [sp, #48]
    ldp r13, r14, [sp, #32]
    ldp rbp, r12, [sp, #16]
    ldp x30, rbx, [sp]
    add sp, sp, #96
    ret

# Run fn(rdi = thread index) once on every thread and wait for all of them.
# fn follows the usual convention (rbx, rbp, r12-r15 preserved).
# rdi = fn.  Clobbers all caller-saved registers.
pool_run:
    stp x30, rbx, [sp, #-16]!
    mov rbx, rdi
    LA t0, job_seq
    mov t1w, #1
    ldaddal t1w, t2w, [t0]          // odd
    LA t3, job
    stlr rbx, [t3]
    add t4, t3, #job_kind-job
    stlr xzr, [t4]
    LA t3, job_done
    stlr wzr, [t3]
    ldaddal t1w, t2w, [t0]          // even: the job is there
    bl wake
    mov rdi, #0
    blr rbx
    LA t0, pool_n
    ldr t1, [t0]
    sub t1w, t1w, #1
    LA t0, job_done
2:  ldar t2w, [t0]
    cmp t2w, t1w
    b.eq 3f
    yield
    b 2b
3:  ldp x30, rbx, [sp], #16
    ret

# Row job: fn(rdi = node, rsi = first, rdx = end) is called for chunks of the rows of each
# node until all are done.  Threads take chunks of their own node first, then of the other
# node, so a thread that the system holds back does not hold the job back.
# rdi = fn, rsi = rows of node 0, rdx = rows of node 1, rcx = rows of a chunk; 0 (in src/:
# a fixed share for every thread) is a share of all rows a thread here, and bit 32 (in
# src/: guided chunks) has no meaning here.
# Returns when every row is done.  Clobbers all caller-saved registers.
pool_rows:
    sub sp, sp, #64                 // [sp]: the job as rows_work reads it, [sp+40]: all rows
    str x30, [sp, #48]
    and rcx, rcx, #0xffffffff
    cbnz rcx, 1f
    add rcx, rsi, rdx
    LA t0, pool_n
    ldr t0, [t0]
    udiv rcx, rcx, t0
    add rcx, rcx, #1
1:  LA t0, job_seq
    mov t1w, #1
    ldaddal t1w, t2w, [t0]          // odd; t2 = the sequence before
    add t2w, t2w, #2                // the sequence this job will have
    LA t3, job
    stlr rdi, [t3]
    mov t4, #1
    add t5, t3, #job_kind-job
    stlr t4, [t5]
    add t5, t3, #job_rows-job
    stlr rsi, [t5]
    add t5, t3, #job_rows+8-job
    stlr rdx, [t5]
    add t5, t3, #job_chunk-job
    stlr rcx, [t5]
    lsl t4, t2, #32
    LA t3, claim
    stlr t4, [t3]
    add t5, t3, #8
    stlr t4, [t5]
    add t5, t3, #rows_done-claim
    stlr xzr, [t5]
    str t2, [sp]
    str rdi, [sp, #8]
    str rsi, [sp, #16]
    str rdx, [sp, #24]
    str rcx, [sp, #32]
    add t4, rsi, rdx
    str t4, [sp, #40]
    ldaddal t1w, t2w, [t0]          // even: the job is there
    bl wake
    mov rdi, #0
    mov rsi, sp
    bl rows_work
    ldr t1, [sp, #40]
    LA t0, rows_done
2:  ldar t2, [t0]
    cmp t2, t1
    b.eq 3f
    yield
    b 2b
3:  ldr x30, [sp, #48]
    add sp, sp, #64
    ret

# Share of thread rsi in n items among rcx threads: rax = first, rdx = one past the last.
# rdi = n, rsi = index, rcx = threads (> 0).  Clobbers r8.
part_range:
    mul rax, rdi, rsi
    udiv r8, rax, rcx
    add rax, rsi, #1
    mul rax, rax, rdi
    udiv rdx, rax, rcx
    mov rax, r8
    ret
