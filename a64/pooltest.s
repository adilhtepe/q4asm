# test-pool: the thread pool against itself.  a64/thread.s is not a translation of a file
# of src/, so no check of the engine stands for it; this is its own (T-POOL), and the one
# to run on an ARM processor, where an access in the wrong order can show.
#
#   - 300 row jobs (pool_rows) with rows of node 0 and of node 1 between 0 and 1499 and
#     chunks of 1, 7 and 64 rows, of a share a thread (0) and with bit 32 set: every row
#     of either node must be computed exactly once, and none past the last;
#   - 200 jobs of every thread (pool_run): every thread index exactly once a job;
#   - pool_pair with 0, 1 and 5 calls of a routine that destroys every register;
#   - part_range: the shares of 1 to 9 threads in 0 to 12,345 items follow one another and
#     cover all.
# Between some jobs the main thread sleeps, so that the workers are asleep when the next
# comes.  Prints a line that ends in "ok" and the chunks every thread has computed; on a
# fault a message, exit status 1.
.include "defs.inc"

.equ SYS_nanosleep, 101
.equ PT_ROWS, 1500                  // most rows of a node
.equ PT_JOBS, 300
.equ PT_RUNS, 200
.equ PT_WORK, 300                   // turns of an empty loop a row: a job lasts long enough for
                                    // workers that were asleep to take part

.bss
.balign 64
pt_cnt:     .skip 2*PT_ROWS+64      // row jobs: how often each row was computed (a byte a row)
pt_seen:    .skip 64*8              // pool_run and pool_pair: calls per index
pt_rows0:   .skip 8                 // rows of node 0 of the row job at work

.section .rodata
s_pool1:    .asciz "pool: "
s_pool2:    .asciz " row jobs, "
s_pool3:    .asciz " jobs of every thread, pool_pair, part_range: ok\nchunks:"
e_ptrow:    .asciz "q4asm: test-pool: a row was not computed exactly once\n"
e_ptpast:   .asciz "q4asm: test-pool: a row past the last was computed\n"
e_ptrun:    .asciz "q4asm: test-pool: a thread did not run a job exactly once\n"
e_ptpair:   .asciz "q4asm: test-pool: pool_pair did not make every call exactly once\n"
e_ptpart:   .asciz "q4asm: test-pool: the shares of part_range do not follow one another\n"
.balign 8
pt_chunks:  .quad 0, 1, 7, 64, (1 << 32) | 5

.text
.globl pool_test

# Row job: rdi = node, rsi = first row, rdx = end row.
pt_rowfn:
    LA t0, pt_rows0
    ldr t0, [t0]
    mul t0, t0, rdi                 // node 1's rows lie after node 0's
    LA t1, pt_cnt
    add t1, t1, t0
1:  cmp rsi, rdx
    b.hs 3f
    add t2, t1, rsi
    mov t3w, #1
    ldaddalb t3w, t4w, [t2]
    mov t5, #PT_WORK
2:  subs t5, t5, #1
    b.ne 2b
    add rsi, rsi, #1
    b 1b
3:  ret

# Job of every thread: rdi = thread index.
pt_runfn:
    LA t0, pt_seen
    add t0, t0, rdi, lsl #3
    mov t1, #1
    ldaddal t1, t2, [t0]
    ret

# A call of pool_pair: rdi = index.  Leaves no register as it was.
pt_pairfn:
    LA t0, pt_seen
    add t0, t0, rdi, lsl #3
    ldr t1, [t0]
    add t1, t1, #1
    str t1, [t0]
    mov rbx, #-1
    mov rbp, #-2
    mov r12, #-3
    mov r13, #-4
    mov r14, #-5
    mov r15, #-6
    mov rdi, #-7
    mov rsi, #-8
    mov rdx, #-9
    mov rcx, #-10
    mov rax, #-11
    ret

# Sleep 20 ms.  Clobbers rax, rdi, rsi, t0.
pt_sleep:
    sub sp, sp, #16
    str xzr, [sp]
    mov t0, #0x2d00                 // 20,000,000 ns
    movk t0, #0x131, lsl #16
    str t0, [sp, #8]
    mov rdi, sp
    mov rsi, #0
    SYSCALL SYS_nanosleep
    add sp, sp, #16
    ret

# The command.  Does not return.
pool_test:
    mov r12, #0                     // job
1:  mov t0, #37
    mul rax, r12, t0
    mov t1, #PT_ROWS
    udiv t2, rax, t1
    msub r13, t2, t1, rax           // rows of node 0
    mov t0, #91
    mul rax, r12, t0
    add rax, rax, #13
    udiv t2, rax, t1
    msub r14, t2, t1, rax           // rows of node 1
    cmp r12, #7                     // one job without rows
    csel r13, xzr, r13, eq
    csel r14, xzr, r14, eq
    LA t0, pt_rows0
    str r13, [t0]
    mov t0, #5
    udiv t1, r12, t0
    msub t1, t1, t0, r12
    LA t0, pt_chunks
    ldr rcx, [t0, t1, lsl #3]
    LA rdi, pt_rowfn
    mov rsi, r13
    mov rdx, r14
    bl pool_rows
    LA t0, pt_cnt                   // every row once, none past the last, and clear
    add t1, r13, r14
    mov t2, #0
2:  cmp t2, t1
    b.hs 3f
    ldrb t3w, [t0, t2]
    cmp t3w, #1
    b.ne .Lpt_row
    strb wzr, [t0, t2]
    add t2, t2, #1
    b 2b
3:  add t1, t1, #64
4:  ldrb t3w, [t0, t2]
    cbnz t3w, .Lpt_past
    add t2, t2, #1
    cmp t2, t1
    b.lo 4b
    mov t0, #60                     // now and then the workers go to sleep
    udiv t1, r12, t0
    msub t1, t1, t0, r12
    cmp t1, #59
    b.ne 5f
    bl pt_sleep
5:  add r12, r12, #1
    cmp r12, #PT_JOBS
    b.lo 1b

    mov r12, #0                     // jobs of every thread
6:  LA rdi, pt_runfn
    bl pool_run
    add r12, r12, #1
    LA t0, pt_seen
    LA t1, pool_n
    ldr t1, [t1]
    mov t2, #0
7:  ldr t3, [t0, t2, lsl #3]
    cmp t3, r12
    b.ne .Lpt_run
    add t2, t2, #1
    cmp t2, t1
    b.lo 7b
    mov t0, #50
    udiv t1, r12, t0
    msub t1, t1, t0, r12
    cbnz t1, 8f
    bl pt_sleep
8:  cmp r12, #PT_RUNS
    b.lo 6b

    LA t0, pt_seen                  // pool_pair: 0, 1 and 5 calls
    mov t1, #0
9:  str xzr, [t0, t1, lsl #3]
    add t1, t1, #1
    cmp t1, #64
    b.lo 9b
    LA rdi, pt_pairfn
    mov rsi, #0
    bl pool_pair
    LA rdi, pt_pairfn
    mov rsi, #1
    bl pool_pair
    LA rdi, pt_pairfn
    mov rsi, #5
    bl pool_pair
    LA t0, pt_seen
    ldr t1, [t0]
    cmp t1, #2
    b.ne .Lpt_pair
    mov t2, #1
10: ldr t1, [t0, t2, lsl #3]
    cmp t1, #1
    b.ne .Lpt_pair
    add t2, t2, #1
    cmp t2, #5
    b.lo 10b
    ldr t1, [t0, #40]
    cbnz t1, .Lpt_pair

    mov r12, #0                     // part_range: items 0, 1, 7, 1000, 12345
11: mov r13, #1                     // threads
12: mov r14, #0                     // index
    mov r15, #0                     // where the share before ended
13: mov rdi, r12
    mov rsi, r14
    mov rcx, r13
    bl part_range
    cmp rax, r15
    b.ne .Lpt_part
    cmp rdx, rax
    b.lo .Lpt_part
    mov r15, rdx
    add r14, r14, #1
    cmp r14, r13
    b.lo 13b
    cmp r15, r12
    b.ne .Lpt_part
    add r13, r13, #1
    cmp r13, #9
    b.ls 12b
    cmp r12, #0
    mov t0, #1
    csel t1, t0, r12, eq            // 0 -> 1
    cmp r12, #1
    mov t0, #7
    csel t1, t0, t1, eq             // 1 -> 7
    cmp r12, #7
    mov t0, #1000
    csel t1, t0, t1, eq             // 7 -> 1000
    cmp r12, #1000
    mov t0, #12345
    csel t1, t0, t1, eq             // 1000 -> 12345
    cmp r12, t0
    mov r12, t1
    b.ne 11b

    LA rsi, s_pool1
    bl out_cstr
    mov rax, #PT_JOBS
    bl out_u64
    LA rsi, s_pool2
    bl out_cstr
    mov rax, #PT_RUNS
    bl out_u64
    LA rsi, s_pool3
    bl out_cstr
    mov r12, #0
14: mov eax, #' '
    bl out_char
    LA t0, pool_chunks
    ldr rax, [t0, r12, lsl #3]
    bl out_u64
    add r12, r12, #1
    LA t0, pool_n
    ldr t0, [t0]
    cmp r12, t0
    b.lo 14b
    mov eax, #10
    bl out_char
    b exit_ok
.Lpt_row:
    LA rsi, e_ptrow
    b die
.Lpt_past:
    LA rsi, e_ptpast
    b die
.Lpt_run:
    LA rsi, e_ptrun
    b die
.Lpt_pair:
    LA rsi, e_ptpair
    b die
.Lpt_part:
    LA rsi, e_ptpart
    b die
