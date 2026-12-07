# Worker threads: raw clone, pinned to the cores of this server, spin-then-sleep dispatch.
# Topology is fixed for the target machine (2 x Xeon E5-2697 v2): node 0 = cpus 0-11 and
# their siblings 24-35, node 1 = cpus 12-23 and their siblings 36-47.  The first half of
# the threads runs on node 0, the second half on node 1.
.include "defs.inc"

.equ SYS_clone, 56
.equ SYS_futex, 202
.equ SYS_setaffinity, 203
.equ STACK_SIZE, 1 << 20
.equ SPIN, 200000                   # pause iterations before a worker sleeps
.equ MAX_THREADS, 48

.bss
.balign 64
.globl pool_n, pool_half
.lcomm pool_n, 8                    # number of threads, the caller included
.lcomm pool_half, 8                 # threads on node 0: thread indices below this
.lcomm job_fn, 8
.lcomm job_kind, 8                  # 0: every thread runs fn once; 1: row job
.lcomm dyn_fn, 8                    # row job: fn(rdi = node, rsi = first row, rdx = end row)
.lcomm dyn_rows, 16                 # rows of node 0, of node 1
.lcomm dyn_chunk, 8
.lcomm dyn_total, 8
.balign 64
.lcomm job_seq, 8                   # futex word and sequence lock: odd while a job is set up
.balign 64
.lcomm job_done, 8                  # threads that finished the current fn-once job
.balign 64
.lcomm n_sleep, 8                   # workers inside futex wait
.balign 64
.lcomm claim0, 8                    # row job, node 0: sequence << 32 | next unclaimed row
.balign 64
.lcomm claim1, 8
.balign 64
.lcomm rows_done, 8

.section .rodata
e_clone:    .asciz "q4asm: cannot start a worker thread\n"
e_nthr:     .asciz "q4asm: thread count must be 1 to 48\n"

.bss
.balign 8
.globl prof_sec, prof_sj
.lcomm prof_sec, 8                  # 0 .. 5 = P_HC .. P_PLE, 6 = the rest
.lcomm prof_sj, 7*8                 # cycles inside jobs, per section
.lcomm job_t0, 8
.text
.globl pool_init, pool_run, pool_rows, part_range

# Pin the calling thread to the cpu of thread index rdi.  Clobbers rax, rcx, rdx, rsi, rdi, r11.
pin_self:
    mov rax, [rip+pool_n]
    inc rax
    shr rax, 1                      # threads on node 0
    xor ecx, ecx
    cmp rdi, rax
    jb 1f
    sub rdi, rax
    mov ecx, 12
1:  cmp rdi, 12                     # second round: the hyper-thread siblings
    jb 2f
    add rdi, 12
2:  add rcx, rdi                    # cpu number
    mov eax, 1
    shl rax, cl
    push rax
    mov eax, SYS_setaffinity
    xor edi, edi
    mov esi, 8
    mov rdx, rsp
    syscall
    pop rax
    ret

# Start the pool.  rdi = number of threads (1 .. 48).  Call once.
# Clobbers all caller-saved registers.
pool_init:
    push rbx
    test rdi, rdi
    jz 9f
    cmp rdi, MAX_THREADS
    ja 9f
    mov [rip+pool_n], rdi
    inc rdi
    shr rdi, 1
    mov [rip+pool_half], rdi
    xor edi, edi
    call pin_self
    mov ebx, 1
1:  cmp rbx, [rip+pool_n]
    jae 3f
    mov edi, STACK_SIZE
    call alloc
    lea rsi, [rax+STACK_SIZE-16]
    mov [rsi], rbx                  # the worker finds its index on its stack
    mov eax, SYS_clone
    mov edi, 0x50f00                # VM | FS | FILES | SIGHAND | THREAD | SYSVSEM
    xor edx, edx
    xor r10d, r10d
    xor r8d, r8d
    syscall
    test rax, rax
    jz worker
    js 8f
    inc rbx
    jmp 1b
3:  pop rbx
    ret
8:  lea rsi, [rip+e_clone]
    jmp die
9:  lea rsi, [rip+e_nthr]
    jmp die

# Worker: waits for a new even job_seq, takes a consistent snapshot of the job, runs it.
worker:
    mov rbx, [rsp]
    mov rdi, rbx
    call pin_self
    xor r12d, r12d                  # sequence of the last job seen
1:  mov ecx, SPIN
2:  mov eax, [rip+job_seq]
    test al, 1
    jnz 3f
    cmp eax, r12d
    jne 4f
3:  pause
    dec ecx
    jnz 2b
    cmp eax, r12d
    jne 1b
    lock inc dword ptr [rip+n_sleep]
    mov eax, SYS_futex
    lea rdi, [rip+job_seq]
    xor esi, esi                    # FUTEX_WAIT
    mov edx, r12d
    xor r10d, r10d
    syscall
    lock dec dword ptr [rip+n_sleep]
    jmp 1b
4:  mov r13, [rip+job_fn]
    mov r14, [rip+job_kind]
    cmp eax, [rip+job_seq]
    jne 1b                          # the job changed while it was read
    mov r12d, eax
    mov rdi, rbx
    mov esi, r12d
    call r13
    test r14, r14
    jnz 1b
    lock inc dword ptr [rip+job_done]
    jmp 1b

# Wake sleeping workers after job_seq changed.  Clobbers rax, rcx, rdx, rsi, rdi, r11.
wake:
    cmp dword ptr [rip+n_sleep], 0
    je 1f
    mov eax, SYS_futex
    lea rdi, [rip+job_seq]
    mov esi, 1                      # FUTEX_WAKE
    mov edx, MAX_THREADS
    syscall
1:  ret

# Run fn(rdi = thread index) once on every thread and wait for all of them.
# fn follows the usual convention (rbx, rbp, r12-r15 preserved).
# rdi = fn.  Clobbers all caller-saved registers.
pool_run:
    lock inc dword ptr [rip+job_seq]
    mov [rip+job_fn], rdi
    mov qword ptr [rip+job_kind], 0
    mov dword ptr [rip+job_done], 0
    lock inc dword ptr [rip+job_seq]
    call wake
    xor edi, edi
    call [rip+job_fn]
    mov rax, [rip+pool_n]
    dec eax
2:  cmp [rip+job_done], eax
    je 3f
    pause
    jmp 2b
3:  ret

# Row job: fn(rdi = node, rsi = first, rdx = end) is called for chunks of the rows of each
# node until all are done.  Threads take chunks of their own node first, then of the other
# node, so a thread that the system holds back does not hold the job back.
# rdi = fn, rsi = rows of node 0, rdx = rows of node 1, rcx = chunk (> 0).
# Returns when every row is done.  Clobbers all caller-saved registers.
pool_rows:
    push rdx
    PROF_ON P_JOBS
    rdtsc
    shl rdx, 32
    or rax, rdx
    mov [rip+job_t0], rax
    pop rdx
    lock inc dword ptr [rip+job_seq]
    mov eax, [rip+job_seq]
    inc eax                         # the sequence this job will have
    shl rax, 32
    mov [rip+claim0], rax
    mov [rip+claim1], rax
    mov [rip+dyn_fn], rdi
    mov [rip+dyn_rows], rsi
    mov [rip+dyn_rows+8], rdx
    mov [rip+dyn_chunk], rcx
    add rsi, rdx
    mov [rip+dyn_total], rsi
    mov qword ptr [rip+rows_done], 0
    lea rax, [rip+dyn_worker]
    mov [rip+job_fn], rax
    mov qword ptr [rip+job_kind], 1
    lock inc dword ptr [rip+job_seq]
    call wake
    xor edi, edi
    mov esi, [rip+job_seq]
    call dyn_worker
    PROF_ON P_WAIT
    mov rax, [rip+dyn_total]
1:  cmp [rip+rows_done], rax
    je 2f
    pause
    jmp 1b
2:  PROF_OFF P_WAIT
    PROF_OFF P_JOBS
    rdtsc                           # the time of this job, booked to the current section
    shl rdx, 32
    or rax, rdx
    sub rax, [rip+job_t0]
    mov rcx, [rip+prof_sec]
    lea rdx, [rip+prof_sj]
    add [rdx+rcx*8], rax
    ret

# rdi = thread index, esi = sequence of the job.
dyn_worker:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12d, esi
    xor ebp, ebp
    cmp rdi, [rip+pool_half]
    setae bpl                       # node of this thread
    mov r13d, 2
1:  lea r14, [rip+claim0]
    lea rax, [rip+claim1]
    test ebp, ebp
    cmovnz r14, rax
2:  mov rax, [r14]
    mov rcx, rax
    shr rcx, 32
    cmp ecx, r12d
    jne 9f                          # a later job: nothing left of this one
    mov ebx, eax                    # first unclaimed row
    lea rdx, [rip+dyn_rows]
    mov rdx, [rdx+rbp*8]
    cmp rbx, rdx
    jae 3f
    mov r15, [rip+dyn_chunk]
    add r15, rbx
    cmp r15, rdx
    cmova r15, rdx                  # end of the chunk
    shl rcx, 32
    or rcx, r15
    lock cmpxchg [r14], rcx
    jne 2b
    mov rdi, rbp
    mov rsi, rbx
    mov rdx, r15
    call [rip+dyn_fn]
    sub r15, rbx
    lock add [rip+rows_done], r15
    jmp 2b
3:  xor ebp, 1
    dec r13d
    jnz 1b
9:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# Share of thread rsi in n items among rcx threads: rax = first, rdx = one past the last.
# rdi = n, rsi = index, rcx = threads (> 0).  Clobbers r8.
part_range:
    mov rax, rdi
    imul rax, rsi
    xor edx, edx
    div rcx
    mov r8, rax
    lea rax, [rsi+1]
    imul rax, rdi
    xor edx, edx
    div rcx
    mov rdx, rax
    mov rax, r8
    ret
