# The iGPU as one more worker of large Q8_0 batch products (laptop branch).
#
# NOT BUILT.  This is the first design of the GPU work, 30% slower end to end than the
# CPU alone, and kept as the record of what did not work.  It was written for the engine
# at fa0f1f3, where a Q8R row was its scales and then its values in order, stored as
# w + 128; since D68 the values of four blocks are interleaved, so the helper
# (q4gpu.c beside this file) would read other weights than it expects.  The file lay in
# src/ and its hooks in blas.s (mv_run: gpu_job), model.s (model_localize: gpu_detect,
# alloc_shm, gpu_start) and thread.s (the job words as globals) until the branch was put
# on the engine of 2026-12-20; commit a1de6d9 of the branch before has them.
#
# The engine stays what it is: assembly, no libc.  The graphics driver cannot be called from
# here, so a helper process written in C (tools/q4gpu.c, OpenCL) does the arithmetic, and
# this file is the engine's side of the conversation:
#
#   - with the marker file /dev/shm/q4gpu-on present at start, model_localize puts its copy
#     of the weights into a shared file (/dev/shm/q4asm-w) instead of private memory, and
#     gpu_start creates a mailbox (/dev/shm/q4asm-gpu) and a proxy thread;
#   - mv_run marks a product the helper can take (gpu_job): Q8R rows, at least 16
#     activations, handed out in chunks;
#   - the proxy thread takes part in such a row job like a worker (the same claim words),
#     but in larger pieces, and for each piece writes a request into the mailbox, waits for
#     the helper, copies the results to where the kernels would have put them and runs the
#     post-op.
#
# The helper forms the same sums in the same order as kern_q8r_m, so a row is the same bit
# for bit whoever computed it.  Without the marker, or until the helper says it is ready,
# nothing here runs and every row is computed by the kernels.
.include "defs.inc"

.equ SYS_close, 3
.equ SYS_clone, 56
.equ SYS_ftruncate, 77
.equ SYS_futex, 202
.equ SYS_setaffinity, 203

.equ MB_READY, 0                    # u32: 1 once the helper has mapped everything
.equ MB_REQ, 4                      # u32, futex: number of the last request
.equ MB_DONE, 8                     # u32, futex: number of the last request answered
.equ MB_WOFF, 16                    # request: offset of the first row in the segment's rows,
.equ MB_NROWS, 24                   # rows,
.equ MB_NIN, 32                     # elements per row,
.equ MB_RB, 40                      # bytes per row,
.equ MB_T, 48                       # activations,
.equ MB_AKEY, 56                    # key of the activations in the mailbox (changes -> upload)
.equ MB_WSIZE, 64                   # bytes of the weights file
.equ MB_TOFF, 72                    # request: where the rows of the segment start in the
.equ MB_TSIZE, 80                   # weights file, and their bytes (the helper keeps one
                                    # buffer per such region: pinning all weights for every
                                    # request cost 6 ms)
.equ MB_ACTQ, 4096                  # int8 activations, T * n_in bytes (at most 256 * 8192)
.equ MB_ACTD, 4096 + 256*8192       # their block scales, T * n_in / 32 floats
.equ MB_RES, 4 << 20                # results: activation t, row r at (t * rows + r) * 4
.equ MB_RESMAX, 28 << 20
.equ MB_SIZE, 32 << 20
.equ G_STACK, 1 << 20
.equ G_CPU, 12                      # the proxy waits on a low-power core
.equ G_SPIN, 50000
.ifndef G_SHARE
.equ G_SHARE, 92                    # of 256: the part of a product the helper takes
.endif

.bss
.balign 64
.globl gpu_on, gpu_job, loc_base, loc_size
gpu_on:      .skip 8                # the marker file was there at start
gpu_started: .skip 8
gpu_mb:      .skip 8                # the mailbox
gpu_akey:    .skip 8                # key of the activations the proxy copied last
loc_base:    .skip 8                # model_localize: its copy of the weights
loc_size:    .skip 8
.balign 128
gpu_job:     .skip 8                # mv_run: the row job that runs may go to the helper
.balign 128

.section .rodata
gpu_marker: .asciz "/dev/shm/q4gpu-on"
.globl gpu_wpath
gpu_wpath:  .asciz "/dev/shm/q4asm-w"
gpu_mpath:  .asciz "/dev/shm/q4asm-gpu"
e_shm:      .asciz "q4asm: cannot create a shared file in /dev/shm\n"

.text
.globl gpu_detect, gpu_start, alloc_shm

# Is the marker file there?  Sets gpu_on.  Clobbers rax, rcx, rdx, rsi, rdi, r11.
gpu_detect:
    cmp qword ptr [rip+gpu_on], 0
    jne 1f
    mov eax, SYS_open
    lea rdi, [rip+gpu_marker]
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js 1f
    mov rdi, rax
    mov eax, SYS_close
    syscall
    mov qword ptr [rip+gpu_on], 1
1:  ret

# rdi = byte count, rsi = path -> rax = zero-filled shared memory backed by that file
# (created or emptied).  Clobbers rcx, rdx, rsi, rdi, r8-r11.
alloc_shm:
    push rbx
    push r12
    mov rbx, rdi
    mov rdi, rsi
    mov eax, SYS_open
    mov esi, 0x242                  # O_RDWR | O_CREAT | O_TRUNC
    mov edx, 0x180                  # 0600
    syscall
    test rax, rax
    js 1f
    mov r12, rax
    mov eax, SYS_ftruncate
    mov rdi, r12
    mov rsi, rbx
    syscall
    test rax, rax
    js 1f
    mov eax, SYS_mmap
    xor edi, edi
    mov rsi, rbx
    mov edx, 3                      # PROT_READ | PROT_WRITE
    mov r10d, 1                     # MAP_SHARED
    mov r8, r12
    xor r9d, r9d
    syscall
    cmp rax, -4096
    ja 1f
    pop r12
    pop rbx
    ret
1:  lea rsi, [rip+e_shm]
    jmp die

# After model_localize: the helpers on the low-power cores, then the mailbox and the proxy
# thread.  Clobbers all caller-saved registers.
gpu_start:
    call lp_start
    cmp qword ptr [rip+gpu_on], 0
    je 9f
    cmp qword ptr [rip+gpu_started], 0
    jne 9f
    mov qword ptr [rip+gpu_started], 1
    mov edi, MB_SIZE
    lea rsi, [rip+gpu_mpath]
    call alloc_shm
    mov [rip+gpu_mb], rax
    mov rcx, [rip+loc_size]
    mov [rax+MB_WSIZE], rcx
    mov edi, G_STACK
    call alloc
    lea rsi, [rax+G_STACK-16]
    mov eax, SYS_clone
    mov edi, 0x50f00                # VM | FS | FILES | SIGHAND | THREAD | SYSVSEM
    xor edx, edx
    xor r10d, r10d
    xor r8d, r8d
    syscall
    test rax, rax
    jz gpu_proxy
9:  ret

# The proxy thread: waits for row jobs as a worker does and takes part in those marked
# gpu_job while the helper is ready.
gpu_proxy:
    mov eax, 1
    shl rax, G_CPU
    push rax
    mov eax, SYS_setaffinity
    xor edi, edi
    mov esi, 8
    mov rdx, rsp
    syscall
    pop rax
    xor r12d, r12d                  # sequence of the last job seen
1:  mov ecx, G_SPIN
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
4:  mov r12d, eax
    cmp qword ptr [rip+job_kind], 1
    jne 1b
    cmp qword ptr [rip+gpu_job], 0
    je 1b
    cmp qword ptr [rip+dyn_chunk], 0
    je 1b
    mov rbx, [rip+gpu_mb]
    cmp dword ptr [rbx+MB_READY], 1
    jne 1b
    cmp eax, [rip+job_seq]          # the job changed while it was read
    jne 1b
    call gpu_claims
    jmp 1b

# Take one piece of the row job of sequence r12d: G_SHARE / 256 of all its rows, from the
# rows of node 1 (as many of them as are left).  One large request: the GPU needs a
# millisecond or two to start on any request, so small pieces cost more than they bring
# (1536 rows of 2048 times 128 activations: 141 G multiply-adds/s; 8192 rows: 260).
# Keeps r12.
gpu_claims:
    push rbx
    push rbp
    push r13
    push r14
    push r15
    sub rsp, 8
    mov rax, [rip+dyn_total]
    imul rax, rax, G_SHARE
    shr rax, 8
    mov rcx, [rip+dyn_chunk]
    cmp rax, rcx
    cmovb rax, rcx
    mov [rsp], rax                  # rows of the piece
    mov ebp, 1
    lea r14, [rip+claim1]
2:  mov rax, [r14]
    mov rcx, rax
    shr rcx, 32
    cmp ecx, r12d
    jne 9f                          # a later job: nothing left of this one
    mov ebx, eax                    # first unclaimed row
    lea rdx, [rip+dyn_rows]
    mov rdx, [rdx+rbp*8]
    cmp rbx, rdx
    jae 9f
    mov r15, [rsp]
    add r15, rbx
    cmp r15, rdx
    cmova r15, rdx
    shl rcx, 32
    or rcx, r15
    lock cmpxchg [r14], rcx
    jne 2b
    mov rdi, rbp
    mov rsi, rbx
    mov rdx, r15
    call mv_rows_gpu
    sub r15, rbx
    lock add [rip+rows_done], r15
9:  add rsp, 8
    pop r15
    pop r14
    pop r13
    pop rbp
    pop rbx
    ret

# The rows first .. end of a node, as mv_rows (qdot.s) walks them: the part of every
# segment that falls into them goes to the helper.  rdi = node, rsi = first row, rdx = end
# row.  Keeps the callee-saved registers.
mv_rows_gpu:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 56                     # 0: first, 8: end, 16: rows of the node before the
    mov [rsp], rsi                  # segment, 24: segments left, 32: node, 40: segment
    mov [rsp+8], rdx
    mov qword ptr [rsp+16], 0
    mov rax, [rip+mv_nseg]
    mov [rsp+24], rax
    mov [rsp+32], rdi
    lea rax, [rip+mv_segs]
    mov [rsp+40], rax
1:  mov rax, [rsp+40]
    mov rcx, [rax+8]                # rows of the segment
    lea rdx, [rip+mv_segs]
    mov r9, rax
    sub r9, rdx
    shr r9, 2
    lea rdx, [rip+mv_split]
    mov rdx, [rdx+r9]               # its rows on node 0
    xor r8d, r8d                    # first row of this node in the segment
    mov r9, rdx                     # rows of this node in the segment
    cmp qword ptr [rsp+32], 0
    je 2f
    mov r8, rdx
    mov r9, rcx
    sub r9, rdx
2:  mov rdx, [rsp+16]
    mov r12, [rsp]
    cmp r12, rdx
    cmovb r12, rdx
    sub r12, rdx
    mov r13, [rsp+8]
    lea rcx, [rdx+r9]
    cmp r13, rcx
    cmova r13, rcx
    sub r13, rdx
    add [rsp+16], r9
    cmp r12, r13
    jge 4f
    add r12, r8
    add r13, r8
    mov rdi, rax
    call gpu_part
4:  add qword ptr [rsp+40], 32
    dec qword ptr [rsp+24]
    jnz 1b
    add rsp, 56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# Rows r12 .. r13 of the segment rdi, all its activations: requests to the helper (as many
# rows a request as the result area holds), results to the y of every pair, post-op.
# Clobbers all caller-saved registers and r12.
gpu_part:
    push rbx
    push rbp
    push r14
    push r15
    sub rsp, 72                     # 0: view (48 bytes), 48: pair, 56: pairs left, 64: rows
    mov r14, rdi
    mov rbx, [rip+gpu_mb]
    mov r15, [r14+16]               # activations of the segment
    mov eax, [rip+job_seq]          # the activations go to the mailbox once per job and
    shl rax, 32                     # segment
    mov rcx, r14
    lea rdx, [rip+mv_segs]
    sub rcx, rdx
    or rax, rcx
    inc rax
    cmp rax, [rip+gpu_akey]
    je 2f
    mov [rip+gpu_akey], rax
    mov [rbx+MB_AKEY], rax
    mov r8, [r14+24]
    xor r9d, r9d
    mov r10, [rip+mv_nin]
    lea r11, [rbx+MB_ACTQ]
    lea rax, [rbx+MB_ACTD]
1:  mov rsi, [r8+8]
    mov rdi, r11
    mov rcx, r10
    rep movsb
    mov r11, rdi
    mov rsi, [r8+16]
    mov rdi, rax
    mov rcx, r10
    shr rcx, 3                      # n / 32 scales of 4 bytes
    rep movsb
    mov rax, rdi
    add r8, 32
    inc r9
    cmp r9, r15
    jb 1b
2:  mov eax, MB_RESMAX/4            # a request
    xor edx, edx
    div r15
    mov rcx, r13
    sub rcx, r12
    cmp rcx, rax
    cmova rcx, rax
    mov [rsp+64], rcx
    mov [rbx+MB_NROWS], rcx
    mov rax, [rip+mv_rb]
    mov [rbx+MB_RB], rax
    imul rax, r12
    mov [rbx+MB_WOFF], rax
    mov rax, [r14]
    sub rax, [rip+loc_base]
    mov [rbx+MB_TOFF], rax
    mov rax, [rip+mv_rb]
    imul rax, [r14+8]
    mov [rbx+MB_TSIZE], rax
    mov rax, [rip+mv_nin]
    mov [rbx+MB_NIN], rax
    mov [rbx+MB_T], r15
    mov ebp, [rbx+MB_REQ]
    inc ebp
    mov [rbx+MB_REQ], ebp
    mov eax, SYS_futex
    lea rdi, [rbx+MB_REQ]
    mov esi, 1                      # FUTEX_WAKE
    mov edx, 1
    syscall
3:  mov ecx, 2000                   # wait for the answer
31: cmp [rbx+MB_DONE], ebp
    je 5f
    pause
    dec ecx
    jnz 31b
    mov edx, [rbx+MB_DONE]
    cmp edx, ebp
    je 5f
    mov eax, SYS_futex
    lea rdi, [rbx+MB_DONE]
    xor esi, esi
    xor r10d, r10d
    syscall
    jmp 3b
5:  mov r8, [r14+24]                # results to the y of every pair
    xor r9d, r9d
    lea rsi, [rbx+MB_RES]
    mov rdx, [rsp+64]
6:  mov rdi, [r8]
    lea rdi, [rdi+r12*4]
    mov rcx, rdx
    shl rcx, 2
    rep movsb
    add r8, 32
    inc r9
    cmp r9, r15
    jb 6b
    cmp qword ptr [rip+mv_post], 0  # the post-op, pair by pair in their order, as mv_rows
    je 8f                           # runs it on every finished part
    mov rax, [r14+24]
    mov [rsp+48], rax
    mov [rsp+56], r15
7:  mov rcx, [rsp+48]
    mov rax, [r14]
    mov [rsp+SEG_W], rax
    mov rax, [r14+8]
    mov [rsp+SEG_ROWS], rax
    mov rax, [rcx]
    mov [rsp+SEG_Y], rax
    mov rax, [rcx+8]
    mov [rsp+SEG_Q], rax
    mov rax, [rcx+16]
    mov [rsp+SEG_D], rax
    mov rax, [rcx+24]
    mov [rsp+SEG_BS], rax
    mov rbp, rsp
    mov rsi, r12
    mov rdx, [rsp+64]
    add rdx, r12
    push rbx
    push r12
    push r13
    push r14
    push r15
    call [rip+mv_post]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    add qword ptr [rsp+48], 32
    dec qword ptr [rsp+56]
    jnz 7b
8:  add r12, [rsp+64]
    cmp r12, r13
    jb 2b
    add rsp, 72
    pop r15
    pop r14
    pop rbp
    pop rbx
    ret

# ---- The two low-power E-cores as helpers of large row jobs ----
# As threads of the pool they made every product slower: a fixed share or a last chunk on a
# core of 2.3 GHz is what the other eleven wait for.  Here they are outside the pool: they
# watch the job word as a worker does and take chunks of a row job only while more than a
# quarter of the rows of a node is still unclaimed, so the job never ends on them.
.ifndef LP_HELP
.equ LP_HELP, 0
.endif
.bss
lp_started: .skip 8
.text
lp_start:
.if LP_HELP
    cmp qword ptr [rip+lp_started], 0
    jne 9f
    mov qword ptr [rip+lp_started], 1
    cmp qword ptr [rip+pool_n], 12
    jne 9f
    push rbx
    mov ebx, 12
1:  mov edi, G_STACK
    call alloc
    lea rsi, [rax+G_STACK-16]
    mov [rsi], rbx                  # the helper finds its cpu on its stack
    mov eax, SYS_clone
    mov edi, 0x50f00
    xor edx, edx
    xor r10d, r10d
    xor r8d, r8d
    syscall
    test rax, rax
    jz lp_helper
    inc ebx
    cmp ebx, 14
    jb 1b
    pop rbx
.endif
9:  ret

lp_helper:
    mov rcx, [rsp]
    mov eax, 1
    shl rax, cl
    push rax
    mov eax, SYS_setaffinity
    xor edi, edi
    mov esi, 8
    mov rdx, rsp
    syscall
    pop rax
    xor r12d, r12d
1:  mov ecx, G_SPIN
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
    xor esi, esi
    mov edx, r12d
    xor r10d, r10d
    syscall
    lock dec dword ptr [rip+n_sleep]
    jmp 1b
4:  mov r12d, eax
    cmp qword ptr [rip+job_kind], 1
    jne 1b
    mov r15, [rip+dyn_chunk]
    test r15, r15
    jz 1b
    mov r13, [rip+dyn_fn]
    cmp eax, [rip+job_seq]
    jne 1b
    mov ebp, 1                      # node 1 first, then node 0
    mov r14d, 2
5:  lea rbx, [rip+claim0]
    lea rax, [rip+claim1]
    test ebp, ebp
    cmovnz rbx, rax
6:  mov rax, [rbx]
    mov rcx, rax
    shr rcx, 32
    cmp ecx, r12d
    jne 1b
    mov esi, eax                    # first unclaimed row
    lea rdx, [rip+dyn_rows]
    mov rdx, [rdx+rbp*8]
    mov rdi, rdx
    sub rdi, rsi
    jbe 7f
    shl rdi, 2                      # less than a quarter of the node's rows left: not here
    cmp rdi, rdx
    jbe 7f
    lea rdi, [rsi+r15]
    cmp rdi, rdx
    cmova rdi, rdx
    shl rcx, 32
    or rcx, rdi
    lock cmpxchg [rbx], rcx
    jne 6b
    mov rdx, rdi
    sub rdi, rsi
    push rdi
    push rbx
    mov rdi, rbp
    call r13                        # fn(rdi = node, rsi = first, rdx = end); keeps rbx, rbp, r12-r15
    pop rbx
    pop rdi
    lock add [rip+rows_done], rdi
    jmp 6b
7:  xor ebp, 1
    dec r14d
    jnz 5b
    jmp 1b
