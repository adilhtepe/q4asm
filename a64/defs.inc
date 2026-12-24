# Shared constants of the AArch64 port.  Included by every source file of a64/.
#
# The port follows src/ routine by routine, so that a change there can be carried over
# line by line.  To keep the contracts of the routines word for word ("rdi = path ->
# rax = address"), the registers have the names of the x86-64 registers they stand for:
#
#   rdi rsi rdx r10 r8 r9   x0 .. x5    the argument registers of a Linux system call on
#                                       both machines, in the same order
#   rax rcx r11             x6 x7 x9
#   rbx rbp r12 .. r15      x19 .. x24  kept by every routine unless it says otherwise
#   t0 .. t7                x10 .. x17  scratch: what x86 does in one instruction with a
#                                       memory operand takes a register here.  Every call
#                                       may change them, and x8
#   sp, x30                             the stack pointer (16-byte aligned at all times)
#                                       and the return address, which a routine that
#                                       calls another keeps on the stack
#
# The 32-bit names (eax, r8d, t0w) are the low halves; writing one clears the upper half,
# as on x86.  There are no 8- and 16-bit names: bytes and words are loaded and stored
# with ldrb / strb / ldrh / strh.
rdi .req x0
rsi .req x1
rdx .req x2
r10 .req x3
r8  .req x4
r9  .req x5
rax .req x6
rcx .req x7
r11 .req x9
rbx .req x19
rbp .req x20
r12 .req x21
r13 .req x22
r14 .req x23
r15 .req x24
edi .req w0
esi .req w1
edx .req w2
r10d .req w3
r8d .req w4
r9d .req w5
eax .req w6
ecx .req w7
r11d .req w9
ebx .req w19
ebp .req w20
r12d .req w21
r13d .req w22
r14d .req w23
r15d .req w24
t0 .req x10
t1 .req x11
t2 .req x12
t3 .req x13
t4 .req x14
t5 .req x15
t6 .req x16
t7 .req x17
t0w .req w10
t1w .req w11
t2w .req w12
t3w .req w13
t4w .req w14
t5w .req w15
t6w .req w16
t7w .req w17

# System calls (asm-generic numbers).  There is no open, only openat.
.equ SYS_openat, 56
.equ SYS_write, 64
.equ SYS_fstat, 80
.equ SYS_exit, 94           // exit_group: ends all threads
.equ SYS_futex, 98
.equ SYS_setaffinity, 122   // sched_setaffinity
.equ SYS_munmap, 215
.equ SYS_clone, 220
.equ SYS_mmap, 222

# The x86 `syscall` with rax = \nr: the arguments are where they are there (rdi, rsi, rdx,
# r10, r8, r9), rax = the result, and no other register of those named above changes.
# Changes x8 and t6.
.macro SYSCALL nr
    mov t6, x0
    mov x8, #\nr
    svc #0
    mov rax, x0
    mov x0, t6
.endm
# open(rdi = path, read only): rax = the descriptor or a negative error number.  Leaves
# rsi = rdx = r10 = 0 (src/ sets the first two to 0 itself before the call).  Changes x8, t6.
.macro OPEN_RD
    mov t6, x0
    mov x1, x0
    mov x0, #-100           // AT_FDCWD
    mov x2, #0
    mov x3, #0
    mov x8, #SYS_openat
    svc #0
    mov rax, x0
    mov x0, t6
    mov x1, #0
.endm
# The address of a symbol.
.macro LA reg, sym
    adrp \reg, \sym
    add \reg, \reg, :lo12:\sym
.endm
# push and pop: 16 bytes a register, so that sp stays aligned.
.macro PUSH reg
    str \reg, [sp, #-16]!
.endm
.macro POP reg
    ldr \reg, [sp], #16
.endm
# rdx:rax = rax * \reg as x86 `mul`, for the tests of an overflow that follow it there
# (jc): \hi = the upper half, rax = the lower.
.macro MULHI hi, reg
    umulh \hi, rax, \reg
    mul rax, rax, \reg
.endm

# Tensor table entry (64 bytes)
.equ T_NAME, 0          // pointer to the name bytes inside the mapped file
.equ T_NLEN, 8          // name length
.equ T_TYPE, 16         // ggml type id (u32)
.equ T_NDIM, 20         // number of dimensions (u32)
.equ T_DIMS, 24         // 4 x u64, unused dimensions are 1
.equ T_DATA, 56         // pointer to the tensor data
.equ T_SHIFT, 6
.equ MAX_TENSORS, 4096
.equ TMAX, 128           // tokens per batch
.equ N_SLOT, 8*TMAX+64   // activation slots of a product: the experts take token * 8 + rank
.equ MAX_SEG, 1280       // segments of a product: {first row ptr, rows, pairs, first pair ptr}
.equ KM_PAIRS, 32        // activations a kernel for several takes in one call (its frame)
.equ MAX_PAIR, 2560      // activation / result pairs of a product: {y, q, d, bs}

# Metadata table entry (32 bytes)
.equ K_KEY, 0           // pointer to the key bytes
.equ K_KLEN, 8          // key length
.equ K_TYPE, 16         // gguf value type
.equ K_VAL, 24          // pointer to the value
.equ K_SHIFT, 5
.equ MAX_KVS, 1024

# ggml tensor types used by the model
.equ GT_F32, 0
.equ GT_F16, 1
.equ GT_Q8_0, 8
.equ GT_Q4_K, 12
.equ GT_Q5_K, 13
.equ GT_Q6_K, 14
.equ GT_IQ4_NL, 20
.equ GT_BF16, 30

# View a kernel or a post-op gets of one segment / activation pair of a product
.equ SEG_W, 0                       // kernel view of one segment / activation pair
.equ SEG_ROWS, 8
.equ SEG_Y, 16                      // result, one f32 per row
.equ SEG_Q, 24                      // activation: int8 (float kernel: the f32 vector)
.equ SEG_D, 32                      // activation scales
.equ SEG_BS, 40                     // activation sums per 16 (K-quant kernels)
