# Shared constants. Included by every source file.
.intel_syntax noprefix

# MACOS (the macOS build, see macos.s): the engine keeps its Linux system calls, and the
# instruction becomes a call of the layer that makes the macOS call for it.  The layer
# keeps every register a Linux system call keeps (all but rax, rcx and r11).
.ifdef MACOS
.macro syscall
    call os_call
.endm
.endif

.equ SYS_write, 1
.equ SYS_open, 2
.equ SYS_fstat, 5
.equ SYS_mmap, 9
.equ SYS_munmap, 11
.equ SYS_exit, 231          # exit_group: ends all threads

# Tensor table entry (64 bytes)
.equ T_NAME, 0          # pointer to the name bytes inside the mapped file
.equ T_NLEN, 8          # name length
.equ T_TYPE, 16         # ggml type id (u32)
.equ T_NDIM, 20         # number of dimensions (u32)
.equ T_DIMS, 24         # 4 x u64, unused dimensions are 1
.equ T_DATA, 56         # pointer to the tensor data
.equ T_SHIFT, 6
.equ MAX_TENSORS, 4096
.equ MAX_CTX, 131072     # tokens of context
.equ TMAX, 128           # tokens per batch
.equ N_PARK, 16          # the most kept conversations -c allows (zpark.s)
.equ RQ_N, 11            # request buffers of the server: PQ_N + 3 of http.s
.equ N_SLOT, 8*TMAX+64   # activation slots of a product: the experts take token * 8 + rank
.equ MAX_SEG, 1280       # segments of a product: {first row ptr, rows, pairs, first pair ptr}
.equ MAX_PAIR, 2560      # activation / result pairs of a product: {y, q, d, bs}
.equ SEL_MAX, 2056       # cache cells one token attends to: 512 pools of 4, and the tail
.equ ATT_CH, 128         # cells per row of the attention score job
.equ ATT_NCH, 17         # such rows per token: SEL_MAX / ATT_CH, rounded up

# Metadata table entry (32 bytes)
.equ K_KEY, 0           # pointer to the key bytes
.equ K_KLEN, 8          # key length
.equ K_TYPE, 16         # gguf value type
.equ K_VAL, 24          # pointer to the value
.equ K_SHIFT, 5
.equ MAX_KVS, 1024

# ggml tensor types used by the model
.equ GT_F32, 0
.equ GT_F16, 1
.equ GT_Q8_0, 8
.equ GT_Q4_K, 12
.equ GT_Q5_K, 13
.equ GT_Q6_K, 14
.equ GT_Q4KP, 15        # private: Q4_K, Q5_K, Q6_K blocks with the weights of every two
.equ GT_Q5KP, 16        # sub-blocks interleaved, see model_localize and the K kernels (in a
.equ GT_Q6KP, 17        # file these numbers are types the engine does not read)
.equ GT_IQ4_NL, 20
.equ GT_BF16, 30
.equ GT_Q8R, 31         # private: Q8_0 rows rearranged in memory, see model_localize
.equ GT_N6, 32          # private, lossy, off by default: Q8_0 rows stored with 6, 5 or 4 bits
.equ GT_N5, 33          # per value (option -q), see model_localize and kern_n*
.equ GT_N4, 34

# Section timer: cycles per category in `prof` (8 bytes each).  Clobbers rax, rdx.
.macro PROF_ON i
    rdtsc
    shl rdx, 32
    or rax, rdx
    sub [rip+prof+8*\i], rax
.endm
# The section of the forward pass that the job times of pool_rows are booked to.
.macro SEC i
    mov qword ptr [rip+prof_sec], \i
.endm
.macro PROF_OFF i
    rdtsc
    shl rdx, 32
    or rax, rdx
    add [rip+prof+8*\i], rax
.endm
.equ P_HC, 0
.equ P_LIN, 1
.equ P_ATT, 2
.equ P_FFN, 3
.equ P_HEAD, 4
.equ P_PLE, 5
.equ P_MATVEC, 6
.equ P_TOTAL, 7
.equ P_N, 8
.equ P_JOBS, 8
.equ P_WAIT, 9

# View a kernel or a post-op gets of one segment / activation pair of a product
.equ SEG_W, 0                       # kernel view of one segment / activation pair
.equ SEG_ROWS, 8
.equ SEG_Y, 16                      # result, one f32 per row
.equ SEG_Q, 24                      # activation: int8 (float kernel: the f32 vector)
.equ SEG_D, 32                      # activation scales
.equ SEG_BS, 40                     # activation sums per 16 (K-quant kernels)
# The table of the tools of a request (chat.s tg_build, gen.s tg_feed): per tool 32 bytes
# (name offset u32, name length u32, first parameter u32, parameters u32, mask of the
# required ones u64), per parameter 16 bytes (name offset u32, length u32, JSON types u32,
# required u32), then the names, decoded.
.equ TG_TMAX, 256
.equ TG_PMAX, 2048
.equ TG_POFF, TG_TMAX*32
.equ TG_NOFF, TG_POFF + TG_PMAX*16
.equ TG_NMAX, 65536
.equ TG_BUF, TG_NOFF + TG_NMAX
.equ TS_ST, 0                       # the reader of tool calls (tg_feed): its state,
.equ TS_LP, 8                       # the next byte of a fixed text,
.equ TS_LN, 16                      # the state after that text,
.equ TS_TOOL, 24                    # the tool of the call,
.equ TS_SEEN, 32                    # its required parameters given so far (bits),
.equ TS_CALLS, 40                   # calls finished,
.equ TS_WS, 48                      # white-space bytes in a row,
.equ TS_NL, 56                      # the last was a line feed,
.equ TS_VPOS, 64                    # bytes of "\n</parameter>\n" matched,
.equ TS_MASK, 72                    # JSON types the value may have,
.equ TS_NLEN, 80                    # the name being written: its length,
.equ TS_JS, 88                      # a reader of JSON for the value (56 bytes, see jc_step),
.equ TS_NBUF, 144                   # and the name
.equ TS_SIZE, 400
