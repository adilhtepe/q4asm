# Shared constants. Included by every source file.
.intel_syntax noprefix

.equ SYS_write, 1
.equ SYS_open, 2
.equ SYS_fstat, 5
.equ SYS_mmap, 9
.equ SYS_exit, 60

# Tensor table entry (64 bytes)
.equ T_NAME, 0          # pointer to the name bytes inside the mapped file
.equ T_NLEN, 8          # name length
.equ T_TYPE, 16         # ggml type id (u32)
.equ T_NDIM, 20         # number of dimensions (u32)
.equ T_DIMS, 24         # 4 x u64, unused dimensions are 1
.equ T_DATA, 56         # pointer to the tensor data
.equ T_SHIFT, 6
.equ MAX_TENSORS, 4096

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
.equ GT_IQ4_NL, 20
.equ GT_BF16, 30
