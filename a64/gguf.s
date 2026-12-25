# GGUF reader: maps a model file and fills the tensor table and the metadata table.
# AArch64; follows src/gguf.s.
.include "defs.inc"

.bss
.globl tensors, n_tensors, kvs, n_kvs, opt_list, gguf_id
.lcomm gguf_id, 8                   // from size and modification time of every file loaded
.lcomm tensors, MAX_TENSORS << T_SHIFT
.lcomm n_tensors, 8
.lcomm kvs, MAX_KVS << K_SHIFT
.lcomm n_kvs, 8
.lcomm statbuf, 144
.lcomm alignment, 8
.lcomm opt_list, 8                  // non-zero: print every tensor while loading

.section .rodata
type_sizes:                         // byte size of the scalar gguf value types 0..12
    .byte 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
s_alignment:    .ascii "general.alignment"
e_open:         .asciz "q4asm: cannot open or map the model file\n"
e_magic:        .asciz "q4asm: not a GGUF version 3 file, or a tensor has more than 4 dimensions\n"
e_many:         .asciz "q4asm: too many tensors or metadata entries\n"
e_type:         .asciz "q4asm: unsupported metadata value type\n"
e_trunc:        .asciz "q4asm: the model file ends inside its header or a tensor table entry\n"
e_align:        .asciz "q4asm: general.alignment is not a u32 power of two\n"
e_ttype:        .asciz "q4asm: a tensor of the model file has a type this engine does not read\n"
e_data:         .asciz "q4asm: the data of a tensor is not whole blocks, not aligned, or past the end of the file\n"
e_dim:          .asciz "q4asm: a tensor of the model file has a dimension of 0\n"

.text
.globl gguf_load

# Every length, count and offset read from the file is checked against its end before
# it is used, so a damaged or hostile file stops the program with a message.
.equ FILE_TYPES, 0x40107103         // ggml types a file may hold: 0, 1, 8, 12, 13, 14, 20, 30

# rdi = path (zero-terminated). One call per file of a split model.
# Clobbers rax, rcx, rdx, rsi, rdi, r8 .. r11.
gguf_load:
    stp x30, rbx, [sp, #-64]!
    stp rbp, r12, [sp, #16]
    stp r13, r14, [sp, #32]
    str r15, [sp, #48]
    OPEN_RD
    tbnz rax, #63, .Lerr_open
    mov rbx, rax                    // fd
    mov rdi, rbx
    LA rsi, statbuf
    SYSCALL SYS_fstat
    tbnz rax, #63, .Lerr_open
    LA t0, gguf_id
    ldr rax, [t0]
    mov t1, #0x4243                 // 1000003
    movk t1, #0xf, lsl #16
    mul rax, rax, t1
    ldr t1, [rsi, #48]
    add rax, rax, t1
    ldr t1, [rsi, #88]              // st_mtime
    eor rax, rax, t1
    str rax, [t0]
    ldr rsi, [rsi, #48]             // st_size
    cmp rsi, #24                    // magic, version and the two counts
    b.lo .Lerr_trunc
    mov rdi, #0
    mov rdx, #1                     // PROT_READ
    mov r10, #2                     // MAP_PRIVATE
    mov r8, rbx
    mov r9, #0
    SYSCALL SYS_mmap
    cmn rax, #4096
    b.hi .Lerr_open
    mov r13, rax                    // r13 = start of the mapped file
    add r14, rax, rsi               // r14 = its end
    ldr t0w, [r13]
    mov t1w, #0x4747                // "GGUF"
    movk t1w, #0x4655, lsl #16
    cmp t0w, t1w
    b.ne .Lerr_magic
    ldr t0w, [r13, #4]
    cmp t0w, #3
    b.ne .Lerr_magic
    ldr r15, [r13, #8]              // tensor count
    ldr rbx, [r13, #16]             // metadata count
    add r12, r13, #24               // r12 = read cursor
    LA t0, alignment
    mov t1, #32
    str t1, [t0]

.Lkv:
    cbz rbx, .Lkv_done
    mov rax, #8
    bl need
    ldr rcx, [r12]                  // key length
    adds rax, rcx, #12              // the length, the key and the value type
    b.cs .Lerr_trunc
    bl need
    add rsi, r12, #8                // key
    add r12, r12, rcx
    add r12, r12, #8
    ldr eax, [r12]                  // value type
    add r12, r12, #4
    LA t0, n_kvs
    ldr rdx, [t0]
    cmp rdx, #MAX_KVS
    b.hs .Lerr_many
    LA r8, kvs
    add rdi, r8, rdx, lsl #K_SHIFT
    str rsi, [rdi, #K_KEY]
    str rcx, [rdi, #K_KLEN]
    str rax, [rdi, #K_TYPE]
    str r12, [rdi, #K_VAL]
    add rdx, rdx, #1
    str rdx, [t0]
    cmp rcx, #17
    b.ne 1f
    LA rdi, s_alignment
    mov t0, #0                      // repe cmpsb
7:  ldrb t1w, [rsi, t0]
    ldrb t2w, [rdi, t0]
    cmp t1w, t2w
    b.ne 1f
    add t0, t0, #1
    cmp t0, #17
    b.lo 7b
    cmp eax, #4                     // a u32 (eax is also the 4 bytes it needs), a power of two
    b.ne .Lerr_align
    bl need
    ldr edx, [r12]
    cbz edx, .Lerr_align
    sub ecx, edx, #1
    tst ecx, edx
    b.ne .Lerr_align
    LA t0, alignment
    str rdx, [t0]
1:  mov edi, eax
    bl skip_value
    sub rbx, rbx, #1
    b .Lkv

.Lkv_done:
    LA t0, n_tensors
    ldr rbp, [t0]                   // index of the first tensor of this file
    mov rbx, r15
.Lti:
    cbz rbx, .Lti_done
    LA t0, n_tensors
    ldr rdx, [t0]
    cmp rdx, #MAX_TENSORS
    b.hs .Lerr_many
    LA rax, tensors
    add rdi, rax, rdx, lsl #T_SHIFT
    add rdx, rdx, #1
    str rdx, [t0]
    mov rax, #8
    bl need
    ldr rcx, [r12]
    adds rax, rcx, #12              // the length, the name and the number of dimensions
    b.cs .Lerr_trunc
    bl need
    add rsi, r12, #8
    add r12, r12, rcx
    add r12, r12, #8
    str rsi, [rdi, #T_NAME]
    str rcx, [rdi, #T_NLEN]
    ldr ecx, [r12]                  // number of dimensions
    add r12, r12, #4
    cmp ecx, #4
    b.hi .Lerr_magic
    str ecx, [rdi, #T_NDIM]
    lsl eax, ecx, #3                // the dimensions, the type and the offset
    add eax, eax, #12
    bl need
    mov t0, #1
    str t0, [rdi, #T_DIMS]
    str t0, [rdi, #T_DIMS+8]
    str t0, [rdi, #T_DIMS+16]
    str t0, [rdi, #T_DIMS+24]
    mov edx, #0
2:  cmp edx, ecx
    b.hs 3f
    ldr rax, [r12], #8
    cbz rax, .Lerr_dim              // a dimension of 0: a tensor without elements
    add t0, rdi, rdx, lsl #3
    str rax, [t0, #T_DIMS]
    add edx, edx, #1
    b 2b
3:  ldr eax, [r12]
    cmp eax, #31
    b.hs .Lerr_ttype
    mov t0w, #0x7103                // FILE_TYPES
    movk t0w, #0x4010, lsl #16
    lsr t0w, t0w, eax
    tbz t0w, #0, .Lerr_ttype
    str eax, [rdi, #T_TYPE]
    ldr rax, [r12, #4]              // offset inside the data section, fixed up below
    str rax, [rdi, #T_DATA]
    add r12, r12, #12
    sub rbx, rbx, #1
    b .Lti

.Lti_done:
    sub rax, r12, r13               // data section starts at the next aligned offset
    LA t0, alignment
    ldr rcx, [t0]
    add rax, rax, rcx
    sub rax, rax, #1
    udiv rax, rax, rcx
    mul rax, rax, rcx
    add rax, rax, r13
    mov rbx, rax
    cmp rbx, r14
    b.hi .Lerr_trunc
4:  LA t0, n_tensors
    ldr t0, [t0]
    cmp rbp, t0
    b.hs 5f
    LA rcx, tensors
    add rdi, rcx, rbp, lsl #T_SHIFT
    bl tensor_fit
    ldr t0, [rdi, #T_DATA]
    add t0, t0, rbx
    str t0, [rdi, #T_DATA]
    LA t0, opt_list
    ldr t0, [t0]
    cbz t0, 6f
    mov rsi, r13
    bl print_tensor
6:  add rbp, rbp, #1
    b 4b
5:  ldr r15, [sp, #48]
    ldp r13, r14, [sp, #32]
    ldp rbp, r12, [sp, #16]
    ldp x30, rbx, [sp], #64
    ret

.Lerr_open:
    LA rsi, e_open
    b die
.Lerr_magic:
    LA rsi, e_magic
    b die
.Lerr_many:
    LA rsi, e_many
    b die
.Lerr_type:
    LA rsi, e_type
    b die
.Lerr_trunc:
    LA rsi, e_trunc
    b die
.Lerr_align:
    LA rsi, e_align
    b die
.Lerr_ttype:
    LA rsi, e_ttype
    b die
.Lerr_dim:
    LA rsi, e_dim
    b die
.Lerr_data:
    LA rsi, e_data
    b die

# Stop unless rax bytes are left in the file from the cursor r12 to its end r14.
# Clobbers rdx.
need:
    sub rdx, r14, r12
    cmp rax, rdx
    b.hi .Lerr_trunc
    ret

# Stop unless the tensor rdi has whole blocks in a row and its data, at its offset from
# the data section rbx, starts aligned and ends inside the file (end r14). No dimension
# is 0 here: gguf_load stops on one where it reads them.
# Clobbers rax, rcx, rdx, rsi.
tensor_fit:
    ldr eax, [rdi, #T_TYPE]
    LA rcx, blk_elems
    ldr esi, [rcx, rax, lsl #2]     // elements per block (not 0 for the types accepted)
    LA rcx, blk_bytes
    ldr ecx, [rcx, rax, lsl #2]
    ldr rax, [rdi, #T_DIMS]
    udiv t0, rax, rsi
    msub rdx, t0, rsi, rax
    mov rax, t0
    cbnz rdx, .Lerr_data
    MULHI t0, rcx                   // bytes in a row, then in the tensor
    cbnz t0, .Lerr_data
    ldr t1, [rdi, #T_DIMS+8]
    MULHI t0, t1
    cbnz t0, .Lerr_data
    ldr t1, [rdi, #T_DIMS+16]
    MULHI t0, t1
    cbnz t0, .Lerr_data
    ldr t1, [rdi, #T_DIMS+24]
    MULHI t0, t1
    cbnz t0, .Lerr_data
    ldr rsi, [rdi, #T_DATA]         // offset in the data section
    LA t0, alignment
    ldr rcx, [t0]
    sub rcx, rcx, #1
    tst rsi, rcx
    b.ne .Lerr_data
    adds rax, rax, rsi
    b.cs .Lerr_data
    sub rdx, r14, rbx
    cmp rax, rdx
    b.hi .Lerr_data
    ret

# Advance the cursor r12 over one metadata value. edi = value type.
# Clobbers rax, rcx, rdx, rdi.
skip_value:
    PUSH x30
    cmp edi, #8
    b.eq .Lsv_str
    cmp edi, #9
    b.eq .Lsv_arr
    cmp edi, #12
    b.hi .Lerr_type
    LA rax, type_sizes
    ldrb eax, [rax, rdi]
    bl need
    add r12, r12, rax
.Lsv_ret:
    POP x30
    ret
.Lsv_str:
    mov rax, #8
    bl need
    ldr rax, [r12]
    adds rax, rax, #8
    b.cs .Lerr_trunc
    bl need
    add r12, r12, rax
    b .Lsv_ret
.Lsv_arr:
    mov rax, #12
    bl need
    ldr edi, [r12]                  // element type
    ldr rcx, [r12, #4]              // element count
    add r12, r12, #12
    cmp edi, #8
    b.eq .Lsv_arr_str
    cmp edi, #9                     // arrays of arrays do not occur in model files
    b.eq .Lerr_type
    cmp edi, #12
    b.hi .Lerr_type
    LA rax, type_sizes
    ldrb eax, [rax, rdi]
    MULHI t0, rcx
    cbnz t0, .Lerr_trunc
    bl need
    add r12, r12, rax
    b .Lsv_ret
.Lsv_arr_str:
    cbz rcx, .Lsv_ret
1:  mov rax, #8
    bl need
    ldr rax, [r12]
    adds rax, rax, #8
    b.cs .Lerr_trunc
    bl need
    add r12, r12, rax
    subs rcx, rcx, #1
    b.ne 1b
    b .Lsv_ret

# Print "name <tab> type <tab> dims <tab> file offset". rdi = entry, rsi = file start.
# Clobbers rax, rcx, rdx, rsi, rdi, r11.
print_tensor:
    stp x30, rbx, [sp, #-32]!
    stp r12, r13, [sp, #16]
    mov rbx, rdi
    mov r12, rsi
    ldr rsi, [rbx, #T_NAME]
    ldr rdx, [rbx, #T_NLEN]
    bl out_bytes
    mov eax, #9
    bl out_char
    ldr eax, [rbx, #T_TYPE]
    bl out_u64
    mov eax, #9
    bl out_char
    mov r13d, #0
1:  ldr t0w, [rbx, #T_NDIM]
    cmp r13d, t0w
    b.hs 3f
    cbz r13d, 2f
    mov eax, #','
    bl out_char
2:  add t0, rbx, r13, lsl #3
    ldr rax, [t0, #T_DIMS]
    bl out_u64
    add r13d, r13d, #1
    b 1b
3:  mov eax, #9
    bl out_char
    ldr rax, [rbx, #T_DATA]
    sub rax, rax, r12
    bl out_u64
    mov eax, #10
    bl out_char
    ldp r12, r13, [sp, #16]
    ldp x30, rbx, [sp], #32
    ret
