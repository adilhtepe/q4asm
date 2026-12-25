# GGUF reader: maps a model file and fills the tensor table and the metadata table.
.include "defs.inc"

.bss
.globl tensors, n_tensors, kvs, n_kvs, opt_list, gguf_id
.lcomm gguf_id, 8                   # from size and modification time of every file loaded
.lcomm tensors, MAX_TENSORS << T_SHIFT
.lcomm n_tensors, 8
.lcomm kvs, MAX_KVS << K_SHIFT
.lcomm n_kvs, 8
.lcomm statbuf, 144
.lcomm alignment, 8
.lcomm opt_list, 8                  # non-zero: print every tensor while loading

.section .rodata
type_sizes:                         # byte size of the scalar gguf value types 0..12
    .byte 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
s_alignment:    .ascii "general.alignment"
e_open:         .asciz "q4asm: cannot open or map the model file\n"
e_magic:        .asciz "q4asm: not a GGUF version 3 file, or a tensor has more than 4 dimensions\n"
e_many:         .asciz "q4asm: too many tensors or metadata entries\n"
e_type:         .asciz "q4asm: unsupported metadata value type\n"

.text
.globl gguf_load

# Every length, count and offset read from the file is checked against its end before
# it is used, so a damaged or hostile file stops the program with a message.
.equ FILE_TYPES, 0x40107103         # ggml types a file may hold: 0, 1, 8, 12, 13, 14, 20, 30

# rdi = path (zero-terminated). One call per file of a split model.
gguf_load:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov eax, SYS_open
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js .Lerr_open
    mov rbx, rax                    # fd
    mov eax, SYS_fstat
    mov rdi, rbx
    lea rsi, [rip+statbuf]
    syscall
    test rax, rax
    js .Lerr_open
    mov rax, [rip+gguf_id]
    imul rax, rax, 1000003
    add rax, [rip+statbuf+48]
    xor rax, [rip+statbuf+88]       # st_mtime
    mov [rip+gguf_id], rax
    mov rsi, [rip+statbuf+48]       # st_size
    cmp rsi, 24                     # magic, version and the two counts
    jb .Lerr_trunc
    mov eax, SYS_mmap
    xor edi, edi
    mov edx, 1                      # PROT_READ
    mov r10d, 2                     # MAP_PRIVATE
    mov r8, rbx
    xor r9d, r9d
    syscall
    cmp rax, -4096
    ja .Lerr_open
    mov r13, rax                    # r13 = start of the mapped file
    mov r14, rax
    add r14, [rip+statbuf+48]       # r14 = its end
    cmp dword ptr [r13], 0x46554747 # "GGUF"
    jne .Lerr_magic
    cmp dword ptr [r13+4], 3
    jne .Lerr_magic
    mov r15, [r13+8]                # tensor count
    mov rbx, [r13+16]               # metadata count
    lea r12, [r13+24]               # r12 = read cursor
    mov qword ptr [rip+alignment], 32

.Lkv:
    test rbx, rbx
    jz .Lkv_done
    mov eax, 8
    call need
    mov rcx, [r12]                  # key length
    mov rax, rcx
    add rax, 12                     # the length, the key and the value type
    jc .Lerr_trunc
    call need
    lea rsi, [r12+8]                # key
    lea r12, [r12+rcx+8]
    mov eax, [r12]                  # value type
    add r12, 4
    mov rdx, [rip+n_kvs]
    cmp rdx, MAX_KVS
    jae .Lerr_many
    mov rdi, rdx
    shl rdi, K_SHIFT
    lea r8, [rip+kvs]
    add rdi, r8
    mov [rdi+K_KEY], rsi
    mov [rdi+K_KLEN], rcx
    mov [rdi+K_TYPE], rax
    mov [rdi+K_VAL], r12
    inc rdx
    mov [rip+n_kvs], rdx
    cmp rcx, 17
    jne 1f
    lea rdi, [rip+s_alignment]
    repe cmpsb
    jne 1f
    cmp eax, 4                      # a u32 (eax is also the 4 bytes it needs), a power of two
    jne .Lerr_align
    call need
    mov edx, [r12]
    test edx, edx
    jz .Lerr_align
    lea ecx, [rdx-1]
    test ecx, edx
    jnz .Lerr_align
    mov [rip+alignment], rdx
1:  mov edi, eax
    call skip_value
    dec rbx
    jmp .Lkv

.Lkv_done:
    mov rbp, [rip+n_tensors]        # index of the first tensor of this file
    mov rbx, r15
.Lti:
    test rbx, rbx
    jz .Lti_done
    mov rdx, [rip+n_tensors]
    cmp rdx, MAX_TENSORS
    jae .Lerr_many
    mov rdi, rdx
    shl rdi, T_SHIFT
    lea rax, [rip+tensors]
    add rdi, rax
    inc rdx
    mov [rip+n_tensors], rdx
    mov eax, 8
    call need
    mov rcx, [r12]
    mov rax, rcx
    add rax, 12                     # the length, the name and the number of dimensions
    jc .Lerr_trunc
    call need
    lea rsi, [r12+8]
    lea r12, [r12+rcx+8]
    mov [rdi+T_NAME], rsi
    mov [rdi+T_NLEN], rcx
    mov ecx, [r12]                  # number of dimensions
    add r12, 4
    cmp ecx, 4
    ja .Lerr_magic
    mov [rdi+T_NDIM], ecx
    lea eax, [rcx*8+12]             # the dimensions, the type and the offset
    call need
    mov qword ptr [rdi+T_DIMS], 1
    mov qword ptr [rdi+T_DIMS+8], 1
    mov qword ptr [rdi+T_DIMS+16], 1
    mov qword ptr [rdi+T_DIMS+24], 1
    xor edx, edx
2:  cmp edx, ecx
    jae 3f
    mov rax, [r12]
    add r12, 8
    test rax, rax                   # a dimension of 0: a tensor without elements
    jz .Lerr_dim
    mov [rdi+T_DIMS+rdx*8], rax
    inc edx
    jmp 2b
3:  mov eax, [r12]
    cmp eax, 31
    jae .Lerr_ttype
    mov edx, FILE_TYPES
    bt edx, eax
    jnc .Lerr_ttype
    mov [rdi+T_TYPE], eax
    mov rax, [r12+4]                # offset inside the data section, fixed up below
    mov [rdi+T_DATA], rax
    add r12, 12
    dec rbx
    jmp .Lti

.Lti_done:
    mov rax, r12                    # data section starts at the next aligned offset
    sub rax, r13
    mov rcx, [rip+alignment]
    lea rax, [rax+rcx-1]
    xor edx, edx
    div rcx
    imul rax, rcx
    add rax, r13
    mov rbx, rax
    cmp rbx, r14
    ja .Lerr_trunc
4:  cmp rbp, [rip+n_tensors]
    jae 5f
    mov rdi, rbp
    shl rdi, T_SHIFT
    lea rcx, [rip+tensors]
    add rdi, rcx
    call tensor_fit
    add [rdi+T_DATA], rbx
    cmp qword ptr [rip+opt_list], 0
    je 6f
    mov rsi, r13
    call print_tensor
6:  inc rbp
    jmp 4b
5:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.Lerr_open:
    lea rsi, [rip+e_open]
    jmp die
.Lerr_magic:
    lea rsi, [rip+e_magic]
    jmp die
.Lerr_many:
    lea rsi, [rip+e_many]
    jmp die
.Lerr_type:
    lea rsi, [rip+e_type]
    jmp die
.Lerr_trunc:
    lea rsi, [rip+e_trunc]
    jmp die
.Lerr_align:
    lea rsi, [rip+e_align]
    jmp die
.Lerr_ttype:
    lea rsi, [rip+e_ttype]
    jmp die
.Lerr_dim:                          # (here, so that the short jumps to .Lerr_trunc from above
    lea rsi, [rip+e_dim]            # and to .Lerr_data from below keep their length)
    jmp die
.Lerr_data:
    lea rsi, [rip+e_data]
    jmp die

# Stop unless rax bytes are left in the file from the cursor r12 to its end r14.
# Clobbers rdx.
need:
    mov rdx, r14
    sub rdx, r12
    cmp rax, rdx
    ja .Lerr_trunc
    ret

# Stop unless the tensor rdi has whole blocks in a row and its data, at its offset from
# the data section rbx, starts aligned and ends inside the file (end r14). No dimension
# is 0 here: gguf_load stops on one where it reads them.
# Clobbers rax, rcx, rdx, rsi.
tensor_fit:
    mov eax, [rdi+T_TYPE]
    lea rcx, [rip+blk_elems]
    mov esi, [rcx+rax*4]            # elements per block (not 0 for the types accepted)
    lea rcx, [rip+blk_bytes]
    mov ecx, [rcx+rax*4]
    mov rax, [rdi+T_DIMS]
    xor edx, edx
    div rsi
    test rdx, rdx
    jnz .Lerr_data
    mul rcx                         # bytes in a row, then in the tensor
    jc .Lerr_data
    mul qword ptr [rdi+T_DIMS+8]
    jc .Lerr_data
    mul qword ptr [rdi+T_DIMS+16]
    jc .Lerr_data
    mul qword ptr [rdi+T_DIMS+24]
    jc .Lerr_data
    mov rsi, [rdi+T_DATA]           # offset in the data section
    mov rcx, [rip+alignment]
    dec rcx
    test rsi, rcx
    jnz .Lerr_data
    add rax, rsi
    jc .Lerr_data
    mov rdx, r14
    sub rdx, rbx
    cmp rax, rdx
    ja .Lerr_data
    ret

# Advance the cursor r12 over one metadata value. edi = value type.
skip_value:
    cmp edi, 8
    je .Lsv_str
    cmp edi, 9
    je .Lsv_arr
    cmp edi, 12
    ja .Lerr_type
    lea rax, [rip+type_sizes]
    movzx eax, byte ptr [rax+rdi]
    call need
    add r12, rax
    ret
.Lsv_str:
    mov eax, 8
    call need
    mov rax, [r12]
    add rax, 8
    jc .Lerr_trunc
    call need
    add r12, rax
    ret
.Lsv_arr:
    mov eax, 12
    call need
    mov edi, [r12]                  # element type
    mov rcx, [r12+4]                # element count
    add r12, 12
    cmp edi, 8
    je .Lsv_arr_str
    cmp edi, 9                      # arrays of arrays do not occur in model files
    je .Lerr_type
    cmp edi, 12
    ja .Lerr_type
    lea rax, [rip+type_sizes]
    movzx eax, byte ptr [rax+rdi]
    mul rcx
    jc .Lerr_trunc
    call need
    add r12, rax
    ret
.Lsv_arr_str:
    test rcx, rcx
    jz 2f
1:  mov eax, 8
    call need
    mov rax, [r12]
    add rax, 8
    jc .Lerr_trunc
    call need
    add r12, rax
    dec rcx
    jnz 1b
2:  ret

# Print "name <tab> type <tab> dims <tab> file offset". rdi = entry, rsi = file start.
print_tensor:
    push rbx
    push r12
    push r13
    mov rbx, rdi
    mov r12, rsi
    mov rsi, [rbx+T_NAME]
    mov rdx, [rbx+T_NLEN]
    call out_bytes
    mov al, 9
    call out_char
    mov eax, [rbx+T_TYPE]
    call out_u64
    mov al, 9
    call out_char
    xor r13d, r13d
1:  cmp r13d, [rbx+T_NDIM]
    jae 3f
    test r13d, r13d
    jz 2f
    mov al, ','
    call out_char
2:  mov rax, [rbx+T_DIMS+r13*8]
    call out_u64
    inc r13d
    jmp 1b
3:  mov al, 9
    call out_char
    mov rax, [rbx+T_DATA]
    sub rax, r12
    call out_u64
    mov al, 10
    call out_char
    pop r13
    pop r12
    pop rbx
    ret

e_trunc:        .asciz "q4asm: the model file ends inside its header or a tensor table entry\n"
e_align:        .asciz "q4asm: general.alignment is not a u32 power of two\n"
e_ttype:        .asciz "q4asm: a tensor of the model file has a type this engine does not read\n"
e_data:         .asciz "q4asm: the data of a tensor is not whole blocks, not aligned, or past the end of the file\n"
e_dim:          .asciz "q4asm: a tensor of the model file has a dimension of 0\n"
.skip 9, 0xcc                        # keeps the code of the files after this one a multiple of 256 bytes from where it was measured
