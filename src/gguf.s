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
    mov rcx, [r12]                  # key length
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
    mov edx, [r12]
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
    mov rcx, [r12]
    lea rsi, [r12+8]
    lea r12, [r12+rcx+8]
    mov [rdi+T_NAME], rsi
    mov [rdi+T_NLEN], rcx
    mov ecx, [r12]                  # number of dimensions
    add r12, 4
    cmp ecx, 4
    ja .Lerr_magic
    mov [rdi+T_NDIM], ecx
    mov qword ptr [rdi+T_DIMS], 1
    mov qword ptr [rdi+T_DIMS+8], 1
    mov qword ptr [rdi+T_DIMS+16], 1
    mov qword ptr [rdi+T_DIMS+24], 1
    xor edx, edx
2:  cmp edx, ecx
    jae 3f
    mov rax, [r12]
    add r12, 8
    mov [rdi+T_DIMS+rdx*8], rax
    inc edx
    jmp 2b
3:  mov eax, [r12]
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
4:  cmp rbp, [rip+n_tensors]
    jae 5f
    mov rdi, rbp
    shl rdi, T_SHIFT
    lea rcx, [rip+tensors]
    add rdi, rcx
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
    add r12, rax
    ret
.Lsv_str:
    mov rax, [r12]
    lea r12, [r12+rax+8]
    ret
.Lsv_arr:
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
    imul rax, rcx
    add r12, rax
    ret
.Lsv_arr_str:
    test rcx, rcx
    jz 2f
1:  mov rax, [r12]
    lea r12, [r12+rax+8]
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
