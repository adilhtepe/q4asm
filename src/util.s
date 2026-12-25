# Small helpers: strings, numbers, tensor lookup, memory, raw output.
.include "defs.inc"

.section .rodata
e_map:      .asciz "q4asm: cannot open or map the file\n"
e_mem:      .asciz "q4asm: out of memory\n"
# (e_write is not used since out_write, zzio.s, has the message of a failed write; it
# stays so that the constants behind it keep their place.)
e_write:    .asciz "q4asm: write failed\n"

.text
.globl str_eq, parse_u64, find_tensor, tensor_count, alloc, write_all, map_file

# Compare two zero-terminated strings rsi and rdi. ZF set when equal. Clobbers al, rsi, rdi.
str_eq:
1:  mov al, [rsi]
    cmp al, [rdi]
    jne 2f
    inc rsi
    inc rdi
    test al, al
    jnz 1b
2:  ret

# rsi = decimal string -> rax. Stops at the first non-digit. Clobbers rcx, rsi.
parse_u64:
    xor eax, eax
1:  movzx ecx, byte ptr [rsi]
    sub ecx, '0'
    cmp ecx, 9
    ja 2f
    imul rax, rax, 10
    add rax, rcx
    inc rsi
    jmp 1b
2:  ret

# rsi = zero-terminated tensor name -> rax = table entry, or 0. Clobbers rcx, rdx, rdi, r8, r9.
find_tensor:
    xor edx, edx
1:  cmp byte ptr [rsi+rdx], 0       # rdx = length of the wanted name
    je 2f
    inc rdx
    jmp 1b
2:  lea rax, [rip+tensors]
    mov r8, [rip+n_tensors]
3:  test r8, r8
    jz 6f
    cmp rdx, [rax+T_NLEN]
    jne 5f
    mov rdi, [rax+T_NAME]
    xor ecx, ecx
4:  cmp rcx, rdx
    je 7f
    mov r9b, [rsi+rcx]
    cmp r9b, [rdi+rcx]
    jne 5f
    inc rcx
    jmp 4b
5:  add rax, 1 << T_SHIFT
    dec r8
    jmp 3b
6:  xor eax, eax
7:  ret

# rdi = table entry -> rax = number of elements.
tensor_count:
    mov rax, [rdi+T_DIMS]
    imul rax, [rdi+T_DIMS+8]
    imul rax, [rdi+T_DIMS+16]
    imul rax, [rdi+T_DIMS+24]
    ret

# rdi = byte count -> rax = zero-filled, page-aligned memory. Exits when the kernel refuses.
alloc:
    mov rsi, rdi
    mov eax, SYS_mmap
    xor edi, edi
    mov edx, 3                      # PROT_READ | PROT_WRITE
    mov r10d, 0x22                  # MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, -1
    xor r9d, r9d
    syscall
    cmp rax, -4096
    ja 1f
    ret
1:  lea rsi, [rip+e_mem]
    jmp die

# Write rdx bytes at rsi to stdout, past the output buffer, all of them.  Flushes the
# buffer first.  A write that fails ends the program with a message and exit status 1
# (out_write, zzio.s: the loop that stood here, which also makes an interrupted write
# again; the filling keeps the code behind it where it was, SYSC being the bytes of the
# system call instruction).  Clobbers rax, rcx, rsi, rdi, r11.
.ifdef MACOS
.equ SYSC, 5
.else
.equ SYSC, 2
.endif
write_all:
    call out_flush
    jmp out_write
    .skip 36+SYSC, 0xcc

# Map a file read-only.  rdi = path -> rax = address, rdx = size in bytes.  Exits when the
# file cannot be opened or mapped.  Clobbers rcx, rsi, rdi, r8-r11.
map_file:
    sub rsp, 152
    mov eax, SYS_open
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js 1f
    mov r8, rax
    mov eax, SYS_fstat
    mov rdi, r8
    mov rsi, rsp
    syscall
    test rax, rax
    js 1f
    mov rsi, [rsp+48]               # st_size
    mov eax, SYS_mmap
    xor edi, edi
    mov edx, 1                      # PROT_READ
    mov r10d, 2                     # MAP_PRIVATE
    xor r9d, r9d
    syscall
    cmp rax, -4096
    ja 1f
    mov rdx, [rsp+48]
    add rsp, 152
    ret
1:  lea rsi, [rip+e_map]
    jmp die
