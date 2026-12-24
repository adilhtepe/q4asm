# Small helpers: strings, numbers, tensor lookup, memory, raw output.  AArch64; follows
# src/util.s.
.include "defs.inc"

.section .rodata
e_map:      .asciz "q4asm: cannot open or map the file\n"
e_mem:      .asciz "q4asm: out of memory\n"
e_write:    .asciz "q4asm: write failed\n"

.text
.globl str_eq, parse_u64, find_tensor, tensor_count, alloc, write_all, map_file

# Compare two zero-terminated strings rsi and rdi. The flags say "equal" (b.eq) when they
# are. Clobbers rsi, rdi.
str_eq:
1:  ldrb t0w, [rsi]
    ldrb t1w, [rdi]
    cmp t0w, t1w
    b.ne 2f
    add rsi, rsi, #1
    add rdi, rdi, #1
    cbnz t0w, 1b                    // at the end the flags are those of the equal bytes
2:  ret

# rsi = decimal string -> rax. Stops at the first non-digit. Clobbers rcx, rsi.
parse_u64:
    mov rax, #0
    mov t0, #10
1:  ldrb ecx, [rsi]
    sub ecx, ecx, #'0'
    cmp ecx, #9
    b.hi 2f
    madd rax, rax, t0, rcx
    add rsi, rsi, #1
    b 1b
2:  ret

# rsi = zero-terminated tensor name -> rax = table entry, or 0. Clobbers rcx, rdx, rdi, r8, r9.
find_tensor:
    mov rdx, #0
1:  ldrb t0w, [rsi, rdx]            // rdx = length of the wanted name
    cbz t0w, 2f
    add rdx, rdx, #1
    b 1b
2:  LA rax, tensors
    LA t0, n_tensors
    ldr r8, [t0]
3:  cbz r8, 6f
    ldr t0, [rax, #T_NLEN]
    cmp rdx, t0
    b.ne 5f
    ldr rdi, [rax, #T_NAME]
    mov rcx, #0
4:  cmp rcx, rdx
    b.eq 7f
    ldrb r9d, [rsi, rcx]
    ldrb t0w, [rdi, rcx]
    cmp r9d, t0w
    b.ne 5f
    add rcx, rcx, #1
    b 4b
5:  add rax, rax, #(1 << T_SHIFT)
    sub r8, r8, #1
    b 3b
6:  mov rax, #0
7:  ret

# rdi = table entry -> rax = number of elements.
tensor_count:
    ldr rax, [rdi, #T_DIMS]
    ldr t0, [rdi, #T_DIMS+8]
    mul rax, rax, t0
    ldr t0, [rdi, #T_DIMS+16]
    mul rax, rax, t0
    ldr t0, [rdi, #T_DIMS+24]
    mul rax, rax, t0
    ret

# rdi = byte count -> rax = zero-filled, page-aligned memory. Exits when the kernel refuses.
# Clobbers rdx, rsi, rdi, r8, r9, r10.
alloc:
    mov rsi, rdi
    mov rdi, #0
    mov rdx, #3                     // PROT_READ | PROT_WRITE
    mov r10, #0x22                  // MAP_PRIVATE | MAP_ANONYMOUS
    mov r8, #-1
    mov r9, #0
    SYSCALL SYS_mmap
    cmn rax, #4096
    b.hi 1f
    ret
1:  LA rsi, e_mem
    b die

# Write rdx bytes at rsi to stdout, past the output buffer. Flushes the buffer first.
write_all:
    PUSH x30
    bl out_flush
1:  cbz rdx, 2f
    mov rdi, #1
    SYSCALL SYS_write
    cmp rax, #0
    b.le 3f
    add rsi, rsi, rax
    sub rdx, rdx, rax
    b 1b
2:  POP x30
    ret
3:  LA rsi, e_write
    b die

# Map a file read-only.  rdi = path -> rax = address, rdx = size in bytes.  Exits when the
# file cannot be opened or mapped.  Clobbers rcx, rsi, rdi, r8-r11.
map_file:
    sub sp, sp, #160
    OPEN_RD
    tbnz rax, #63, 1f
    mov r8, rax
    mov rdi, r8
    mov rsi, sp
    SYSCALL SYS_fstat
    tbnz rax, #63, 1f
    ldr rsi, [sp, #48]              // st_size
    mov rdi, #0
    mov rdx, #1                     // PROT_READ
    mov r10, #2                     // MAP_PRIVATE
    mov r9, #0
    SYSCALL SYS_mmap
    cmn rax, #4096
    b.hi 1f
    ldr rdx, [sp, #48]
    add sp, sp, #160
    ret
1:  LA rsi, e_map
    b die
