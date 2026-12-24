# q4asm entry point, AArch64 port.  Follows src/main.s; the commands that are ported:
#   q4asm list <files...>                     print the tensor table
# Every other command of src/main.s ends with the usage text, and so does an option before
# the command (-t, -b, --lora, ...: none is read yet).  The usage text names what this
# build has, so it is not the one of src/main.s.  docs/arm64.md says what is ported and
# what is next.
.include "defs.inc"

.section .rodata
s_usage:    .ascii "usage: q4asm <command>; commands of the AArch64 port so far:\n"
            .asciz "       q4asm list <model.gguf> [<second split file>]\n"
s_list:     .asciz "list"

.text
.globl _start
_start:
    ldr rbx, [sp]                   // argc
    add rbp, sp, #8                 // argv
    cmp rbx, #3
    b.lo .Lusage
    ldr rsi, [rbp, #8]
    LA rdi, s_list
    bl str_eq
    b.eq .Lcmd_list
.Lusage:
    LA rsi, s_usage
    b die

.Lcmd_list:
    LA t0, opt_list
    mov t1, #1
    str t1, [t0]
    mov r12, #2
    bl load_files
    b exit_ok

# Load argv[r12 .. argc-1] as model files.
load_files:
    PUSH x30
1:  cmp r12, rbx
    b.hs 2f
    ldr rdi, [rbp, r12, lsl #3]
    bl gguf_load
    add r12, r12, #1
    b 1b
2:  POP x30
    ret
