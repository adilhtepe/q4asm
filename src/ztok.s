# Tokenizer: what src/tok.s gained after its code had its place.
#
#   tok_none, mrg_none   the messages for an array of tokens or of merges without elements
#   tok_ready            the end of tok_init: every byte must be a token
#   tok_long, tok_short  tables for the symbols of a piece that is longer than the tables
#                        of tok.s (MAX_SYM symbols), so that a piece of any length is
#                        merged as one
#
# The file is linked last, as every z*.s file, so that no code of the files before it
# moves; its strings are in .text and its variables in zvars, behind .bss (src/zenv.s).
# tok.s reaches it through calls and jumps that came out of the padding of its own code.
.include "defs.inc"

.section zvars,"aw",@nobits
.balign 8
.globl sym_off_p, sym_rank_p, sym_new_p
sym_off_p:  .skip 8                 # the tables bpe_piece works in: sym_off, sym_rank and
sym_rank_p: .skip 8                 # sym_new of tok.s, or for a long piece the memory of
sym_new_p:  .skip 8                 # tok_long
sym_map:    .skip 8                 # the memory of tok_long, 0 = none
sym_len:    .skip 8                 # its bytes

.text
e_tokn0:    .asciz "q4asm: tokenizer.ggml.tokens of the model file is empty\n"
e_mrgn0:    .asciz "q4asm: tokenizer.ggml.merges of the model file is empty\n"
e_tokbyte:  .asciz "q4asm: the vocabulary of the model file has no token for one of the 256 bytes\n"
e_toklong:  .asciz "q4asm: a piece of text without a break has 4 GiB or more\n"

.balign 16
.globl tok_none, mrg_none, tok_ready, tok_long, tok_short

# Reached by a jump from tok_init when the array of tokens (tok_none) or of merges
# (mrg_none) has no element: stops the program with the message.  No return.
tok_none:
    lea rsi, [rip+e_tokn0]
    jmp die
mrg_none:
    lea rsi, [rip+e_mrgn0]
    jmp die

# The end of tok_init.  Each of the 256 bytes must be a token: bpe_piece writes a symbol
# that is no token as its bytes, and a byte without a token would be lost without a word.
# Then the tables of bpe_piece are those of tok.s.  No input, no output; stops the
# program when a byte has no token.  Clobbers rax, rcx, rdx, rsi, rdi, r8-r11.
tok_ready:
    push rbx
    xor ebx, ebx
1:  push rbx                        # the byte as a text of length 1
    mov rsi, rsp
    mov edx, 1
    call tok_find
    pop rbx
    cmp rax, -1
    je 2f
    inc ebx
    cmp ebx, 256
    jb 1b
    pop rbx
    jmp .Lown
2:  lea rsi, [rip+e_tokbyte]
    jmp die

# bpe_piece calls this for a piece of more than MAX_SYM bytes: memory for the offsets
# (u32, one more than symbols), the ranks (u32) and the marks (a byte each) of its
# symbols, which are its bytes at first.  r13 = bytes of the piece.  Sets sym_off_p,
# sym_rank_p and sym_new_p; tok_short gives the memory back.  Stops the program when the
# piece has 2^32 bytes or more (the offsets would not hold them) or the kernel refuses
# the memory.  Clobbers rax, rcx, rdx, rsi, rdi, r8-r11.
tok_long:
    mov rax, r13
    shr rax, 32
    jnz 1f
    lea rdi, [r13+r13*8+16]         # 4 (n + 1) + 4 n + n + 1 = 9 n + 5 bytes, and room
    mov [rip+sym_len], rdi
    call alloc
    mov [rip+sym_map], rax
    mov [rip+sym_off_p], rax
    lea rax, [rax+r13*4+4]
    mov [rip+sym_rank_p], rax
    lea rax, [rax+r13*4]
    mov [rip+sym_new_p], rax
    ret
1:  lea rsi, [rip+e_toklong]
    jmp die

# bpe_piece calls this when the symbols of a piece have become ids: after a long piece
# the memory of tok_long goes back to the system and the tables are those of tok.s
# again; after any other piece nothing happens.  Clobbers rax, rcx, rsi, rdi, r11.
tok_short:
    mov rdi, [rip+sym_map]
    test rdi, rdi
    jz 1f
    mov rsi, [rip+sym_len]
    mov eax, SYS_munmap
    syscall
    mov qword ptr [rip+sym_map], 0
    jmp .Lown
1:  ret

# The tables of tok.s are the tables of bpe_piece.  Clobbers rax.
.Lown:
    lea rax, [rip+sym_off]
    mov [rip+sym_off_p], rax
    lea rax, [rip+sym_rank]
    mov [rip+sym_rank_p], rax
    lea rax, [rip+sym_new]
    mov [rip+sym_new_p], rax
    ret
