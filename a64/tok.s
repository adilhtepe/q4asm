# Tokenizer: byte-level BPE with the vocabulary and merge list of the model file, and the
# pre-tokenizer of the model ("qwen4" in llama.cpp: the qwen35 expression, whole words that
# are tokens are taken as they are).  Tokens are kept as raw bytes: the GPT-2 byte-to-
# character encoding of the file is undone when the tables are built.
# AArch64; follows src/tok.s.  The table of character classes is the one of src/
# (src/unitab.inc: data only).
.include "defs.inc"
.include "unitab.inc"

.equ CL_L, 1
.equ CL_M, 2
.equ CL_N, 4
.equ CL_SP, 8
.equ CL_NL, 16
.equ CL_END, 128
.equ HBITS, 20
.equ HMASK, (1 << HBITS) - 1
.equ MAX_SYM, 65536
.equ FNV_BASIS, 0xcbf29ce484222325  // 14695981039346656037

.section .rodata
k_tokens:   .asciz "tokenizer.ggml.tokens"
k_merges:   .asciz "tokenizer.ggml.merges"
e_tokmeta:  .asciz "q4asm: the model file has no usable tokenizer.ggml.tokens / merges\n"
e_toklim:   .asciz "q4asm: the tokenizer of the model file is larger than the tables of this engine\n"
e_tokn0:    .asciz "q4asm: tokenizer.ggml.tokens of the model file is empty\n"
e_mrgn0:    .asciz "q4asm: tokenizer.ggml.merges of the model file is empty\n"
e_tokbyte:  .asciz "q4asm: the vocabulary of the model file has no token for one of the 256 bytes\n"
e_toklong:  .asciz "q4asm: a piece of text without a break has 4 GiB or more\n"

.bss
.balign 64
.globl tok_n
.lcomm tok_n, 8                     // vocabulary size
.lcomm tok_tab, 8                   // per token: pointer (8), length (8)
.lcomm mrg_tab, 8                   // per merge: pointer to left + right bytes (8), lengths (4, 4)
.lcomm voc_map, 8                   // hash of token bytes -> id + 1 (u32 slots)
.lcomm mrg_map, 8                   // hash of (left, right) -> rank + 1 (u32 slots)
.lcomm sym_off, (MAX_SYM+1)*4       // BPE: start offset of every symbol, then the end
.lcomm sym_rank, MAX_SYM*4          // BPE: rank of the pair (i, i + 1), -1 = no merge
.lcomm sym_new, MAX_SYM+1           // BPE: the symbol was made by the pass that just ran
.lcomm sym_off_p, 8                 // the tables bpe_piece works in: the three above, or
.lcomm sym_rank_p, 8                // for a piece of more than MAX_SYM bytes the memory
.lcomm sym_new_p, 8                 // of tok_long
.lcomm sym_map, 8                   // the memory of tok_long, 0 = none
.lcomm sym_len, 8                   // its bytes

.text
.globl find_kv, tok_init, tok_find, tok_piece, tok_encode

# rsi = zero-terminated key -> rax = metadata entry, or 0.  Clobbers rcx, rdx, rdi, r8, t0, t1.
find_kv:
    mov rdx, #0
1:  ldrb t0w, [rsi, rdx]
    cbz t0w, 2f
    add rdx, rdx, #1
    b 1b
2:  LA rax, kvs
    LA t0, n_kvs
    ldr r8, [t0]
3:  cbz r8, 6f
    ldr t0, [rax, #K_KLEN]
    cmp rdx, t0
    b.ne 5f
    ldr rdi, [rax, #K_KEY]
    mov rcx, #0
4:  cmp rcx, rdx
    b.eq 7f
    ldrb t0w, [rsi, rcx]
    ldrb t1w, [rdi, rcx]
    cmp t0w, t1w
    b.ne 5f
    add rcx, rcx, #1
    b 4b
5:  add rax, rax, #(1 << K_SHIFT)
    sub r8, r8, #1
    b 3b
6:  mov rax, #0
7:  ret

# FNV-1a over rdx bytes at rsi, continuing from rax.  Returns rax.  Clobbers rcx, r8, r9.
fnv:
    mov r9, #0x1b3                  // 1099511628211
    movk r9, #0x100, lsl #32
    mov rcx, #0
1:  cmp rcx, rdx
    b.hs 2f
    ldrb r8d, [rsi, rcx]
    eor rax, rax, r8
    mul rax, rax, r9
    add rcx, rcx, #1
    b 1b
2:  ret

# Undo the byte-to-character encoding of a vocabulary string: code points below 256 are
# the byte itself, 256 .. 323 are the bytes 0-32, 127-160 and 173; anything else is copied
# as it is.  rsi = source, rdx = length, rdi = destination -> rdi = end of the result.
# Clobbers rax, rcx, rdx, rsi, r8.
unmap:
    add rdx, rdx, rsi
1:  cmp rsi, rdx
    b.hs 9f
    ldrb eax, [rsi]
    cmp eax, #0xc2
    b.lo 7f
    cmp eax, #0xc5
    b.hi 7f                         // only two-byte sequences can encode 128 .. 323
    add r8, rsi, #1
    cmp r8, rdx
    b.hs 7f
    ldrb ecx, [rsi, #1]
    and r8d, ecx, #0xc0
    cmp r8d, #0x80
    b.ne 7f
    and eax, eax, #0x1f
    and ecx, ecx, #0x3f
    orr eax, ecx, eax, lsl #6       // code point 128 .. 383
    cmp eax, #323
    b.hi 7f
    cmp eax, #256
    b.lo 6f
    sub eax, eax, #256
    cmp eax, #33
    b.lo 6f
    add eax, eax, #127-33
    cmp eax, #160
    b.ls 6f
    mov eax, #173
6:  strb eax, [rdi], #1
    add rsi, rsi, #2
    b 1b
7:  ldrb eax, [rsi], #1
    strb eax, [rdi], #1
    b 1b
9:  ret

# Build the tables from the metadata of the loaded model.  Call once.  Stops the program
# when the file has no usable tokens or merges, an empty array of them, more than the
# tables hold, or no token for one of the 256 bytes (tok_ready).
# Clobbers all caller-saved registers.
# The frame: 0 the end of the byte pool, 8 and 16 what src/ pushes while it reads a merge.
tok_init:
    sub sp, sp, #96
    stp x30, rbx, [sp, #32]
    stp rbp, r12, [sp, #48]
    stp r13, r14, [sp, #64]
    str r15, [sp, #80]
    LA rsi, k_tokens
    bl find_kv
    cbz rax, .Lmeta
    ldr t0, [rax, #K_TYPE]
    cmp t0, #9
    b.ne .Lmeta
    ldr r12, [rax, #K_VAL]          // element type (u32), count (u64), strings
    ldr t0w, [r12]
    cmp t0w, #8
    b.ne .Lmeta
    ldur r13, [r12, #4]
    cbz r13, .Ltok_none             // no token
    mov t0, #1 << (HBITS - 1)       // the hash tables stay at most half full
    cmp r13, t0
    b.hi .Ltoklim
    LA t0, tok_n
    str r13, [t0]
    add r12, r12, #12
    lsl rdi, r13, #4
    bl alloc
    LA t0, tok_tab
    str rax, [t0]
    mov rdi, #4 << HBITS
    bl alloc
    LA t0, voc_map
    str rax, [t0]
    mov rdi, #4 << HBITS
    bl alloc
    LA t0, mrg_map
    str rax, [t0]
    mov rdi, #64 << 20              // raw bytes of all tokens and merges
    bl alloc
    mov r14, rax                    // write cursor in the byte pool
    mov t0, #64 << 20
    add rax, rax, t0
    str rax, [sp]                   // the end of the byte pool
    mov rbx, #0
1:  cmp rbx, r13
    b.hs 2f
    ldr rdx, [r12]
    add rax, r14, rdx               // a string is never longer once unmapped
    ldr t0, [sp]
    cmp rax, t0
    b.hi .Ltoklim
    add rsi, r12, #8
    add r12, r12, rdx
    add r12, r12, #8
    mov rdi, r14
    bl unmap
    LA t0, tok_tab
    ldr t0, [t0]
    add rax, t0, rbx, lsl #4
    str r14, [rax]
    sub rcx, rdi, r14
    str rcx, [rax, #8]
    mov rsi, r14                    // insert unless the same bytes are a token already
    mov rdx, rcx
    mov r14, rdi
    mov r15, rsi
    mov rbp, rdx
    bl tok_find
    cmn rax, #1
    b.ne 5f
    ldr rax, =FNV_BASIS
    mov rsi, r15
    mov rdx, rbp
    bl fnv
    and eax, eax, #HMASK
    LA t0, voc_map
    ldr rcx, [t0]
3:  ldr t0w, [rcx, rax, lsl #2]
    cbz t0w, 4f
    add eax, eax, #1
    and eax, eax, #HMASK
    b 3b
4:  add edx, ebx, #1
    str edx, [rcx, rax, lsl #2]
5:  add rbx, rbx, #1
    b 1b
2:  LA rsi, k_merges
    bl find_kv
    cbz rax, .Lmeta
    ldr t0, [rax, #K_TYPE]
    cmp t0, #9
    b.ne .Lmeta
    ldr r12, [rax, #K_VAL]
    ldr t0w, [r12]
    cmp t0w, #8
    b.ne .Lmeta
    ldur r13, [r12, #4]             // number of merges
    cbz r13, .Lmrg_none             // no merge
    mov t0, #1 << (HBITS - 1)
    cmp r13, t0
    b.hi .Ltoklim
    add r12, r12, #12
    lsl rdi, r13, #4
    bl alloc
    LA t0, mrg_tab
    str rax, [t0]
    mov rbx, #0
6:  cmp rbx, r13
    b.hs 9f
    ldr rdx, [r12]                  // "left right"
    add rax, r14, rdx
    ldr t0, [sp]
    cmp rax, t0
    b.hi .Ltoklim
    add rsi, r12, #8
    add r12, r12, rdx
    add r12, r12, #8
    mov rcx, #0
7:  cmp rcx, rdx
    b.hs 8f                         // no space: not a merge, skipped
    ldrb t0w, [rsi, rcx]
    cmp t0w, #' '
    b.eq 10f
    add rcx, rcx, #1
    b 7b
10: mov rbp, rsi                    // left = rcx bytes, right follows the space
    sub r15, rdx, rcx
    sub r15, r15, #1                // length of right
    add rax, rsi, rcx
    add rax, rax, #1
    str rax, [sp, #8]
    mov rdx, rcx
    mov rdi, r14
    bl unmap
    sub rcx, rdi, r14               // raw length of left
    ldr rsi, [sp, #8]
    str rcx, [sp, #16]
    mov rdx, r15
    bl unmap
    ldr rcx, [sp, #16]
    sub r8, rdi, r14
    sub r8, r8, rcx                 // raw length of right
    LA t0, mrg_tab
    ldr t0, [t0]
    add rax, t0, rbx, lsl #4
    str r14, [rax]
    str ecx, [rax, #8]
    str r8d, [rax, #12]
    mov rsi, r14
    mov rdx, rcx
    mov r14, rdi
    add rdi, rsi, rcx
    mov rcx, r8
    bl mrg_hash
    LA t0, mrg_map
    ldr rcx, [t0]
11: ldr t0w, [rcx, rax, lsl #2]
    cbz t0w, 12f
    add eax, eax, #1
    and eax, eax, #HMASK
    b 11b
12: add edx, ebx, #1
    str edx, [rcx, rax, lsl #2]
8:  add rbx, rbx, #1
    b 6b
9:  bl tok_ready                    // every byte is a token; the tables of bpe_piece
    ldr r15, [sp, #80]
    ldp r13, r14, [sp, #64]
    ldp rbp, r12, [sp, #48]
    ldp x30, rbx, [sp, #32]
    add sp, sp, #96
    ret
.Lmeta:
    LA rsi, e_tokmeta
    b die
.Ltoklim:
    LA rsi, e_toklim
    b die
.Ltok_none:
    LA rsi, e_tokn0
    b die
.Lmrg_none:
    LA rsi, e_mrgn0
    b die
.ltorg

# The routines from here to mrg_hash are those of src/ztok.s (there in a file of their
# own, for the place of the code).

# The end of tok_init.  Each of the 256 bytes must be a token: bpe_piece writes a symbol
# that is no token as its bytes, and a byte without a token would be lost without a word.
# Then the tables of bpe_piece are those of this file.  No input, no output; stops the
# program when a byte has no token.  Clobbers rax, rcx, rdx, rsi, rdi, r8-r11, t0-t2.
# The frame: 16 the byte as a text of length 1.
tok_ready:
    sub sp, sp, #32
    stp x30, rbx, [sp]
    mov rbx, #0
1:  strb ebx, [sp, #16]
    add rsi, sp, #16
    mov rdx, #1
    bl tok_find
    cmn rax, #1
    b.eq 2f
    add ebx, ebx, #1
    cmp ebx, #256
    b.lo 1b
    ldp x30, rbx, [sp]
    add sp, sp, #32
    b .Lown
2:  LA rsi, e_tokbyte
    b die

# bpe_piece calls this for a piece of more than MAX_SYM bytes: memory for the offsets
# (u32, one more than symbols), the ranks (u32) and the marks (a byte each) of its
# symbols, which are its bytes at first.  r13 = bytes of the piece.  Sets sym_off_p,
# sym_rank_p and sym_new_p; tok_short gives the memory back.  Stops the program when the
# piece has 2^32 bytes or more (the offsets would not hold them) or the kernel refuses
# the memory.  Clobbers rax, rdx, rsi, rdi, r8-r10, t0, t6.
tok_long:
    PUSH x30
    lsr rax, r13, #32
    cbnz rax, 1f
    add rdi, r13, r13, lsl #3       // 4 (n + 1) + 4 n + n + 1 = 9 n + 5 bytes, and room
    add rdi, rdi, #16
    LA t0, sym_len
    str rdi, [t0]
    bl alloc
    LA t0, sym_map
    str rax, [t0]
    LA t0, sym_off_p
    str rax, [t0]
    add rax, rax, r13, lsl #2
    add rax, rax, #4
    LA t0, sym_rank_p
    str rax, [t0]
    add rax, rax, r13, lsl #2
    LA t0, sym_new_p
    str rax, [t0]
    POP x30
    ret
1:  LA rsi, e_toklong
    b die

# bpe_piece calls this when the symbols of a piece have become ids: after a long piece
# the memory of tok_long goes back to the system and the tables are those of this file
# again; after any other piece nothing happens.  Clobbers rax, rsi, rdi, t0, t6.
tok_short:
    LA t0, sym_map
    ldr rdi, [t0]
    cbz rdi, 1f
    LA t0, sym_len
    ldr rsi, [t0]
    SYSCALL SYS_munmap
    LA t0, sym_map
    str xzr, [t0]
    b .Lown
1:  ret

# The tables of this file are the tables of bpe_piece.  Clobbers rax, t0.
.Lown:
    LA rax, sym_off
    LA t0, sym_off_p
    str rax, [t0]
    LA rax, sym_rank
    LA t0, sym_rank_p
    str rax, [t0]
    LA rax, sym_new
    LA t0, sym_new_p
    str rax, [t0]
    ret

# Hash slot of a pair.  rsi = left, rdx = its length, rdi = right, rcx = its length.
# Returns eax = slot.  Clobbers rcx, rdx, rsi, r8, r9, r10, r11.
mrg_hash:
    PUSH x30
    mov r10, rdi
    mov r11, rcx
    ldr rax, =FNV_BASIS
    bl fnv
    eor rax, rax, #0x1ff            // between the halves: a value no byte has
    mov r9, #0x1b3
    movk r9, #0x100, lsl #32
    mul rax, rax, r9
    mov rsi, r10
    mov rdx, r11
    bl fnv
    and eax, eax, #HMASK
    POP x30
    ret

# Rank of the merge of two byte strings, or -1.
# rsi = left, rdx = its length, rdi = right, rcx = its length -> rax.
# Clobbers rcx, rdx, rsi, rdi, r8-r11, t0, t1.
mrg_rank:
    stp x30, rbx, [sp, #-48]!
    stp r12, r13, [sp, #16]
    stp r14, r15, [sp, #32]
    mov r12, rsi
    mov r13, rdx
    mov r14, rdi
    mov r15, rcx
    bl mrg_hash
    mov rbx, rax
1:  LA t0, mrg_map
    ldr rcx, [t0]
    ldr eax, [rcx, rbx, lsl #2]
    cbz eax, 8f
    sub eax, eax, #1
    LA t0, mrg_tab
    ldr t0, [t0]
    add rdx, t0, rax, lsl #4
    ldr t0w, [rdx, #8]
    cmp r13d, t0w
    b.ne 6f
    ldr t0w, [rdx, #12]
    cmp r15d, t0w
    b.ne 6f
    ldr rsi, [rdx]
    mov rcx, #0
2:  cmp rcx, r13
    b.hs 3f
    ldrb t0w, [rsi, rcx]
    ldrb t1w, [r12, rcx]
    cmp t0w, t1w
    b.ne 6f
    add rcx, rcx, #1
    b 2b
3:  add rsi, rsi, r13
    mov rcx, #0
4:  cmp rcx, r15
    b.hs 9f
    ldrb t0w, [rsi, rcx]
    ldrb t1w, [r14, rcx]
    cmp t0w, t1w
    b.ne 6f
    add rcx, rcx, #1
    b 4b
6:  add ebx, ebx, #1
    and ebx, ebx, #HMASK
    b 1b
8:  mov rax, #-1
9:  ldp r14, r15, [sp, #32]
    ldp r12, r13, [sp, #16]
    ldp x30, rbx, [sp], #48
    ret

# Token id of a byte string, or -1.  rsi = bytes, rdx = length -> rax.
# Clobbers rcx, rdi, r8-r11, t0-t2.
tok_find:
    PUSH x30
    mov r10, rsi
    mov r11, rdx
    ldr rax, =FNV_BASIS
    bl fnv
    and eax, eax, #HMASK
    LA t0, voc_map
    ldr rdi, [t0]
    LA t0, tok_tab
    ldr t2, [t0]
1:  ldr ecx, [rdi, rax, lsl #2]
    cbz ecx, 8f
    sub ecx, ecx, #1
    add r8, t2, rcx, lsl #4
    ldr t0, [r8, #8]
    cmp r11, t0
    b.ne 6f
    ldr r8, [r8]
    mov r9, #0
2:  cmp r9, r11
    b.hs 7f
    ldrb t0w, [r8, r9]
    ldrb t1w, [r10, r9]
    cmp t0w, t1w
    b.ne 6f
    add r9, r9, #1
    b 2b
6:  add eax, eax, #1
    and eax, eax, #HMASK
    b 1b
7:  mov rax, rcx
    b 9f
8:  mov rax, #-1
9:  mov rsi, r10
    mov rdx, r11
    POP x30
    ret
.ltorg

# Bytes of a token.  rdi = id (below tok_n) -> rax = pointer, rdx = length.
tok_piece:
    LA t0, tok_tab
    ldr t0, [t0]
    add rdi, t0, rdi, lsl #4
    ldp rax, rdx, [rdi]
    ret

# Character at r8 of a text ending at r13: eax = code point, ecx = bytes, edx = class
# (CL_END with ecx = 0 at the end).  A byte that begins no sequence, and the first byte
# of a sequence that is cut short, count as one character of no class.  A sequence of
# the right form is one character also where UTF-8 does not allow it (overlong forms,
# surrogates, values above U+10FFFF, a first byte above F7 as the first of four); its
# class is that of its value in uni_rng, which begins at U+0085, so an overlong form
# of an ASCII character has no class.
# Clobbers r10, r11, t0-t3.
cls_at:
    cmp r8, r13
    b.hs 8f
    ldrb eax, [r8]
    cmp eax, #0x80
    b.hs 1f
    LA r10, ascii_cls
    ldrb edx, [r10, rax]
    mov ecx, #1
    ret
1:  mov ecx, #2
    and r10d, eax, #0x1f
    cmp eax, #0xc0
    b.lo 7f
    cmp eax, #0xe0
    b.lo 2f
    mov ecx, #3
    and r10d, eax, #0x0f
    cmp eax, #0xf0
    b.lo 2f
    mov ecx, #4
    and r10d, eax, #0x07
2:  add r11, r8, rcx
    cmp r11, r13
    b.hi 7f
    mov edx, #1
3:  ldrb r11d, [r8, rdx]
    and eax, r11d, #0xc0
    cmp eax, #0x80
    b.ne 7f
    and r11d, r11d, #0x3f
    orr r10d, r11d, r10d, lsl #6
    add edx, edx, #1
    cmp edx, ecx
    b.lo 3b
    mov eax, r10d
    LA r10, uni_rng                 // class: binary search in the ranges
    mov edx, #0                     // lo
    mov t0w, #UNI_NRNG              // hi
4:  cmp edx, t0w
    b.hs 6f
    add t1w, edx, t0w
    lsr t1w, t1w, #1
    add t2, t1, t1, lsl #1
    add t3, r10, t2, lsl #2
    ldr t2w, [t3]
    cmp eax, t2w
    b.lo 5f
    ldr t2w, [t3, #4]
    cmp eax, t2w
    b.ls 9f
    add edx, t1w, #1
    b 4b
5:  mov t0w, t1w
    b 4b
6:  mov edx, #0
    ret
9:  ldr edx, [t3, #8]
    ret
7:  ldrb eax, [r8]
    mov ecx, #1
    mov edx, #0
    ret
8:  mov eax, #0
    mov ecx, #0
    mov edx, #CL_END
    ret

# Length in bytes of the pre-tokenizer piece that starts at r12 of a text ending at r13
# (r12 < r13).  The alternatives of the expression, in order:
#   'x contractions | [^\r\n L N]? [L M]+ | N | " "? [^ \s L M N]+ [\r\n]* |
#   \s* [\r\n]+ | \s+ (?!\S) | \s+
# Returns rax.  Clobbers rcx, rdx, r8-r11, t0-t4.
pretok_len:
    stp x30, rbx, [sp, #-32]!
    stp r14, r15, [sp, #16]
    mov r8, r12
    bl cls_at
    mov ebx, eax                    // first character
    mov r15d, ecx
    mov r14d, edx
    cmp ebx, #39
    b.ne .Lalt2
    add r8, r12, #1
    cmp r8, r13
    b.hs .Lalt2
    ldrb eax, [r8]
    orr eax, eax, #0x20
    cmp eax, #'s'
    b.eq .Lret2
    cmp eax, #'t'
    b.eq .Lret2
    cmp eax, #'m'
    b.eq .Lret2
    cmp eax, #'d'
    b.eq .Lret2
    add r8, r12, #2
    cmp r8, r13
    b.hs .Lalt2
    ldrb ecx, [r8]
    orr ecx, ecx, #0x20
    cmp eax, #'r'
    b.ne 1f
    cmp ecx, #'e'
    b.eq .Lret3
1:  cmp eax, #'v'
    b.ne 2f
    cmp ecx, #'e'
    b.eq .Lret3
2:  cmp eax, #'l'
    b.ne .Lalt2
    cmp ecx, #'l'
    b.eq .Lret3
.Lalt2:
    mov t0w, #CL_L | CL_N | CL_NL
    tst r14d, t0w
    b.ne 3f
    add r8, r12, r15                // one other character, then letters / marks
    bl cls_at
    tst edx, #CL_L | CL_M
    b.ne .Lrun_lm
3:  tst r14d, #CL_L | CL_M
    b.eq .Lalt3
    mov r8, r12
.Lrun_lm:
4:  bl cls_at
    tst edx, #CL_L | CL_M
    b.eq .Lret_r8
    add r8, r8, rcx
    b 4b
.Lalt3:
    tst r14d, #CL_N
    b.eq .Lalt4
    mov eax, r15d
    b .Lret
.Lalt4:
    mov r8, r12
    mov t4w, #CL_L | CL_M | CL_N | CL_SP | CL_END
    cmp ebx, #' '
    b.ne 5f
    add r8, r8, #1
5:  bl cls_at
    tst edx, t4w
    b.ne .Lalt5
6:  add r8, r8, rcx
    bl cls_at
    tst edx, t4w
    b.eq 6b
7:  tst edx, #CL_NL
    b.eq .Lret_r8
    add r8, r8, rcx
    bl cls_at
    b 7b
.Lalt5:
    tst r14d, #CL_SP
    b.eq .Lsingle
    mov r8, r12
    mov r14, #0                     // end of the last CR / LF of the run
    mov rbx, #0                     // start of the last character of the run
8:  bl cls_at
    tst edx, #CL_SP
    b.eq 9f
    mov rbx, r8
    add r8, r8, rcx
    tst edx, #CL_NL
    b.eq 8b
    mov r14, r8
    b 8b
9:  cbz r14, 10f
    sub rax, r14, r12
    b .Lret
10: cmp r8, r13                     // \s+ (?!\S): all of it at the end of the text,
    b.hs .Lret_r8
    cmp rbx, r12                    // else all but the last whitespace character
    b.eq .Lret_r8                   // a single one: \s+
    sub rax, rbx, r12
    b .Lret
.Lsingle:
    mov eax, r15d
    b .Lret
.Lret2:
    mov rax, #2
    b .Lret
.Lret3:
    mov rax, #3
    b .Lret
.Lret_r8:
    sub rax, r8, r12
.Lret:
    ldp r14, r15, [sp, #16]
    ldp x30, rbx, [sp], #32
    ret

# Tokens of one pre-tokenizer piece.  rsi = bytes, rdx = length (> 0); the ids are
# appended at [r14] (u32), r14 advances, r15 = room left (ids).  A piece that is a token
# is taken whole; else byte-level BPE: merge the pair of lowest rank, leftmost first.
# A piece of any length is merged as one: a piece longer than MAX_SYM bytes gets tables
# of its own for the time (tok_long, tok_short; one of 2^32 bytes or more stops the
# program).  Returns rax = the length of the piece.
# Clobbers all caller-saved registers.  The frame: 40 a byte offset while its token is
# looked up.
bpe_piece:
    sub sp, sp, #48
    stp x30, rbx, [sp]
    stp rbp, r12, [sp, #16]
    str r13, [sp, #32]
    mov r12, rsi
    mov r13, rdx
    bl tok_find
    cmn rax, #1
    b.ne .Lemit1
    mov t0, #MAX_SYM
    cmp r13, t0
    b.ls 1f
    bl tok_long                     // more symbols than the tables of this file hold
1:  LA rdi, sym_off_p
    ldr rdi, [rdi]
    mov rcx, #0
2:  str ecx, [rdi, rcx, lsl #2]     // one symbol per byte
    add rcx, rcx, #1
    cmp rcx, r13
    b.ls 2b
    mov rbp, r13                    // symbols
    mov rbx, #0
3:  add rax, rbx, #1                // ranks of all pairs
    cmp rax, rbp
    b.hs 4f
    bl .Lpair_rank
    LA rdi, sym_rank_p
    ldr rdi, [rdi]
    str eax, [rdi, rbx, lsl #2]
    add rbx, rbx, #1
    b 3b
4:  LA rdi, sym_rank_p              // the lowest rank among the pairs
    ldr rdi, [rdi]
    mov eax, #-1
    mov rcx, #0
    cmp rbp, #32
    b.lo 5f
    movi v0.16b, #0xff
.Lmin8:
    add t0, rdi, rcx, lsl #2
    ldp q1, q2, [t0]
    umin v0.4s, v0.4s, v1.4s
    umin v0.4s, v0.4s, v2.4s
    add rcx, rcx, #8
    add r8, rcx, #8
    cmp r8, rbp                     // the last symbol has no rank
    b.lo .Lmin8
    uminv s0, v0.4s
    fmov eax, s0
5:  add r8, rcx, #1
    cmp r8, rbp
    b.hs 6f
    ldr r8d, [rdi, rcx, lsl #2]
    cmp r8d, eax
    csel eax, r8d, eax, lo
    add rcx, rcx, #1
    b 5b
6:  cmn eax, #1
    b.eq 9f
    // Merge every pair of that rank in one pass from the left.  A merge only creates
    // pairs of higher ranks (a merge is learned after its parts), so this gives what
    // merging the leftmost pair of the lowest rank again and again gives, in one pass per
    // rank instead of one per merge.  rcx = symbol read, rbx = symbol written.
    LA rdi, sym_off_p
    ldr rdi, [rdi]
    LA rsi, sym_rank_p
    ldr rsi, [rsi]
    LA r9, sym_new_p
    ldr r9, [r9]
    mov rcx, #0
    mov rbx, #0
    mov r10, #0
    cmp rbp, #32
    b.lo .Lscalar
    sub r10, rbp, #8                // rcx below this has eight valid pairs
    dup v0.4s, eax
7:  cmp rcx, r10
    b.hs .Lscalar
    add t0, rsi, rcx, lsl #2
    ldp q1, q2, [t0]
    cmeq v3.4s, v0.4s, v1.4s
    cmeq v4.4s, v0.4s, v2.4s
    orr v3.16b, v3.16b, v4.16b
    umaxv s3, v3.4s
    fmov t1w, s3
    cbnz t1w, .Lone
    // Before the first merge, offsets and ranks are already in place.
    cmp rcx, rbx
    b.eq .Lclear8
    add t1, rdi, rcx, lsl #2
    ldp q3, q4, [t1]
    add t1, rsi, rbx, lsl #2
    stp q1, q2, [t1]
    add t1, rdi, rbx, lsl #2
    stp q3, q4, [t1]
.Lclear8:
    str xzr, [r9, rbx]
    add rcx, rcx, #8
    add rbx, rbx, #8
    b 7b
.Lscalar:
    cmp rcx, rbp
    b.hs 8f
.Lone:
    ldr edx, [rdi, rcx, lsl #2]
    str edx, [rdi, rbx, lsl #2]
    add r8, rcx, #1
    cmp r8, rbp
    b.hs 71f                        // the last symbol has no pair
    ldr t0w, [rsi, rcx, lsl #2]
    cmp t0w, eax
    b.ne 71f
    mov t0w, #1
    strb t0w, [r9, rbx]             // takes in its right neighbour
    add rcx, rcx, #2
    add rbx, rbx, #1
    b 7b
71: ldr edx, [rsi, rcx, lsl #2]
    str edx, [rsi, rbx, lsl #2]
    strb wzr, [r9, rbx]
    add rcx, rcx, #1
    add rbx, rbx, #1
    b 7b
8:  ldr edx, [rdi, rbp, lsl #2]     // the end offset moves along
    str edx, [rdi, rbx, lsl #2]
    mov rbp, rbx
    mov rbx, #0                     // new ranks for the pairs with a merged symbol
81: add rax, rbx, #1
    cmp rax, rbp
    b.hs 4b
    LA r9, sym_new_p
    ldr r9, [r9]
    add rax, rbx, #8
    cmp rax, rbp
    b.hi .Lcheck_pair
    ldr t0, [r9, rbx]
    cbnz t0, .Lcheck_pair
    add rbx, rbx, #7                // eight unchanged symbols cover seven pairs
    b 81b
.Lcheck_pair:
    add t1, r9, rbx
    ldrb t0w, [t1]
    ldrb t1w, [t1, #1]
    orr t0w, t0w, t1w
    cbz t0w, 82f
    bl .Lpair_rank
    LA rdi, sym_rank_p
    ldr rdi, [rdi]
    str eax, [rdi, rbx, lsl #2]
82: add rbx, rbx, #1
    b 81b
9:  mov rbx, #0                     // symbols -> ids
11: cmp rbx, rbp
    b.hs 15f
    LA rdi, sym_off_p
    ldr rdi, [rdi]
    add t0, rdi, rbx, lsl #2
    ldp eax, edx, [t0]
    sub edx, edx, eax
    add rsi, r12, rax
    bl tok_find
    cmn rax, #1
    b.eq 12f
    bl .Lput
    b 14f
12: LA rdi, sym_off_p               // not a token: its bytes one by one (each is a token)
    ldr rdi, [rdi]
    ldr ecx, [rdi, rbx, lsl #2]
13: add rsi, r12, rcx
    mov rdx, #1
    str rcx, [sp, #40]
    bl tok_find
    bl .Lput
    ldr rcx, [sp, #40]
    add ecx, ecx, #1
    LA rdi, sym_off_p
    ldr rdi, [rdi]
    add t0, rdi, rbx, lsl #2
    ldr t0w, [t0, #4]
    cmp ecx, t0w
    b.lo 13b
14: add rbx, rbx, #1
    b 11b
15: bl tok_short                    // after a long piece: the tables of this file again
    mov rax, r13                    // the length of the piece
    b 17f
.Lemit1:
    bl .Lput
    mov rax, r13
17: ldr r13, [sp, #32]
    ldp rbp, r12, [sp, #16]
    ldp x30, rbx, [sp]
    add sp, sp, #48
    ret
.Lput:                              // append eax when there is room (and it is a token: always, since tok_ready)
    cmn rax, #1
    b.eq 16f
    cbz r15, 16f
    str eax, [r14], #4
    sub r15, r15, #1
16: ret
.Lpair_rank:                        // eax = rank of the pair (rbx, rbx + 1)
    LA rdi, sym_off_p
    ldr rdi, [rdi]
    add t0, rdi, rbx, lsl #2
    ldp eax, edx, [t0]
    ldr ecx, [t0, #8]
    add rsi, r12, rax
    add rdi, r12, rdx
    sub ecx, ecx, edx
    sub edx, edx, eax
    b mrg_rank

# Encode plain text (no special tokens are recognized in it).
# rsi = text, rdx = length, rdi = destination (u32 ids), rcx = room (ids).
# Returns rax = number of ids written.  Clobbers all caller-saved registers.
tok_encode:
    sub sp, sp, #48
    stp x30, rbx, [sp]
    stp r12, r13, [sp, #16]
    stp r14, r15, [sp, #32]
    mov r12, rsi
    add r13, rsi, rdx
    mov r14, rdi
    mov r15, rcx
    mov rbx, rdi
1:  cmp r12, r13
    b.hs 3f
    cbz r15, 3f                     // no room left: the caller sees a full buffer
    bl pretok_len
    mov rsi, r12
    mov rdx, rax
    bl bpe_piece                    // returns the length of the piece
    add r12, r12, rax
    b 1b
3:  sub rax, r14, rbx
    lsr rax, rax, #2
    ldp r14, r15, [sp, #32]
    ldp r12, r13, [sp, #16]
    ldp x30, rbx, [sp]
    add sp, sp, #48
    ret
