# Tokenizer: byte-level BPE with the vocabulary and merge list of the model file, and the
# pre-tokenizer of the model ("qwen4" in llama.cpp: the qwen35 expression, whole words that
# are tokens are taken as they are).  Tokens are kept as raw bytes: the GPT-2 byte-to-
# character encoding of the file is undone when the tables are built.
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

.section .rodata
k_tokens:   .asciz "tokenizer.ggml.tokens"
k_merges:   .asciz "tokenizer.ggml.merges"
e_tokmeta:  .asciz "q4asm: the model file has no usable tokenizer.ggml.tokens / merges\n"

.bss
.balign 64
.globl tok_n
.lcomm tok_n, 8                     # vocabulary size
.lcomm tok_tab, 8                   # per token: pointer (8), length (8)
.lcomm mrg_tab, 8                   # per merge: pointer to left + right bytes (8), lengths (4, 4)
.lcomm voc_map, 8                   # hash of token bytes -> id + 1 (u32 slots)
.lcomm mrg_map, 8                   # hash of (left, right) -> rank + 1 (u32 slots)
# The tables of BPE for a piece of up to MAX_SYM bytes.  bpe_piece reaches them, and
# those of a longer piece, through sym_off_p, sym_rank_p and sym_new_p (ztok.s).
.globl sym_off, sym_rank, sym_new
.lcomm sym_off, (MAX_SYM+1)*4       # BPE: start offset of every symbol, then the end
.lcomm sym_rank, MAX_SYM*4          # BPE: rank of the pair (i, i + 1), -1 = no merge
.lcomm sym_new, MAX_SYM+1           # BPE: the symbol was made by the pass that just ran

.text
.globl find_kv, tok_init, tok_find, tok_piece, tok_encode

# rsi = zero-terminated key -> rax = metadata entry, or 0.  Clobbers rcx, rdx, rdi, r8, r9.
find_kv:
    xor edx, edx
1:  cmp byte ptr [rsi+rdx], 0
    je 2f
    inc rdx
    jmp 1b
2:  lea rax, [rip+kvs]
    mov r8, [rip+n_kvs]
3:  test r8, r8
    jz 6f
    cmp rdx, [rax+K_KLEN]
    jne 5f
    mov rdi, [rax+K_KEY]
    xor ecx, ecx
4:  cmp rcx, rdx
    je 7f
    mov r9b, [rsi+rcx]
    cmp r9b, [rdi+rcx]
    jne 5f
    inc rcx
    jmp 4b
5:  add rax, 1 << K_SHIFT
    dec r8
    jmp 3b
6:  xor eax, eax
7:  ret

# FNV-1a over rdx bytes at rsi, continuing from rax.  Returns rax.  Clobbers rcx, r8, r9.
fnv:
    mov r9, 1099511628211
    xor ecx, ecx
1:  cmp rcx, rdx
    jae 2f
    movzx r8d, byte ptr [rsi+rcx]
    xor rax, r8
    imul rax, r9
    inc rcx
    jmp 1b
2:  ret

# Undo the byte-to-character encoding of a vocabulary string: code points below 256 are
# the byte itself, 256 .. 323 are the bytes 0-32, 127-160 and 173; anything else is copied
# as it is.  rsi = source, rdx = length, rdi = destination -> rdi = end of the result.
# Clobbers rax, rcx, rdx, rsi, r8.
unmap:
    add rdx, rsi
1:  cmp rsi, rdx
    jae 9f
    movzx eax, byte ptr [rsi]
    cmp al, 0xc2
    jb 7f
    cmp al, 0xc5
    ja 7f                           # only two-byte sequences can encode 128 .. 323
    lea r8, [rsi+1]
    cmp r8, rdx
    jae 7f
    movzx ecx, byte ptr [rsi+1]
    mov r8d, ecx
    and r8d, 0xc0
    cmp r8d, 0x80
    jne 7f
    and eax, 0x1f
    shl eax, 6
    and ecx, 0x3f
    or eax, ecx                     # code point 128 .. 383
    cmp eax, 323
    ja 7f
    cmp eax, 256
    jb 6f
    sub eax, 256
    cmp eax, 33
    jb 6f
    add eax, 127-33
    cmp eax, 160
    jbe 6f
    mov eax, 173
6:  mov [rdi], al
    inc rdi
    add rsi, 2
    jmp 1b
7:  movzx eax, byte ptr [rsi]
    mov [rdi], al
    inc rdi
    inc rsi
    jmp 1b
9:  ret

# Build the tables from the metadata of the loaded model.  Call once.  Stops the program
# when the file has no usable tokens or merges, an empty array of them, more than the
# tables hold, or no token for one of the 256 bytes (tok_ready in ztok.s).
# Clobbers all caller-saved registers.
tok_init:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    lea rsi, [rip+k_tokens]
    call find_kv
    test rax, rax
    jz .Lmeta
    cmp qword ptr [rax+K_TYPE], 9
    jne .Lmeta
    mov r12, [rax+K_VAL]            # element type (u32), count (u64), strings
    cmp dword ptr [r12], 8
    jne .Lmeta
    mov r13, [r12+4]
    test r13, r13
    jz tok_none                     # no token: the message (ztok.s)
    cmp r13, 1 << (HBITS - 1)       # the hash tables stay at most half full
    ja .Ltoklim
    mov [rip+tok_n], r13
    add r12, 12
    mov rdi, r13
    shl rdi, 4
    call alloc
    mov [rip+tok_tab], rax
    mov edi, 4 << HBITS
    call alloc
    mov [rip+voc_map], rax
    mov edi, 4 << HBITS
    call alloc
    mov [rip+mrg_map], rax
    mov rdi, 64 << 20               # raw bytes of all tokens and merges
    call alloc
    mov r14, rax                    # write cursor in the byte pool
    add rax, 64 << 20
    sub rsp, 16
    mov [rsp], rax                  # [rsp] = end of the byte pool
    xor ebx, ebx
1:  cmp rbx, r13
    jae 2f
    mov rdx, [r12]
    lea rax, [r14+rdx]              # a string is never longer once unmapped
    cmp rax, [rsp]
    ja .Ltoklim
    lea rsi, [r12+8]
    lea r12, [r12+rdx+8]
    mov rdi, r14
    call unmap
    mov rax, rbx
    shl rax, 4
    add rax, [rip+tok_tab]
    mov [rax], r14
    mov rcx, rdi
    sub rcx, r14
    mov [rax+8], rcx
    mov rsi, r14                    # insert unless the same bytes are a token already
    mov rdx, rcx
    mov r14, rdi
    mov r15, rsi
    mov rbp, rdx
    call tok_find
    cmp rax, -1
    jne 5f
    mov rax, 14695981039346656037
    mov rsi, r15
    mov rdx, rbp
    call fnv
    and eax, HMASK
    mov rcx, [rip+voc_map]
3:  cmp dword ptr [rcx+rax*4], 0
    je 4f
    inc eax
    and eax, HMASK
    jmp 3b
4:  lea edx, [rbx+1]
    mov [rcx+rax*4], edx
5:  inc rbx
    jmp 1b
2:  lea rsi, [rip+k_merges]
    call find_kv
    test rax, rax
    jz .Lmeta
    cmp qword ptr [rax+K_TYPE], 9
    jne .Lmeta
    mov r12, [rax+K_VAL]
    cmp dword ptr [r12], 8
    jne .Lmeta
    mov r13, [r12+4]                # number of merges
    test r13, r13
    jz mrg_none                     # no merge: the message (ztok.s)
    cmp r13, 1 << (HBITS - 1)
    ja .Ltoklim
    add r12, 12
    mov rdi, r13
    shl rdi, 4
    call alloc
    mov [rip+mrg_tab], rax
    xor ebx, ebx
6:  cmp rbx, r13
    jae 9f
    mov rdx, [r12]                  # "left right"
    lea rax, [r14+rdx]
    cmp rax, [rsp]
    ja .Ltoklim
    lea rsi, [r12+8]
    lea r12, [r12+rdx+8]
    xor ecx, ecx
7:  cmp rcx, rdx
    jae 8f                          # no space: not a merge, skipped
    cmp byte ptr [rsi+rcx], ' '
    je 10f
    inc rcx
    jmp 7b
10: mov rbp, rsi                    # left = rcx bytes, right follows the space
    mov r15, rdx
    sub r15, rcx
    dec r15                         # length of right
    lea rax, [rsi+rcx+1]
    push rax
    mov rdx, rcx
    mov rdi, r14
    call unmap
    mov rcx, rdi
    sub rcx, r14                    # raw length of left
    pop rsi
    push rcx
    mov rdx, r15
    call unmap
    pop rcx
    mov r8, rdi
    sub r8, r14
    sub r8, rcx                     # raw length of right
    mov rax, rbx
    shl rax, 4
    add rax, [rip+mrg_tab]
    mov [rax], r14
    mov [rax+8], ecx
    mov [rax+12], r8d
    mov rsi, r14
    mov rdx, rcx
    mov r14, rdi
    lea rdi, [rsi+rcx]
    mov rcx, r8
    call mrg_hash
    mov rcx, [rip+mrg_map]
11: cmp dword ptr [rcx+rax*4], 0
    je 12f
    inc eax
    and eax, HMASK
    jmp 11b
12: lea edx, [rbx+1]
    mov [rcx+rax*4], edx
8:  inc rbx
    jmp 6b
9:  call tok_ready                  # every byte is a token; the tables of bpe_piece (ztok.s)
    add rsp, 16
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.Lmeta:
    lea rsi, [rip+e_tokmeta]
    jmp die
.Ltoklim:
    lea rsi, [rip+e_toklim]
    jmp die
e_toklim:   .asciz "q4asm: the tokenizer of the model file is larger than the tables of this engine\n"
.skip 68, 0xcc                       # keeps the code after it where it was measured (91 bytes, less the 23 tok_init gained)

# Hash slot of a pair.  rsi = left, rdx = its length, rdi = right, rcx = its length.
# Returns eax = slot.  Clobbers rcx, rdx, rsi, r8, r9, r10, r11.
mrg_hash:
    mov r10, rdi
    mov r11, rcx
    mov rax, 14695981039346656037
    call fnv
    xor rax, 0x1ff                  # between the halves: a value no byte has
    mov r9, 1099511628211
    imul rax, r9
    mov rsi, r10
    mov rdx, r11
    call fnv
    and eax, HMASK
    ret

# Rank of the merge of two byte strings, or -1.
# rsi = left, rdx = its length, rdi = right, rcx = its length -> rax.
# Clobbers rcx, rdx, rsi, rdi, r8-r11.
mrg_rank:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rsi
    mov r13, rdx
    mov r14, rdi
    mov r15, rcx
    call mrg_hash
    mov rbx, rax
1:  mov rcx, [rip+mrg_map]
    mov eax, [rcx+rbx*4]
    test eax, eax
    jz 8f
    dec eax
    mov rdx, rax
    shl rdx, 4
    add rdx, [rip+mrg_tab]
    cmp r13d, [rdx+8]
    jne 6f
    cmp r15d, [rdx+12]
    jne 6f
    mov rsi, [rdx]
    xor ecx, ecx
2:  cmp rcx, r13
    jae 3f
    mov r8b, [rsi+rcx]
    cmp r8b, [r12+rcx]
    jne 6f
    inc rcx
    jmp 2b
3:  add rsi, r13
    xor ecx, ecx
4:  cmp rcx, r15
    jae 9f
    mov r8b, [rsi+rcx]
    cmp r8b, [r14+rcx]
    jne 6f
    inc rcx
    jmp 4b
6:  inc ebx
    and ebx, HMASK
    jmp 1b
8:  mov rax, -1
9:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# Token id of a byte string, or -1.  rsi = bytes, rdx = length -> rax.
# Clobbers rcx, rdi, r8-r11.
tok_find:
    mov r10, rsi
    mov r11, rdx
    mov rax, 14695981039346656037
    call fnv
    and eax, HMASK
    mov rdi, [rip+voc_map]
1:  mov ecx, [rdi+rax*4]
    test ecx, ecx
    jz 8f
    dec ecx
    mov r8, rcx
    shl r8, 4
    add r8, [rip+tok_tab]
    cmp r11, [r8+8]
    jne 6f
    mov r8, [r8]
    xor r9d, r9d
2:  cmp r9, r11
    jae 7f
    mov dl, [r8+r9]
    cmp dl, [r10+r9]
    jne 6f
    inc r9
    jmp 2b
6:  inc eax
    and eax, HMASK
    jmp 1b
7:  mov rax, rcx
    mov rsi, r10
    mov rdx, r11
    ret
8:  mov rax, -1
    mov rsi, r10
    mov rdx, r11
    ret

# Bytes of a token.  rdi = id (below tok_n) -> rax = pointer, rdx = length.
tok_piece:
    shl rdi, 4
    add rdi, [rip+tok_tab]
    mov rax, [rdi]
    mov rdx, [rdi+8]
    ret

# Character at r8 of a text ending at r13: eax = code point, ecx = bytes, edx = class
# (CL_END with ecx = 0 at the end).  A byte that begins no sequence, and the first byte
# of a sequence that is cut short, count as one character of no class.  A sequence of
# the right form is one character also where UTF-8 does not allow it (overlong forms,
# surrogates, values above U+10FFFF, a first byte above F7 as the first of four); its
# class is that of its value in uni_rng, which begins at U+0085, so an overlong form
# of an ASCII character has no class.
# Clobbers r10, r11.
cls_at:
    cmp r8, r13
    jae 8f
    movzx eax, byte ptr [r8]
    cmp al, 0x80
    jae 1f
    lea r10, [rip+ascii_cls]
    movzx edx, byte ptr [r10+rax]
    mov ecx, 1
    ret
1:  mov ecx, 2
    mov r10d, eax
    and r10d, 0x1f
    cmp al, 0xc0
    jb 7f
    cmp al, 0xe0
    jb 2f
    mov ecx, 3
    mov r10d, eax
    and r10d, 0x0f
    cmp al, 0xf0
    jb 2f
    mov ecx, 4
    mov r10d, eax
    and r10d, 0x07
2:  lea r11, [r8+rcx]
    cmp r11, r13
    ja 7f
    mov edx, 1
3:  movzx r11d, byte ptr [r8+rdx]
    mov eax, r11d
    and eax, 0xc0
    cmp eax, 0x80
    jne 7f
    and r11d, 0x3f
    shl r10d, 6
    or r10d, r11d
    inc edx
    cmp edx, ecx
    jb 3b
    mov eax, r10d
    push rbx                        # class: binary search in the ranges
    push rsi
    lea r10, [rip+uni_rng]
    xor edx, edx                    # lo
    mov ebx, UNI_NRNG               # hi
4:  cmp edx, ebx
    jae 6f
    lea esi, [rdx+rbx]
    shr esi, 1
    lea r11, [rsi+rsi*2]
    cmp eax, [r10+r11*4]
    jb 5f
    cmp eax, [r10+r11*4+4]
    jbe 9f
    lea edx, [rsi+1]
    jmp 4b
5:  mov ebx, esi
    jmp 4b
6:  xor edx, edx
    pop rsi
    pop rbx
    ret
9:  mov edx, [r10+r11*4+8]
    pop rsi
    pop rbx
    ret
7:  movzx eax, byte ptr [r8]
    mov ecx, 1
    xor edx, edx
    ret
8:  xor eax, eax
    xor ecx, ecx
    mov edx, CL_END
    ret

# Length in bytes of the pre-tokenizer piece that starts at r12 of a text ending at r13
# (r12 < r13).  The alternatives of the expression, in order:
#   'x contractions | [^\r\n L N]? [L M]+ | N | " "? [^ \s L M N]+ [\r\n]* |
#   \s* [\r\n]+ | \s+ (?!\S) | \s+
# Returns rax.  Clobbers rcx, rdx, r8-r11, rbx-free (uses the stack).
pretok_len:
    push rbx
    push r14
    push r15
    mov r8, r12
    call cls_at
    mov ebx, eax                    # first character
    mov r15d, ecx
    mov r14d, edx
    cmp ebx, 39
    jne .Lalt2
    lea r8, [r12+1]
    cmp r8, r13
    jae .Lalt2
    movzx eax, byte ptr [r8]
    or al, 0x20
    cmp al, 's'
    je .Lret2
    cmp al, 't'
    je .Lret2
    cmp al, 'm'
    je .Lret2
    cmp al, 'd'
    je .Lret2
    lea r8, [r12+2]
    cmp r8, r13
    jae .Lalt2
    movzx ecx, byte ptr [r8]
    or cl, 0x20
    cmp al, 'r'
    jne 1f
    cmp cl, 'e'
    je .Lret3
1:  cmp al, 'v'
    jne 2f
    cmp cl, 'e'
    je .Lret3
2:  cmp al, 'l'
    jne .Lalt2
    cmp cl, 'l'
    je .Lret3
.Lalt2:
    test r14b, CL_L | CL_N | CL_NL
    jnz 3f
    lea r8, [r12+r15]               # one other character, then letters / marks
    call cls_at
    test dl, CL_L | CL_M
    jnz .Lrun_lm
3:  test r14b, CL_L | CL_M
    jz .Lalt3
    mov r8, r12
.Lrun_lm:
4:  call cls_at
    test dl, CL_L | CL_M
    jz .Lret_r8
    add r8, rcx
    jmp 4b
.Lalt3:
    test r14b, CL_N
    jz .Lalt4
    mov eax, r15d
    jmp .Lret
.Lalt4:
    mov r8, r12
    cmp ebx, ' '
    jne 5f
    inc r8
5:  call cls_at
    test dl, CL_L | CL_M | CL_N | CL_SP | CL_END
    jnz .Lalt5
6:  add r8, rcx
    call cls_at
    test dl, CL_L | CL_M | CL_N | CL_SP | CL_END
    jz 6b
7:  test dl, CL_NL
    jz .Lret_r8
    add r8, rcx
    call cls_at
    jmp 7b
.Lalt5:
    test r14b, CL_SP
    jz .Lsingle
    mov r8, r12
    xor r14d, r14d                  # end of the last CR / LF of the run
    xor ebx, ebx                    # start of the last character of the run
8:  call cls_at
    test dl, CL_SP
    jz 9f
    mov rbx, r8
    add r8, rcx
    test dl, CL_NL
    jz 8b
    mov r14, r8
    jmp 8b
9:  test r14, r14
    jz 10f
    mov rax, r14
    sub rax, r12
    jmp .Lret
10: cmp r8, r13                     # \s+ (?!\S): all of it at the end of the text,
    jae .Lret_r8
    cmp rbx, r12                    # else all but the last whitespace character
    je .Lret_r8                     # a single one: \s+
    mov rax, rbx
    sub rax, r12
    jmp .Lret
.Lsingle:
    mov eax, r15d
    jmp .Lret
.Lret2:
    mov eax, 2
    jmp .Lret
.Lret3:
    mov eax, 3
    jmp .Lret
.Lret_r8:
    mov rax, r8
    sub rax, r12
.Lret:
    pop r15
    pop r14
    pop rbx
    ret

# Tokens of one pre-tokenizer piece.  rsi = bytes, rdx = length (> 0); the ids are
# appended at [r14] (u32), r14 advances, r15 = room left (ids).  A piece that is a token
# is taken whole; else byte-level BPE: merge the pair of lowest rank, leftmost first.
# A piece of any length is merged as one: a piece longer than MAX_SYM bytes gets tables
# of its own for the time (tok_long, tok_short in ztok.s; one of 2^32 bytes or more stops
# the program).  Returns rax = the length of the piece.
# Clobbers all caller-saved registers.
bpe_piece:
    push rbx
    push rbp
    push r12
    push r13
    mov r12, rsi
    mov r13, rdx
    call tok_find
    cmp rax, -1
    jne .Lemit1
    cmp r13, MAX_SYM
    jbe 1f
    call tok_long                   # more symbols than the tables of this file hold
1:  mov rdi, [rip+sym_off_p]
    xor ecx, ecx
2:  mov [rdi+rcx*4], ecx            # one symbol per byte
    inc rcx
    cmp rcx, r13
    jbe 2b
    mov rbp, r13                    # symbols
    xor ebx, ebx
3:  lea rax, [rbx+1]                # ranks of all pairs
    cmp rax, rbp
    jae 4f
    call .Lpair_rank
    mov rdi, [rip+sym_rank_p]
    mov [rdi+rbx*4], eax
    inc rbx
    jmp 3b
4:  mov rdi, [rip+sym_rank_p]       # the lowest rank among the pairs
    mov eax, -1
    xor ecx, ecx
    cmp rbp, 32
    jb 5f
    vpcmpeqd xmm0, xmm0, xmm0
.Lmin8:
    vpminud xmm0, xmm0, [rdi+rcx*4]
    vpminud xmm0, xmm0, [rdi+rcx*4+16]
    add rcx, 8
    lea r8, [rcx+8]
    cmp r8, rbp                     # the last symbol has no rank
    jb .Lmin8
    vpshufd xmm1, xmm0, 0x4e
    vpminud xmm0, xmm0, xmm1
    vpshufd xmm1, xmm0, 0xb1
    vpminud xmm0, xmm0, xmm1
    vmovd eax, xmm0
5:  lea r8, [rcx+1]
    cmp r8, rbp
    jae 6f
    mov r8d, [rdi+rcx*4]
    cmp r8d, eax
    cmovb eax, r8d
    inc rcx
    jmp 5b
6:  cmp eax, -1
    je 9f
    # Merge every pair of that rank in one pass from the left.  A merge only creates
    # pairs of higher ranks (a merge is learned after its parts), so this gives what
    # merging the leftmost pair of the lowest rank again and again gives, in one pass per
    # rank instead of one per merge.  rcx = symbol read, rbx = symbol written.
    mov rdi, [rip+sym_off_p]
    mov rsi, [rip+sym_rank_p]
    mov r9, [rip+sym_new_p]
    xor ecx, ecx
    xor ebx, ebx
    xor r10d, r10d
    cmp rbp, 32
    jb .Lscalar
    lea r10, [rbp-8]                # rcx below this has eight valid pairs
    vmovd xmm0, eax
    vpshufd xmm0, xmm0, 0
7:  cmp rcx, r10
    jae .Lscalar
    vmovdqu xmm1, [rsi+rcx*4]
    vmovdqu xmm2, [rsi+rcx*4+16]
    vpcmpeqd xmm3, xmm0, xmm1
    vpcmpeqd xmm4, xmm0, xmm2
    vpor xmm3, xmm3, xmm4
    vptest xmm3, xmm3
    jnz .Lone
    # Before the first merge, offsets and ranks are already in place.
    cmp rcx, rbx
    je .Lclear8
    vmovdqu xmm3, [rdi+rcx*4]
    vmovdqu xmm4, [rdi+rcx*4+16]
    vmovdqu [rsi+rbx*4], xmm1
    vmovdqu [rsi+rbx*4+16], xmm2
    vmovdqu [rdi+rbx*4], xmm3
    vmovdqu [rdi+rbx*4+16], xmm4
.Lclear8:
    mov qword ptr [r9+rbx], 0
    add rcx, 8
    add rbx, 8
    jmp 7b
.Lscalar:
    cmp rcx, rbp
    jae 8f
.Lone:
    mov edx, [rdi+rcx*4]
    mov [rdi+rbx*4], edx
    lea r8, [rcx+1]
    cmp r8, rbp
    jae 71f                         # the last symbol has no pair
    cmp [rsi+rcx*4], eax
    jne 71f
    mov byte ptr [r9+rbx], 1        # takes in its right neighbour
    add rcx, 2
    inc rbx
    jmp 7b
71: mov edx, [rsi+rcx*4]
    mov [rsi+rbx*4], edx
    mov byte ptr [r9+rbx], 0
    inc rcx
    inc rbx
    jmp 7b
8:  mov edx, [rdi+rbp*4]            # the end offset moves along
    mov [rdi+rbx*4], edx
    mov rbp, rbx
    xor ebx, ebx                    # new ranks for the pairs with a merged symbol
81: lea rax, [rbx+1]
    cmp rax, rbp
    jae 4b
    mov r9, [rip+sym_new_p]
    lea rax, [rbx+8]
    cmp rax, rbp
    ja .Lcheck_pair
    cmp qword ptr [r9+rbx], 0
    jne .Lcheck_pair
    add rbx, 7                      # eight unchanged symbols cover seven pairs
    jmp 81b
.Lcheck_pair:
    mov al, [r9+rbx]
    or al, [r9+rbx+1]
    jz 82f
    call .Lpair_rank
    mov rdi, [rip+sym_rank_p]
    mov [rdi+rbx*4], eax
82: inc rbx
    jmp 81b
9:  xor ebx, ebx                    # symbols -> ids
11: cmp rbx, rbp
    jae 15f
    mov rdi, [rip+sym_off_p]
    mov eax, [rdi+rbx*4]
    mov edx, [rdi+rbx*4+4]
    sub edx, eax
    lea rsi, [r12+rax]
    call tok_find
    cmp rax, -1
    je 12f
    call .Lput
    jmp 14f
12: mov rdi, [rip+sym_off_p]        # not a token: its bytes one by one (each is a token)
    mov ecx, [rdi+rbx*4]
13: lea rsi, [r12+rcx]
    mov edx, 1
    push rcx
    call tok_find
    call .Lput
    pop rcx
    inc ecx
    mov rdi, [rip+sym_off_p]
    cmp ecx, [rdi+rbx*4+4]
    jb 13b
14: inc rbx
    jmp 11b
15: call tok_short                  # after a long piece: the tables of this file again
    mov rax, r13                    # the length of the piece
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.Lemit1:
    call .Lput
    mov rax, r13
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.Lput:                              # append eax when there is room (and it is a token: always, since tok_ready)
    cmp rax, -1
    je 16f
    test r15, r15
    jz 16f
    mov [r14], eax
    add r14, 4
    dec r15
16: ret
.Lpair_rank:                        # eax = rank of the pair (rbx, rbx + 1)
    mov rdi, [rip+sym_off_p]
    mov eax, [rdi+rbx*4]
    mov edx, [rdi+rbx*4+4]
    mov ecx, [rdi+rbx*4+8]
    lea rsi, [r12+rax]
    lea rdi, [r12+rdx]
    sub ecx, edx
    sub edx, eax
    jmp mrg_rank
.skip 52, 0xcc                      # (D81) keeps the code after it where it was measured (55 bytes, less the 3 bpe_piece gained)

# Encode plain text (no special tokens are recognized in it).
# rsi = text, rdx = length, rdi = destination (u32 ids), rcx = room (ids).
# Returns rax = number of ids written.  Clobbers all caller-saved registers.
tok_encode:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12, rsi
    lea r13, [rsi+rdx]
    mov r14, rdi
    mov r15, rcx
    mov rbx, rdi
1:  cmp r12, r13
    jae 3f
    test r15, r15                   # no room left: the caller sees a full buffer
    jz 3f
    call pretok_len
    mov rsi, r12
    mov rdx, rax
    call bpe_piece                  # returns the length of the piece
    add r12, rax
    jmp 1b
3:  mov rax, r14
    sub rax, rbx
    shr rax, 2
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.skip 14, 0xcc                      # keeps the size of the code of this file (tok_encode lost its loop over the parts of a piece)
