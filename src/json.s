# Minimal JSON reading and writing on zero-terminated text.  js_valid checks a whole
# document; the other routines validate nothing beyond what they need, and a malformed
# document ends a walk early (value pointer 0) without reading past its end.
.include "defs.inc"

.text
.globl str_end, js_ws, js_skip, js_get, js_first, js_next, js_obj_first, js_obj_val, js_obj_next
.globl js_str, js_num, js_copy, js_esc, js_is_str, js_valid

# rsi -> rsi at the next character that is not white space.
js_ws:
1:  mov al, [rsi]
    cmp al, ' '
    je 2f
    cmp al, 10
    je 2f
    cmp al, 13
    je 2f
    cmp al, 9
    jne 3f
2:  inc rsi
    jmp 1b
3:  ret

# End of the string that starts at rsi ('"') -> rax = after the closing quote.
str_end:
    lea rax, [rsi+1]
1:  mov cl, [rax]
    test cl, cl
    jz 3f
    cmp cl, '"'
    je 2f
    cmp cl, '\\'
    jne 4f
    cmp byte ptr [rax+1], 0
    je 3f
    inc rax
4:  inc rax
    jmp 1b
2:  inc rax
3:  ret

# rsi = start of a value -> rax = first character after it.  Clobbers rcx, rdx, rsi.
js_skip:
    call js_ws
    mov al, [rsi]
    cmp al, '"'
    je str_end
    cmp al, '{'
    je 1f
    cmp al, '['
    je 1f
2:  mov al, [rsi]                   # number or literal
    test al, al
    jz 3f
    cmp al, ','
    je 3f
    cmp al, '}'
    je 3f
    cmp al, ']'
    je 3f
    cmp al, ' '
    jbe 3f
    inc rsi
    jmp 2b
3:  mov rax, rsi
    ret
1:  xor edx, edx                    # nesting depth
4:  mov al, [rsi]
    test al, al
    jz 3b
    cmp al, '"'
    jne 5f
    call str_end
    mov rsi, rax
    jmp 4b
5:  cmp al, '{'
    je 6f
    cmp al, '['
    je 6f
    cmp al, '}'
    je 7f
    cmp al, ']'
    je 7f
    inc rsi
    jmp 4b
6:  inc edx
    inc rsi
    jmp 4b
7:  inc rsi
    dec edx
    jnz 4b
    mov rax, rsi
    ret

# First member of the object at rsi ('{') -> rax = its key ('"'), or 0.  Clobbers rsi.
js_obj_first:
    inc rsi
    call js_ws
    xor eax, eax
    cmp byte ptr [rsi], '"'
    jne 1f
    mov rax, rsi
1:  ret

# rsi = key ('"') -> rax = its value.  Clobbers rcx, rsi.
js_obj_val:
    call str_end
    mov rsi, rax
    call js_ws
    cmp byte ptr [rsi], ':'
    jne 1f
    inc rsi
1:  call js_ws
    mov rax, rsi
    ret

# rsi = a member's value -> rax = the next key, or 0.  Clobbers rcx, rdx, rsi.
js_obj_next:
    call js_skip
    mov rsi, rax
    call js_ws
    xor eax, eax
    cmp byte ptr [rsi], ','
    jne 1f
    inc rsi
    call js_ws
    cmp byte ptr [rsi], '"'
    jne 1f
    mov rax, rsi
1:  ret

# Value of a key of the object at rsi ('{'; anything else gives 0).
# rdi = zero-terminated key -> rax = value, or 0.  Clobbers rcx, rdx, rsi, r8, r9.
js_get:
    xor eax, eax
    test rsi, rsi
    jz 9f
    cmp byte ptr [rsi], '{'
    jne 9f
    call js_obj_first
1:  test rax, rax
    jz 9f
    mov r8, rax
    xor ecx, ecx                    # compare the key
2:  mov dl, [rdi+rcx]
    mov r9b, [r8+rcx+1]
    test dl, dl
    jz 3f
    cmp dl, r9b
    jne 4f
    inc rcx
    jmp 2b
3:  cmp r9b, '"'
    jne 4f
    mov rsi, r8
    jmp js_obj_val
4:  mov rsi, r8
    call js_obj_val
    mov rsi, rax
    call js_obj_next
    jmp 1b
9:  ret

# First element of the array at rsi ('['; anything else gives 0) -> rax, or 0.
js_first:
    xor eax, eax
    test rsi, rsi
    jz 1f
    cmp byte ptr [rsi], '['
    jne 1f
    inc rsi
    call js_ws
    xor eax, eax                    # (js_ws leaves a character in al)
    cmp byte ptr [rsi], ']'
    je 1f
    cmp byte ptr [rsi], 0
    je 1f
    mov rax, rsi
1:  ret

# rsi = an element -> rax = the next element, or 0.  Clobbers rcx, rdx, rsi.
js_next:
    call js_skip
    mov rsi, rax
    call js_ws
    xor eax, eax
    cmp byte ptr [rsi], ','
    jne 1f
    inc rsi
    call js_ws
    mov rax, rsi
1:  ret

# ZF set when the value at rsi is the string in rdi (zero-terminated, compared without
# unescaping).  Clobbers rax, rcx.
js_is_str:
    cmp byte ptr [rsi], '"'
    jne 3f
    xor ecx, ecx
1:  mov al, [rdi+rcx]
    test al, al
    jz 2f
    cmp al, [rsi+rcx+1]
    jne 3f
    inc rcx
    jmp 1b
2:  cmp byte ptr [rsi+rcx+1], '"'
3:  ret

# Up to four hex digits at rsi -> eax; stops in front of a character that is not a hex
# digit (the zero at the end of the text is one).  rsi advances.  Clobbers rcx, rdx, r8.
hex4:
    xor eax, eax
    mov ecx, 4
1:  movzx edx, byte ptr [rsi]
    lea r8d, [rdx-'0']
    cmp r8d, 9
    jbe 2f
    or edx, 0x20
    lea r8d, [rdx-'a']
    cmp r8d, 5
    ja 3f
    add r8d, 10
2:  shl eax, 4
    or eax, r8d
    inc rsi
    dec ecx
    jnz 1b
3:  ret

# The escape whose backslash was just read: rsi = the character after it -> eax = the code
# point it stands for, or -1 for nothing (end of the text, or a byte that is not ASCII:
# that byte is left for the caller to read).  rsi advances.  Clobbers rcx, rdx, r8.
js_unesc:
    movzx eax, byte ptr [rsi]
    test al, al
    jz 8f
    cmp al, 0x80
    jae 8f
    inc rsi
    cmp al, 'n'
    jne 1f
    mov eax, 10
    ret
1:  cmp al, 't'
    jne 2f
    mov eax, 9
    ret
2:  cmp al, 'r'
    jne 3f
    mov eax, 13
    ret
3:  cmp al, 'b'
    jne 4f
    mov eax, 8
    ret
4:  cmp al, 'f'
    jne 5f
    mov eax, 12
    ret
5:  cmp al, 'u'
    jne 9f                          # \" \\ \/ and anything else: the character itself
    call hex4
    mov edx, eax
    and edx, 0xfc00
    cmp edx, 0xd800
    jne 6f
    cmp byte ptr [rsi], '\\'        # a low surrogate must follow
    jne 7f
    cmp byte ptr [rsi+1], 'u'
    jne 7f
    push rax
    push rsi
    add rsi, 2
    call hex4
    pop r8                          # where the second escape began
    pop rdx
    mov ecx, eax
    and ecx, 0xfc00
    cmp ecx, 0xdc00
    je 51f
    mov rsi, r8                     # not a low surrogate: it is read again as itself
    jmp 7f
51: sub edx, 0xd800
    shl edx, 10
    and eax, 0x3ff
    lea eax, [rax+rdx+0x10000]
    ret
6:  cmp edx, 0xdc00                 # a low surrogate alone
    jne 9f
7:  mov eax, 0xfffd                 # half a pair: the replacement character
    ret
8:  mov eax, -1
9:  ret

# Code point eax as UTF-8 at rdi (rdi advances).  Clobbers eax, edx.
utf8_put:
    cmp eax, 0x80
    jae 1f
    mov [rdi], al
    inc rdi
    ret
1:  cmp eax, 0x800
    jae 2f
    mov edx, eax
    shr edx, 6
    or dl, 0xc0
    mov [rdi], dl
    and al, 0x3f
    or al, 0x80
    mov [rdi+1], al
    add rdi, 2
    ret
2:  cmp eax, 0x10000
    jae 3f
    mov edx, eax
    shr edx, 12
    or dl, 0xe0
    mov [rdi], dl
    mov edx, eax
    shr edx, 6
    and dl, 0x3f
    or dl, 0x80
    mov [rdi+1], dl
    and al, 0x3f
    or al, 0x80
    mov [rdi+2], al
    add rdi, 3
    ret
3:  mov edx, eax
    shr edx, 18
    or dl, 0xf0
    mov [rdi], dl
    mov edx, eax
    shr edx, 12
    and dl, 0x3f
    or dl, 0x80
    mov [rdi+1], dl
    mov edx, eax
    shr edx, 6
    and dl, 0x3f
    or dl, 0x80
    mov [rdi+2], dl
    and al, 0x3f
    or al, 0x80
    mov [rdi+3], al
    add rdi, 4
    ret

# Decode the string at rsi ('"') to UTF-8 at rdi.  The output is never longer than the
# input.  Bytes 0xff, which no UTF-8 text holds and which mark special tokens in the
# rendered prompt, are dropped.
# Returns rdi = end of the output, rax = after the closing quote.
# Clobbers rcx, rdx, rsi, r8.
js_str:
    inc rsi
1:  movzx eax, byte ptr [rsi]
    test al, al
    jz 9f
    inc rsi
    cmp al, '"'
    je 9f
    cmp al, '\\'
    je 2f
    cmp al, 0xff
    je 1b
    mov [rdi], al
    inc rdi
    jmp 1b
2:  call js_unesc
    test eax, eax
    js 1b
    call utf8_put
    jmp 1b
9:  mov rax, rsi
    ret

# Number at rsi -> xmm0 (double); 0 when there are no digits.  Clobbers rax, rcx, rdx, rsi,
# r8, xmm1, xmm2, xmm3.
js_num:
    vxorpd xmm0, xmm0, xmm0
    xor edx, edx                    # negative
    cmp byte ptr [rsi], '-'
    jne 1f
    mov edx, 1
    inc rsi
1:  mov rax, 10
    vcvtsi2sd xmm2, xmm2, rax
2:  movzx eax, byte ptr [rsi]
    sub eax, '0'
    cmp eax, 9
    ja 3f
    vmulsd xmm0, xmm0, xmm2
    vcvtsi2sd xmm1, xmm1, eax
    vaddsd xmm0, xmm0, xmm1
    inc rsi
    jmp 2b
3:  cmp byte ptr [rsi], '.'
    jne 6f
    inc rsi
    mov eax, 1
    vcvtsi2sd xmm1, xmm1, eax       # place value
4:  movzx eax, byte ptr [rsi]
    sub eax, '0'
    cmp eax, 9
    ja 6f
    vdivsd xmm1, xmm1, xmm2
    vcvtsi2sd xmm3, xmm3, eax
    vmulsd xmm3, xmm3, xmm1
    vaddsd xmm0, xmm0, xmm3
    inc rsi
    jmp 4b
6:  mov al, [rsi]
    or al, 0x20
    cmp al, 'e'
    jne 9f
    inc rsi
    xor ecx, ecx                    # negative exponent
    cmp byte ptr [rsi], '+'
    je 7f
    cmp byte ptr [rsi], '-'
    jne 8f
    mov ecx, 1
7:  inc rsi
8:  xor r8d, r8d                    # the exponent, at most 400
81: movzx eax, byte ptr [rsi]
    sub eax, '0'
    cmp eax, 9
    ja 82f
    inc rsi
    imul r8d, r8d, 10
    add r8d, eax
    cmp r8d, 400
    jbe 81b
    mov r8d, 400
    jmp 81b
82: test r8d, r8d
    jz 9f
    test ecx, ecx
    jnz 83f
    vmulsd xmm0, xmm0, xmm2
    dec r8d
    jmp 82b
83: vdivsd xmm0, xmm0, xmm2
    dec r8d
    jmp 82b
9:  test edx, edx
    jz 13f
    vxorpd xmm1, xmm1, xmm1
    vsubsd xmm0, xmm1, xmm0
13: ret

# Copy the value at rsi to rdi the way llama.cpp's template engine writes JSON (its
# tojson): no white space except one blank after ',' and ':'; every string decoded and
# written again with the escapes of esc_put, other characters as UTF-8.  Numbers and
# literals are copied as they are.  The output is at most six times the input.
# Returns rdi = end of the copy.  Clobbers rax, rcx, rdx, rsi, r8, r9.
js_copy:
    call js_ws
    push rsi
    call js_skip
    pop rsi
    mov r9, rax                     # end of the value
1:  cmp rsi, r9
    jae 9f
    movzx eax, byte ptr [rsi]
    inc rsi
    cmp al, '"'
    je 5f
    cmp al, ' '
    jbe 1b
    mov [rdi], al
    inc rdi
    cmp al, ','
    je 4f
    cmp al, ':'
    jne 1b
4:  mov byte ptr [rdi], ' '
    inc rdi
    jmp 1b
5:  mov byte ptr [rdi], '"'
    inc rdi
6:  cmp rsi, r9
    jae 8f
    movzx eax, byte ptr [rsi]
    inc rsi
    cmp al, '"'
    je 8f
    cmp al, '\\'
    jne 7f
    call js_unesc
    test eax, eax
    js 6b
    cmp eax, 0x80
    jb 71f
    call utf8_put
    jmp 6b
7:  cmp al, 0xff                    # see js_str
    je 6b
71: call esc_put
    jmp 6b
8:  mov byte ptr [rdi], '"'
    inc rdi
    jmp 1b
9:  ret

.section .rodata
hexdig:     .ascii "0123456789abcdef"
.text

# The byte al as part of the inside of a JSON string at rdi (rdi advances): \" \\ \b \f
# \n \r \t, other control characters as \u00xx, everything else as it is.
# Clobbers rax, rcx, r8.
esc_put:
    cmp al, '"'
    je 2f
    cmp al, '\\'
    je 2f
    cmp al, 0x20
    jb 3f
    mov [rdi], al
    inc rdi
    ret
2:  mov byte ptr [rdi], '\\'
    mov [rdi+1], al
    add rdi, 2
    ret
3:  mov cl, 'n'
    cmp al, 10
    je 4f
    mov cl, 't'
    cmp al, 9
    je 4f
    mov cl, 'r'
    cmp al, 13
    je 4f
    mov cl, 'b'
    cmp al, 8
    je 4f
    mov cl, 'f'
    cmp al, 12
    je 4f
    movzx eax, al
    mov dword ptr [rdi], 0x3030755c # "\u00"
    lea rcx, [rip+hexdig]
    mov r8d, eax
    shr r8d, 4
    mov r8b, [rcx+r8]
    mov [rdi+4], r8b
    and eax, 15
    mov al, [rcx+rax]
    mov [rdi+5], al
    add rdi, 6
    ret
4:  mov byte ptr [rdi], '\\'
    mov [rdi+1], cl
    add rdi, 2
    ret

# Write rdx bytes at rsi to rdi as the inside of a JSON string (at most six times as
# long).  A byte that is not part of a UTF-8 character becomes U+FFFD: the model can
# produce such bytes (a token that is the first half of a character, then one that does
# not complete it), and what the server sends must be JSON.  Returns rdi = end.
# Clobbers rax, rcx, rdx, rsi, r8.
js_esc:
    add rdx, rsi
1:  cmp rsi, rdx
    jae 9f
    movzx eax, byte ptr [rsi]
    cmp al, 0x80
    jae 2f
    inc rsi
    call esc_put
    jmp 1b
2:  mov ecx, 1                      # bytes that must follow, and what the first of them may be
    mov r8d, 0xbf80                 # (low byte: least, next byte: most)
    cmp al, 0xc2
    jb 7f
    cmp al, 0xe0
    jb 3f
    mov ecx, 2
    jne 21f
    mov r8d, 0xbfa0
21: cmp al, 0xed
    jne 22f
    mov r8d, 0x9f80
22: cmp al, 0xf0
    jb 3f
    mov ecx, 3
    jne 23f
    mov r8d, 0xbf90
23: cmp al, 0xf4
    ja 7f
    jne 3f
    mov r8d, 0x8f80
3:  lea rax, [rsi+rcx]
    cmp rax, rdx
    jae 7f
    mov al, [rsi+1]
    cmp al, r8b
    jb 7f
    shr r8d, 8
    cmp al, r8b
    ja 7f
    cmp ecx, 2
    jb 5f
    mov al, [rsi+2]
    and al, 0xc0
    cmp al, 0x80
    jne 7f
    cmp ecx, 3
    jb 5f
    mov al, [rsi+3]
    and al, 0xc0
    cmp al, 0x80
    jne 7f
5:  inc ecx
6:  mov al, [rsi]
    mov [rdi], al
    inc rsi
    inc rdi
    dec ecx
    jnz 6b
    jmp 1b
7:  mov word ptr [rdi], 0xbfef      # not UTF-8: U+FFFD in its place
    mov byte ptr [rdi+2], 0xbd
    add rdi, 3
    inc rsi
    jmp 1b
9:  ret

# Is the zero-terminated text at rsi exactly one JSON value (white space around it
# allowed)?  -> eax = 0 no, 1 object, 2 array, 3 number, 4 true or false, 5 null,
# 6 string.  At most 64 levels of nesting.  Clobbers rcx, rdx, rsi, r8.
js_valid:
    push rbx
    push r12
    sub rsp, 72                     # the open containers: '{' or '['
    xor ebx, ebx
    call js_ws
    movzx r12d, byte ptr [rsi]
.Lv_value:
    call js_ws
    mov al, [rsi]
    cmp al, '{'
    jne 1f
    cmp ebx, 64
    jae .Lv_no
    mov [rsp+rbx], al
    inc ebx
    inc rsi
    call js_ws
    cmp byte ptr [rsi], '}'
    jne .Lv_key
    jmp .Lv_close
1:  cmp al, '['
    jne 2f
    cmp ebx, 64
    jae .Lv_no
    mov [rsp+rbx], al
    inc ebx
    inc rsi
    call js_ws
    cmp byte ptr [rsi], ']'
    jne .Lv_value
    jmp .Lv_close
2:  cmp al, '"'
    jne 3f
    call .Lv_str
    jc .Lv_no
    jmp .Lv_after
3:  cmp al, '-'
    je 4f
    lea ecx, [rax-'0']
    cmp cl, 9
    ja 5f
4:  call .Lv_num
    jc .Lv_no
    jmp .Lv_after
5:  lea rdx, [rip+v_true]
    cmp al, 't'
    je 6f
    lea rdx, [rip+v_false]
    cmp al, 'f'
    je 6f
    lea rdx, [rip+v_null]
    cmp al, 'n'
    jne .Lv_no
6:  mov cl, [rdx]                   # a literal, letter by letter
    test cl, cl
    jz .Lv_after
    cmp cl, [rsi]
    jne .Lv_no
    inc rdx
    inc rsi
    jmp 6b
.Lv_key:
    call js_ws
    cmp byte ptr [rsi], '"'
    jne .Lv_no
    call .Lv_str
    jc .Lv_no
    call js_ws
    cmp byte ptr [rsi], ':'
    jne .Lv_no
    inc rsi
    jmp .Lv_value
.Lv_close:
    inc rsi
    dec ebx
.Lv_after:
    test ebx, ebx
    jz .Lv_end
    call js_ws
    mov al, [rsi]
    mov cl, [rsp+rbx-1]
    cmp al, ','
    jne 7f
    inc rsi
    cmp cl, '{'
    je .Lv_key
    jmp .Lv_value
7:  add cl, 2                       # '{' + 2 = '}', '[' + 2 = ']'
    cmp al, cl
    je .Lv_close
.Lv_no:
    xor eax, eax
    jmp 9f
.Lv_end:
    call js_ws
    cmp byte ptr [rsi], 0
    jne .Lv_no
    mov eax, 1
    cmp r12b, '{'
    je 9f
    mov eax, 2
    cmp r12b, '['
    je 9f
    mov eax, 6
    cmp r12b, '"'
    je 9f
    mov eax, 4
    cmp r12b, 't'
    je 9f
    cmp r12b, 'f'
    je 9f
    mov eax, 5
    cmp r12b, 'n'
    je 9f
    mov eax, 3
9:  add rsp, 72
    pop r12
    pop rbx
    ret
# A string at rsi ('"'): rsi -> after it, CF set when it is not a JSON string.
.Lv_str:
    inc rsi
1:  movzx eax, byte ptr [rsi]
    cmp al, 0x20
    jb 8f                           # a control character or the end of the text
    inc rsi
    cmp al, '"'
    je 7f
    cmp al, '\\'
    jne 1b
    movzx eax, byte ptr [rsi]
    inc rsi
    cmp al, 'u'
    je 3f
    lea rdx, [rip+v_esc]
2:  mov cl, [rdx]
    test cl, cl
    jz 8f
    inc rdx
    cmp cl, al
    jne 2b
    jmp 1b
3:  mov ecx, 4
4:  movzx eax, byte ptr [rsi]
    lea edx, [rax-'0']
    cmp edx, 9
    jbe 5f
    or eax, 0x20
    lea edx, [rax-'a']
    cmp edx, 5
    ja 8f
5:  inc rsi
    dec ecx
    jnz 4b
    jmp 1b
7:  clc
    ret
8:  stc
    ret
# A number at rsi: rsi -> after it, CF set when it is not a JSON number.
.Lv_num:
    cmp byte ptr [rsi], '-'
    jne 1f
    inc rsi
1:  movzx eax, byte ptr [rsi]
    cmp al, '0'
    jne 2f
    inc rsi
    jmp 4f
2:  sub eax, '1'
    cmp eax, 8
    ja 8f
3:  inc rsi                         # digits
    movzx eax, byte ptr [rsi]
    sub eax, '0'
    cmp eax, 9
    jbe 3b
4:  cmp byte ptr [rsi], '.'
    jne 6f
    inc rsi
    movzx eax, byte ptr [rsi]
    sub eax, '0'
    cmp eax, 9
    ja 8f
5:  inc rsi
    movzx eax, byte ptr [rsi]
    sub eax, '0'
    cmp eax, 9
    jbe 5b
6:  mov al, [rsi]
    or al, 0x20
    cmp al, 'e'
    jne 7f
    inc rsi
    mov al, [rsi]
    cmp al, '+'
    je 61f
    cmp al, '-'
    jne 62f
61: inc rsi
62: movzx eax, byte ptr [rsi]
    sub eax, '0'
    cmp eax, 9
    ja 8f
63: inc rsi
    movzx eax, byte ptr [rsi]
    sub eax, '0'
    cmp eax, 9
    jbe 63b
7:  clc
    ret
8:  stc
    ret

.section .rodata
v_true:     .asciz "true"
v_false:    .asciz "false"
v_null:     .asciz "null"
v_esc:      .asciz "\"\\/bfnrt"
