# JSON.  AArch64; follows src/json.s.  So far the routines the option --lora-scaled needs:
# js_ws, js_num, js_valid.  The rest comes with the chat endpoint (docs/arm64.md, A8).
.include "defs.inc"

.section .rodata
v_true:     .asciz "true"
v_false:    .asciz "false"
v_null:     .asciz "null"
v_esc:      .asciz "\"\\/bfnrt"

.text
.globl js_ws, js_num, js_valid

# rsi -> rsi at the next character that is not white space.  Clobbers t0.
js_ws:
1:  ldrb t0w, [rsi]
    cmp t0w, #32
    b.eq 2f
    cmp t0w, #10
    b.eq 2f
    cmp t0w, #13
    b.eq 2f
    cmp t0w, #9
    b.ne 3f
2:  add rsi, rsi, #1
    b 1b
3:  ret

# Number at rsi -> d0 (double); 0 when there are no digits.  Clobbers rax, rcx, rdx, rsi,
# r8, d1, d2, d3, t0, t1.
js_num:
    movi d0, #0
    mov edx, #0                     // negative
    ldrb t0w, [rsi]
    cmp t0w, #45                    // '-'
    b.ne 1f
    mov edx, #1
    add rsi, rsi, #1
1:  mov rax, #10
    scvtf d2, rax
2:  ldrb eax, [rsi]
    sub eax, eax, #48
    cmp eax, #9
    b.hi 3f
    fmul d0, d0, d2
    scvtf d1, eax
    fadd d0, d0, d1
    add rsi, rsi, #1
    b 2b
3:  ldrb t0w, [rsi]
    cmp t0w, #46                    // '.'
    b.ne 6f
    add rsi, rsi, #1
    fmov d1, #1.0                   // place value
4:  ldrb eax, [rsi]
    sub eax, eax, #48
    cmp eax, #9
    b.hi 6f
    fdiv d1, d1, d2
    scvtf d3, eax
    fmul d3, d3, d1
    fadd d0, d0, d3
    add rsi, rsi, #1
    b 4b
6:  ldrb t0w, [rsi]
    orr t0w, t0w, #0x20
    cmp t0w, #101                   // 'e'
    b.ne 9f
    add rsi, rsi, #1
    mov ecx, #0                     // negative exponent
    ldrb t0w, [rsi]
    cmp t0w, #43                    // '+'
    b.eq 7f
    cmp t0w, #45
    b.ne 8f
    mov ecx, #1
7:  add rsi, rsi, #1
8:  mov r8d, #0                     // the exponent, at most 400
    mov t1w, #10
81: ldrb eax, [rsi]
    sub eax, eax, #48
    cmp eax, #9
    b.hi 82f
    add rsi, rsi, #1
    madd r8d, r8d, t1w, eax
    cmp r8d, #400
    b.ls 81b
    mov r8d, #400
    b 81b
82: cbz r8d, 9f
    cbnz ecx, 83f
    fmul d0, d0, d2
    sub r8d, r8d, #1
    b 82b
83: fdiv d0, d0, d2
    sub r8d, r8d, #1
    b 82b
9:  cbz edx, 13f
    movi d1, #0
    fsub d0, d1, d0
13: ret

# Is the zero-terminated text at rsi exactly one JSON value (white space around it
# allowed)?  -> eax = 0 no, 1 object, 2 array, 3 number, 4 true or false, 5 null,
# 6 string.  At most 64 levels of nesting.  Clobbers rcx, rdx, rsi, r8, t0, t7.
# (The two routines below it answer in t7: 0 = it is one, 1 = it is not; src/ uses the
# carry flag.)
js_valid:
    sub sp, sp, #96                 // 0 .. 63: the open containers, '{' or '['
    stp x30, rbx, [sp, #64]
    str r12, [sp, #80]
    mov ebx, #0
    bl js_ws
    ldrb r12d, [rsi]
.Lv_value:
    bl js_ws
    ldrb eax, [rsi]
    cmp eax, #123                   // '{'
    b.ne 1f
    cmp ebx, #64
    b.hs .Lv_no
    strb eax, [sp, rbx]
    add ebx, ebx, #1
    add rsi, rsi, #1
    bl js_ws
    ldrb t0w, [rsi]
    cmp t0w, #125                   // '}'
    b.ne .Lv_key
    b .Lv_close
1:  cmp eax, #91                    // '['
    b.ne 2f
    cmp ebx, #64
    b.hs .Lv_no
    strb eax, [sp, rbx]
    add ebx, ebx, #1
    add rsi, rsi, #1
    bl js_ws
    ldrb t0w, [rsi]
    cmp t0w, #93                    // ']'
    b.ne .Lv_value
    b .Lv_close
2:  cmp eax, #34                    // '"'
    b.ne 3f
    bl .Lv_str
    cbnz t7w, .Lv_no
    b .Lv_after
3:  cmp eax, #45                    // '-'
    b.eq 4f
    sub ecx, eax, #48
    and ecx, ecx, #0xff
    cmp ecx, #9
    b.hi 5f
4:  bl .Lv_num
    cbnz t7w, .Lv_no
    b .Lv_after
5:  LA rdx, v_true
    cmp eax, #116                   // 't'
    b.eq 6f
    LA rdx, v_false
    cmp eax, #102                   // 'f'
    b.eq 6f
    LA rdx, v_null
    cmp eax, #110                   // 'n'
    b.ne .Lv_no
6:  ldrb ecx, [rdx]                 // a literal, letter by letter
    cbz ecx, .Lv_after
    ldrb t0w, [rsi]
    cmp ecx, t0w
    b.ne .Lv_no
    add rdx, rdx, #1
    add rsi, rsi, #1
    b 6b
.Lv_key:
    bl js_ws
    ldrb t0w, [rsi]
    cmp t0w, #34
    b.ne .Lv_no
    bl .Lv_str
    cbnz t7w, .Lv_no
    bl js_ws
    ldrb t0w, [rsi]
    cmp t0w, #58                    // ':'
    b.ne .Lv_no
    add rsi, rsi, #1
    b .Lv_value
.Lv_close:
    add rsi, rsi, #1
    sub ebx, ebx, #1
.Lv_after:
    cbz ebx, .Lv_end
    bl js_ws
    ldrb eax, [rsi]
    sub t0, rbx, #1
    ldrb ecx, [sp, t0]
    cmp eax, #44                    // ','
    b.ne 7f
    add rsi, rsi, #1
    cmp ecx, #123
    b.eq .Lv_key
    b .Lv_value
7:  add ecx, ecx, #2                // '{' + 2 = '}', '[' + 2 = ']'
    cmp eax, ecx
    b.eq .Lv_close
.Lv_no:
    mov eax, #0
    b 9f
.Lv_end:
    bl js_ws
    ldrb t0w, [rsi]
    cbnz t0w, .Lv_no
    mov eax, #1
    cmp r12d, #123
    b.eq 9f
    mov eax, #2
    cmp r12d, #91
    b.eq 9f
    mov eax, #6
    cmp r12d, #34
    b.eq 9f
    mov eax, #4
    cmp r12d, #116
    b.eq 9f
    cmp r12d, #102
    b.eq 9f
    mov eax, #5
    cmp r12d, #110
    b.eq 9f
    mov eax, #3
9:  ldr r12, [sp, #80]
    ldp x30, rbx, [sp, #64]
    add sp, sp, #96
    ret
# A string at rsi ('"'): rsi -> after it, t7 = 1 when it is not a JSON string.
.Lv_str:
    add rsi, rsi, #1
1:  ldrb eax, [rsi]
    cmp eax, #0x20
    b.lo 8f                         // a control character or the end of the text
    add rsi, rsi, #1
    cmp eax, #34
    b.eq 7f
    cmp eax, #92                    // '\'
    b.ne 1b
    ldrb eax, [rsi]
    add rsi, rsi, #1
    cmp eax, #117                   // 'u'
    b.eq 3f
    LA rdx, v_esc
2:  ldrb ecx, [rdx]
    cbz ecx, 8f
    add rdx, rdx, #1
    cmp ecx, eax
    b.ne 2b
    b 1b
3:  mov ecx, #4
4:  ldrb eax, [rsi]
    sub edx, eax, #48
    cmp edx, #9
    b.ls 5f
    orr eax, eax, #0x20
    sub edx, eax, #97               // 'a'
    cmp edx, #5
    b.hi 8f
5:  add rsi, rsi, #1
    subs ecx, ecx, #1
    b.ne 4b
    b 1b
7:  mov t7w, #0
    ret
8:  mov t7w, #1
    ret
# A number at rsi: rsi -> after it, t7 = 1 when it is not a JSON number.
.Lv_num:
    ldrb t0w, [rsi]
    cmp t0w, #45
    b.ne 1f
    add rsi, rsi, #1
1:  ldrb eax, [rsi]
    cmp eax, #48                    // '0'
    b.ne 2f
    add rsi, rsi, #1
    b 4f
2:  sub eax, eax, #49               // '1'
    cmp eax, #8
    b.hi 8f
3:  add rsi, rsi, #1                // digits
    ldrb eax, [rsi]
    sub eax, eax, #48
    cmp eax, #9
    b.ls 3b
4:  ldrb t0w, [rsi]
    cmp t0w, #46                    // '.'
    b.ne 6f
    add rsi, rsi, #1
    ldrb eax, [rsi]
    sub eax, eax, #48
    cmp eax, #9
    b.hi 8f
5:  add rsi, rsi, #1
    ldrb eax, [rsi]
    sub eax, eax, #48
    cmp eax, #9
    b.ls 5b
6:  ldrb t0w, [rsi]
    orr t0w, t0w, #0x20
    cmp t0w, #101                   // 'e'
    b.ne 7f
    add rsi, rsi, #1
    ldrb t0w, [rsi]
    cmp t0w, #43
    b.eq 61f
    cmp t0w, #45
    b.ne 62f
61: add rsi, rsi, #1
62: ldrb eax, [rsi]
    sub eax, eax, #48
    cmp eax, #9
    b.hi 8f
63: add rsi, rsi, #1
    ldrb eax, [rsi]
    sub eax, eax, #48
    cmp eax, #9
    b.ls 63b
7:  mov t7w, #0
    ret
8:  mov t7w, #1
    ret
