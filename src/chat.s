# OpenAI-style chat completion on top of the engine: renders the chat template of the
# model (fixed in code, see chat_template in the model file), tokenizes, reuses the cached
# prefix of the sequence, samples, and writes the answer as one JSON document or as
# server-sent events.  Tool calls of the model are turned into tool_calls objects.
.include "defs.inc"

# Sizes.  A request body is at most 16 MiB (REQ_MAX in http.s); rendering stops adding to
# the prompt beyond PB_SOFT, and one piece written after that check is at most six times
# the body (js_copy), so PB_SIZE holds it.  Generation stops when the content or the tool
# calls pass OUT_MAX; the other buffers are sized for what that allows after escaping.
.equ BUF_BIG, 16 << 20
.equ BUF_SMALL, 1 << 20
.equ IDS_MAX, 1 << 20
.equ PB_SOFT, 4 << 20
.equ PB_SIZE, 128 << 20
.equ TMP_SIZE, 32 << 20
.equ TC_SIZE, 64 << 20
.equ RB_SIZE, 128 << 20
.equ OUT_MAX, 8 << 20

.section fbss,"aw",@nobits        # per fiber, see fiber.s
.balign 64
.globl cfd, client_gone, rbuf, rb_p, id_tc, id_etc
.balign 8
cfd: .space 8                       # socket of the current client
.balign 8
client_gone: .space 8
.balign 8
pbuf: .space 8                      # rendered prompt: text, and 0xff + u32 for a special token
.balign 8
ids: .space 8                       # its token ids
.balign 8
n_ids: .space 8
.balign 8
rbuf: .space 8                      # response under construction
.balign 8
rb_p: .space 8
.balign 8
content: .space 8                   # all content text of the answer
.balign 8
ct_p: .space 8
.balign 8
ct_sent: .space 8                   # start of the content not sent yet (stream)
.balign 8
cap: .space 8                       # text of the tool call being generated
.balign 8
cap_p: .space 8
.balign 8
tcall: .space 8                     # tool_calls objects of the answer
.balign 8
tc_p: .space 8
.balign 8
n_tc: .space 8
.balign 8
argj: .space 8                      # arguments object of one tool call
.balign 8
tmp: .space 8                       # scratch text
.balign 8
body: .space 8                      # the request document
.balign 8
in_tool: .space 8
.balign 8
f_stream: .space 8
.balign 8
f_usage: .space 8
.balign 8
max_new: .space 8
.balign 8
n_new: .space 8
.balign 8
n_cached: .space 8
n_shared: .space 8                  # tokens the prompt has in common with the sequence it continues
.equ PIN_MIN, 1024                  # shortest shared beginning that gets a pinned checkpoint
.equ PIN_BACK, 0                    # reuse the exact common prefix of stable agent prompts
.equ STOP_N, 4                      # stop strings of a request that are used
.equ STOP_L, 256                    # bytes of each
.balign 8
stop_s: .space STOP_N*STOP_L        # the stop strings, decoded
.balign 8
stop_len: .space STOP_N*8           # their lengths, 0 = none
.balign 8
stop_hold: .space 8                 # bytes of content not sent yet because a stop string may begin in them
.balign 8
stop_hit: .space 8                  # a stop string was written: the answer ends before it
.balign 8
tc_force: .space 8                  # tool_choice: 0 auto, 1 required, 2 a named function
.balign 8
ex_buf: .space 512                  # tool_expect: the expected text
.balign 8
ex_key: .space 256                  # and "<parameter=NAME>" of the parameter looked for
.balign 8
n_resumed: .space 8                 # length of the kept sequence this request went back to, or 0
.balign 8
.globl pe_logits, pe_pos
pe_logits: .space 8                # logits after the prompt of the last request
.balign 8
pe_pos: .space 8                   # length of that prompt; 0 = none
.balign 8
t_start: .space 8
.balign 8
t_prompt: .space 8
.balign 8
created: .space 8
.balign 8
finish: .space 8                    # finish_reason text
.balign 8
id_im_start: .space 4
.balign 8
id_im_end: .space 4
.balign 8
id_eot: .space 4
.balign 8
id_think: .space 4
.balign 8
id_ethink: .space 4
.balign 8
id_tc: .space 4
.balign 8
id_etc: .space 4
.balign 8
keybuf: .space 256
.balign 8
call_ctr: .space 8
.balign 8
pb_over: .space 8                   # the rendered prompt passed PB_SOFT
.balign 8
last_calls: .space 8                # tool_calls array of the last assistant message, or 0
.balign 8
call_ids: .space 256*8              # the ids of its calls that have one, see tool_place
.balign 8
call_n: .space 8                    # their number; -1 = not listed yet, -2 = more than 256
.balign 8
run_msg: .space 64*8                # a run of tool messages
.balign 8
run_pos: .space 64*8                # and which call of last_calls each one answers
.balign 8
ty_mask: .space 4                   # JSON types the schema allows for the current parameter
.balign 8
ex_t0: .space 8                     # tool_expect, for the call being written: the first tool
ex_tk: .space 8                     # of the request, and the tool (ex_tt) named before the
ex_tt: .space 8                     # '>' at ex_tk; 0 = not looked up yet
th_eff: .space 4                    # reasoning effort of the request: 0 off, 1 low, 2 high, 3 xhigh (D83)
in_think: .space 4                  # 1: the answer is inside its reasoning, 2: just behind it
ct_split: .space 8                  # where the content of the answer begins; the reasoning lies before it
fl_lit: .space 8                    # the key flush_content writes: lit28 or th_key
.space 12                           # 64 bytes in all: what follows keeps its place in a cache line

.data
.balign 4
def_temp:   .float 1.0
def_top_p:  .float 0.95
def_min_p:  .float 0.0
def_top_k:  .long 20

.text
.globl chat_render, chat_toolcall
.globl ids, n_ids, f_stream, n_cached, n_shared, t_start, t_prompt, created     # zserve.s
.globl sse_begin, sse_end, lit33, req_save, log_request     # zserve.s
.globl chat_init, chat_complete, rb_cstr, rb_mem, rb_u64, rb_reset, fmt_u64, now_ms, mem_find

# Milliseconds of the monotonic clock -> rax.  Clobbers rcx, rdx, rsi, rdi, r11.
now_ms:
    sub rsp, 16
    mov eax, 228                    # clock_gettime
    mov edi, 1                      # CLOCK_MONOTONIC
    mov rsi, rsp
    syscall
    mov rax, [rsp]
    imul rax, rax, 1000
    mov rcx, rax
    mov rax, [rsp+8]
    xor edx, edx
    mov esi, 1000000
    div rsi
    add rax, rcx
    add rsp, 16
    ret

# rax in decimal at rdi -> rdi = end.  Clobbers rax, rcx, rdx, rsi.
fmt_u64:
    sub rsp, 24
    lea rsi, [rsp+24]
    mov ecx, 10
1:  xor edx, edx
    div rcx
    add dl, '0'
    dec rsi
    mov [rsi], dl
    test rax, rax
    jnz 1b
    lea rcx, [rsp+24]
    sub rcx, rsi
    rep movsb
    add rsp, 24
    ret

# First occurrence of a zero-terminated needle in rsi .. rdx -> rax, or 0.
# rdi = needle.  Clobbers rcx, rsi, r8.
mem_find:
1:  cmp rsi, rdx
    jae 4f
    xor ecx, ecx
2:  mov r8b, [rdi+rcx]
    test r8b, r8b
    jz 3f
    lea rax, [rsi+rcx]
    cmp rax, rdx
    jae 5f
    cmp r8b, [rsi+rcx]
    jne 5f
    inc rcx
    jmp 2b
3:  mov rax, rsi
    ret
5:  inc rsi
    jmp 1b
4:  xor eax, eax
    ret

rb_reset:
    mov rax, [rip+rbuf]
    mov [rip+rb_p], rax
    ret

# Append to the response: a zero-terminated string (rsi).  Clobbers rax, rsi, rdi.
rb_cstr:
    mov rdi, [rip+rb_p]
1:  mov al, [rsi]
    test al, al
    jz 2f
    mov [rdi], al
    inc rsi
    inc rdi
    jmp 1b
2:  mov [rip+rb_p], rdi
    ret

# Append rdx bytes at rsi.  Clobbers rcx, rsi, rdi.
rb_mem:
    mov rdi, [rip+rb_p]
    mov rcx, rdx
    rep movsb
    mov [rip+rb_p], rdi
    ret

# Append rax in decimal.  Clobbers rax, rcx, rdx, rsi, rdi.
rb_u64:
    mov rdi, [rip+rb_p]
    call fmt_u64
    mov [rip+rb_p], rdi
    ret

# Append rdx bytes at rsi as the inside of a JSON string.
rb_esc:
    mov rdi, [rip+rb_p]
    call js_esc
    mov [rip+rb_p], rdi
    ret

# Send the response buffer to the client and empty it.
rb_send:
    mov rsi, [rip+rbuf]
    mov rdx, [rip+rb_p]
    sub rdx, rsi
    call sock_send
    jmp rb_reset

# Allocate the buffers and look up the special tokens.  Call once, after tok_init.
chat_init:
    push rbx
    mov edi, PB_SIZE
    call alloc
    mov [rip+pbuf], rax
    mov edi, TG_BUF
    call alloc
    mov [rip+tg_tab], rax
    mov edi, IDS_MAX*4
    call alloc
    mov [rip+ids], rax
    mov edi, RB_SIZE
    call alloc
    mov [rip+rbuf], rax
    mov edi, BUF_BIG
    call alloc
    mov [rip+content], rax
    mov edi, BUF_SMALL
    call alloc
    mov [rip+cap], rax
    mov edi, TC_SIZE
    call alloc
    mov [rip+tcall], rax
    mov edi, BUF_BIG
    call alloc
    mov [rip+argj], rax
    mov edi, TMP_SIZE
    call alloc
    mov [rip+tmp], rax
    lea rax, [rip+feed_check]       # a prompt is not processed for a client that left, or
                                    # when the server is to end (http.s)
    mov [rip+feed_hook], rax
    mov rdi, [rip+n_vocab]
    shl rdi, 2
    call alloc
    mov [rip+pe_logits], rax
    .irp name, im_start, im_end, eot, think, ethink, tc, etc
    lea rsi, [rip+sp_\name]
    call cstr_len
    call tok_find
    cmp rax, -1
    je 9f
    mov [rip+id_\name], eax
    .endr
    pop rbx
    ret
9:  lea rsi, [rip+e_special]
    jmp die

# rsi = zero-terminated string -> rdx = length.
cstr_len:
    xor edx, edx
1:  cmp byte ptr [rsi+rdx], 0
    je 2f
    inc rdx
    jmp 1b
2:  ret

# ---- prompt rendering: r15 = write cursor in pbuf ----

# Past PB_SOFT the prompt is too long whatever follows: note it and write from the start
# again, so that no piece is written beyond the buffer.  Clobbers rcx.
pb_guard:
    mov rcx, r15
    sub rcx, [rip+pbuf]
    cmp rcx, PB_SOFT
    jbe 1f
    mov r15, [rip+pbuf]
    mov qword ptr [rip+pb_over], 1
1:  ret

# Append a zero-terminated string (rsi) to the prompt.  Clobbers rax, rcx, rsi.
pb_cstr:
    call pb_guard
1:  mov al, [rsi]
    test al, al
    jz 2f
    mov [r15], al
    inc rsi
    inc r15
    jmp 1b
2:  ret

# Append a special token (eax = id) to the prompt.  Clobbers rcx.
pb_special:
    call pb_guard
    mov byte ptr [r15], 0xff
    mov [r15+1], eax
    add r15, 5
    ret

# Append the text of the JSON string at rsi.  Clobbers rax, rcx, rdx, rsi, rdi, r8.
pb_str:
    call pb_guard
    mov rdi, r15
    call js_str
    mov r15, rdi
    ret

# Append the JSON value at rsi as JSON.  Clobbers rax, rcx, rdx, rsi, rdi, r8, r9.
pb_json:
    call pb_guard
    mov rdi, r15
    call js_copy
    mov r15, rdi
    ret

# Append the content of a message (rsi = value or 0): a string, or the text parts of an
# array; other parts are left out; null is nothing; anything else is written as JSON.
# Clobbers all caller-saved registers.
pb_content:
    test rsi, rsi
    jz 9f
    mov al, [rsi]
    cmp al, '"'
    je pb_str
    cmp al, '['
    jne 5f
    push rbx
    call js_first
2:  mov rbx, rax
    test rbx, rbx
    jz 4f
    mov rsi, rbx
    cmp byte ptr [rsi], '"'
    je 3f
    lea rdi, [rip+k_type]           # a part of another type than "text" is left out
    call js_get
    test rax, rax
    jz 21f
    mov rsi, rax
    lea rdi, [rip+k_text]
    call js_is_str
    jne 31f
21: mov rsi, rbx
    lea rdi, [rip+k_text]
    call js_get
    mov rsi, rax
    test rsi, rsi
    jz 31f
    cmp byte ptr [rsi], '"'
    jne 31f
3:  call pb_str
31: mov rsi, rbx
    call js_next
    jmp 2b
4:  pop rbx
    ret
5:  cmp al, 'n'                     # null
    jne pb_json
9:  ret

# Append the value of a tool-call argument (rsi = value or 0): the text of a string,
# anything else as JSON, as the template does.  Clobbers all caller-saved registers.
pb_argval:
    test rsi, rsi
    jz 1f
    cmp byte ptr [rsi], '"'
    je pb_str
    jmp pb_json
1:  ret

# Trim white space at both ends of the prompt text from rdi to r15 (r15 moves).
pb_trim:
1:  cmp r15, rdi
    jbe 2f
    mov al, [r15-1]
    call 6f
    jne 2f
    dec r15
    jmp 1b
2:  mov rsi, rdi
3:  cmp rsi, r15
    jae 4f
    mov al, [rsi]
    call 6f
    jne 4f
    inc rsi
    jmp 3b
6:  cmp al, ' '                     # ZF set for the white space of C: blank, 9 .. 13
    je 7f
    sub al, 9
    cmp al, 4
    ja 7f
    cmp al, al
7:  ret
4:  cmp rsi, rdi
    je 5f
    mov rcx, r15
    sub rcx, rsi
    rep movsb
    mov r15, rdi
5:  ret

# Render the whole prompt of the request in `body` into pbuf.  Returns r15 = end.
# Clobbers all caller-saved registers.
render_prompt:
    push rbx
    push r12
    push r13
    push r14
    mov r15, [rip+pbuf]
    mov qword ptr [rip+lang_start], 0
    mov qword ptr [rip+pb_over], 0
    mov qword ptr [rip+last_calls], 0
    mov qword ptr [rip+call_n], -1
    mov eax, [rip+id_im_start]
    call pb_special
    call sys_line                   # (D83)
    .skip 7, 0x90                   # as long as what it replaced
    mov rsi, [rip+body]
    lea rdi, [rip+k_tools]
    call js_get
    mov rsi, rax
    call js_first
    mov rbx, rax
    test rbx, rbx
    jz 3f
    lea rsi, [rip+lit1]
    call pb_cstr
1:  cmp byte ptr [rbx], '{'         # one tool: {"type": "function", "function": {...}}
    jne 21f                         # (anything that is not an object is left out)
    mov rsi, rbx
    lea rdi, [rip+k_function]
    call js_get
    mov r12, rax
    test r12, r12
    jz 11f
    mov rsi, rbx
    lea rdi, [rip+k_type]
    call js_get
    test rax, rax
    jz 12f
    mov rsi, rax
    lea rdi, [rip+k_function]
    call js_is_str
    jne 12f
    mov rsi, rbx                    # complete as sent
    call pb_json
    jmp 2f
11: mov r12, rbx                    # a bare function schema
12: lea rsi, [rip+lit2]
    call pb_cstr
    mov rsi, r12
    call pb_json
    lea rsi, [rip+lit3]
    call pb_cstr
2:  lea rsi, [rip+lit4]
    call pb_cstr
21: mov rsi, rbx
    call js_next
    mov rbx, rax
    test rbx, rbx
    jnz 1b
    lea rsi, [rip+lit5]
    call pb_cstr
    mov eax, [rip+id_tc]
    call pb_special
    lea rsi, [rip+lit6]
    call pb_cstr
    mov eax, [rip+id_etc]
    call pb_special
3:  mov eax, [rip+id_im_end]
    call pb_special
    lea rsi, [rip+lit7]
    call pb_cstr
    mov rsi, [rip+body]
    lea rdi, [rip+k_messages]
    call js_get
    mov rsi, rax
    call js_first
    mov rbx, rax                    # current message
4:  test rbx, rbx
    jz 20f
    mov rsi, rbx
    lea rdi, [rip+k_role]
    call js_get
    mov r12, rax                    # role value
    test r12, r12
    jz 19f
    mov rsi, rbx
    lea rdi, [rip+k_content]
    call js_get
    mov r13, rax                    # content value or 0
    mov rsi, r12
    lea rdi, [rip+r_tool]
    call js_is_str
    jne 41f
    call tool_run                   # this and the tool messages after it
    jmp 19f
41: mov eax, [rip+id_im_start]
    call pb_special
    mov rsi, r12
    lea rdi, [rip+r_assistant]
    call js_is_str
    je 8f
    mov rsi, r12
    lea rdi, [rip+r_user]
    call js_is_str
    je 5f
    lea rsi, [rip+lit8]
    call pb_cstr
    jmp 6f
5:  lea rsi, [rip+lit9]
    call pb_cstr
    mov [rip+lang_start], r15
6:  mov rsi, r13
    call pb_content
    jmp 18f
8:  lea rsi, [rip+lit12]
    call pb_cstr
    mov eax, [rip+id_think]
    call pb_special
    mov r14, r15
    mov rsi, rbx
    lea rdi, [rip+k_reasoning_content]
    call js_get
    test rax, rax
    jnz 81f
    mov rsi, rbx
    lea rdi, [rip+k_reasoning]
    call js_get
81: mov rsi, rax
    call pb_content
    mov rdi, r14
    call pb_trim
    mov eax, [rip+id_ethink]
    call pb_special
    mov r14, r15
    mov rsi, r13
    call pb_content
    mov rdi, r14
    call pb_trim
    mov rsi, rbx                    # tool calls of the message
    lea rdi, [rip+k_tool_calls]
    call js_get
    mov [rip+last_calls], rax
    mov qword ptr [rip+call_n], -1
    mov rsi, rax
    call js_first
    mov r12, rax
9:  test r12, r12
    jz 18f
    mov rsi, r12
    lea rdi, [rip+k_function]
    call js_get
    mov r13, rax
    test r13, r13
    jnz 10f
    mov r13, r12
10: mov eax, [rip+id_tc]
    call pb_special
    lea rsi, [rip+lit13]
    call pb_cstr
    mov rsi, r13
    lea rdi, [rip+k_name]
    call js_get
    mov rsi, rax
    call pb_content
    lea rsi, [rip+lit14]
    call pb_cstr
    mov rsi, r13
    lea rdi, [rip+k_arguments]
    call js_get
    mov rsi, rax
    test rsi, rsi
    jz 17f
    cmp byte ptr [rsi], '"'         # OpenAI sends the arguments object as a string
    jne 13f
    mov rdi, [rip+tmp]
    call js_str
    mov byte ptr [rdi], 0
    mov rsi, [rip+tmp]
    call js_ws
13: cmp byte ptr [rsi], '{'
    jne 17f
    call js_obj_first
    mov r14, rax                    # key of the current argument
14: test r14, r14
    jz 17f
    lea rsi, [rip+lit15]
    call pb_cstr
    mov rsi, r14
    call pb_str
    lea rsi, [rip+lit16]
    call pb_cstr
    mov rsi, r14
    call js_obj_val
    mov r14, rax
    mov rsi, rax
    call pb_argval
    lea rsi, [rip+lit17]
    call pb_cstr
    mov rsi, r14
    call js_obj_next
    mov r14, rax
    jmp 14b
17: lea rsi, [rip+lit18]
    call pb_cstr
    mov eax, [rip+id_etc]
    call pb_special
    mov rsi, r12
    call js_next
    mov r12, rax
    jmp 9b
18: mov eax, [rip+id_im_end]
    call pb_special
    lea rsi, [rip+lit19]
    call pb_cstr
19: mov rsi, rbx
    call js_next
    mov rbx, rax
    jmp 4b
20: mov eax, [rip+id_im_start]      # generation prompt
    call pb_special
    lea rsi, [rip+lit20]
    call pb_cstr
    mov eax, [rip+id_think]
    call pb_special
    call gen_tail                   # </think> when the effort is off (D83)
    .skip 6, 0x90
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# One tool message (rsi) of the prompt.  Clobbers all caller-saved registers.
tool_msg:
    push rbx
    mov rbx, rsi
    mov eax, [rip+id_im_start]
    call pb_special
    lea rsi, [rip+lit10]
    call pb_cstr
    mov rsi, rbx
    lea rdi, [rip+k_content]
    call js_get
    mov rsi, rax
    call pb_content
    lea rsi, [rip+lit11]
    call pb_cstr
    mov eax, [rip+id_im_end]
    call pb_special
    lea rsi, [rip+lit19]
    call pb_cstr
    pop rbx
    ret

# The tool message rbx and the tool messages that follow it (at most 64 at a time).  The
# template gives a tool result no label: the model tells results apart by their order.
# So, as the template does, the run is put into the order of the calls of the last
# assistant message when every result is text and names one of those calls by
# tool_call_id; else it stays as sent.  Returns rbx = the last message of the run.
# Clobbers all caller-saved registers.
tool_run:
    push r12
    push r13
    push r14
    xor r12d, r12d                  # messages in the run
    xor r13d, r13d                  # 1 = keep the order as sent
    mov r14, rbx
1:  mov rsi, r14
    lea rdi, [rip+k_role]
    call js_get
    test rax, rax
    jz 2f
    mov rsi, rax
    lea rdi, [rip+r_tool]
    call js_is_str
    jne 2f
    lea rcx, [rip+run_msg]
    mov [rcx+r12*8], r14
    mov rbx, r14
    mov rsi, r14
    call tool_place
    lea rcx, [rip+run_pos]
    mov [rcx+r12*8], rax
    cmp rax, -1
    jne 11f
    mov r13d, 1
11: inc r12
    cmp r12, 64
    jae 2f
    mov rsi, r14
    call js_next
    mov r14, rax
    test r14, r14
    jnz 1b
2:  xor r14d, r14d                  # messages written
    test r13, r13
    jz 5f
3:  cmp r14, r12                    # as sent
    jae 9f
    lea rcx, [rip+run_msg]
    mov rsi, [rcx+r14*8]
    call tool_msg
    inc r14
    jmp 3b
5:  cmp r14, r12                    # by call, results of the same call as sent
    jae 9f
    mov rax, 0x7fffffffffffffff
    mov rcx, -1
    xor edx, edx
    lea r8, [rip+run_pos]
6:  cmp rdx, r12
    jae 7f
    mov r9, [r8+rdx*8]
    cmp r9, rax
    jge 61f
    mov rax, r9
    mov rcx, rdx
61: inc rdx
    jmp 6b
7:  mov rax, 0x7fffffffffffffff
    mov [r8+rcx*8], rax
    lea r8, [rip+run_msg]
    mov rsi, [r8+rcx*8]
    call tool_msg
    inc r14
    jmp 5b
9:  pop r14
    pop r13
    pop r12
    ret

# Which call of last_calls does the tool message rsi answer?  -> rax = its index among
# the calls that have an id, or -1 when the message has content that is not text, no
# tool_call_id, or one that no call has.  The ids are listed once per assistant message
# (call_ids); with more than 256 of them no result is placed.
# Clobbers all caller-saved registers.
tool_place:
    push rbx
    push r12
    push r13
    mov rbx, rsi
    lea rdi, [rip+k_content]
    call js_get
    test rax, rax
    jz 3f
    mov cl, [rax]
    cmp cl, '"'
    je 3f
    cmp cl, 'n'
    je 3f
    cmp cl, '['
    jne 8f
    mov rsi, rax                    # parts: strings and {"type": "text"} only
    call js_first
1:  mov r12, rax
    test r12, r12
    jz 3f
    cmp byte ptr [r12], '"'
    je 2f
    mov rsi, r12
    lea rdi, [rip+k_type]
    call js_get
    test rax, rax
    jz 8f
    mov rsi, rax
    lea rdi, [rip+k_text]
    call js_is_str
    jne 8f
2:  mov rsi, r12
    call js_next
    jmp 1b
3:  mov rsi, rbx
    lea rdi, [rip+k_tool_call_id]
    call js_get
    test rax, rax
    jz 8f
    cmp byte ptr [rax], 'n'
    je 8f
    mov rbx, rax                    # the id to find
    cmp qword ptr [rip+call_n], -1
    jne 5f
    mov rsi, [rip+last_calls]       # list the ids
    call js_first
    mov r12, rax
    xor r13d, r13d
4:  test r12, r12
    jz 41f
    mov rsi, r12
    lea rdi, [rip+k_id]
    call js_get                     # 0 for a call that is not an object
    test rax, rax
    jz 6f
    cmp byte ptr [rax], 'n'
    je 6f
    cmp r13, 256
    jae 42f
    lea rcx, [rip+call_ids]
    mov [rcx+r13*8], rax
    inc r13
6:  mov rsi, r12
    call js_next
    mov r12, rax
    jmp 4b
42: mov r13, -2
41: mov [rip+call_n], r13
5:  xor r13d, r13d
51: cmp r13, [rip+call_n]           # (signed: -2 ends at once)
    jge 8f
    lea rcx, [rip+call_ids]
    mov rsi, [rcx+r13*8]
    mov rdi, rbx
    call val_same
    je 7f
    inc r13
    jmp 51b
7:  mov rax, r13
    jmp 9f
8:  mov rax, -1
9:  pop r13
    pop r12
    pop rbx
    ret

# ZF set when the JSON values rsi and rdi read the same as text: the inside of a string,
# or the characters of another value.  Clobbers rax, rcx, rdx, rsi, rdi, r8, r9.
val_same:
    push rdi
    call 5f
    mov r8, rsi
    mov r9, rdx
    pop rsi
    call 5f
    cmp rdx, r9
    jne 2f
    xor ecx, ecx
1:  cmp rcx, rdx
    je 2f                           # ZF set: all the same
    mov al, [rsi+rcx]
    cmp al, [r8+rcx]
    jne 2f
    inc rcx
    jmp 1b
2:  ret
5:  push rsi                        # rsi = value -> rsi = its text, rdx = the length
    call js_skip
    pop rsi
    mov rdx, rax
    sub rdx, rsi
    cmp byte ptr [rsi], '"'
    jne 6f
    inc rsi
    sub rdx, 2
    jns 6f
    xor edx, edx
6:  ret

# Tokenize pbuf (ending at r15) into ids.  Returns n_ids.  Clobbers all caller-saved.
prompt_tokens:
    push rbx
    push r12
    push r13
    mov r12, [rip+pbuf]
    mov r13, [rip+ids]
    mov rbx, MAX_CTX+8              # more ids than the context holds are not needed
1:  cmp r12, r15
    jae 9f
    mov rsi, r12                    # text up to the next special token
2:  cmp rsi, r15
    jae 3f
    cmp byte ptr [rsi], 0xff
    je 3f
    inc rsi
    jmp 2b
3:  mov rdx, rsi
    sub rdx, r12
    jz 4f
    push rsi
    mov rsi, r12
    mov rdi, r13
    mov rcx, rbx
    call tok_encode
    lea r13, [r13+rax*4]
    sub rbx, rax
    pop rsi
4:  mov r12, rsi
    cmp r12, r15
    jae 9f
    test rbx, rbx
    jz 5f
    mov eax, [r12+1]
    cmp rax, [rip+n_vocab]
    jae 5f
    mov [r13], eax
    add r13, 4
    dec rbx
5:  add r12, 5
    jmp 1b
9:  mov rax, r13
    sub rax, [rip+ids]
    shr rax, 2
    mov [rip+n_ids], rax
    pop r13
    pop r12
    pop rbx
    ret

# ---- answer ----

# Start of a stream chunk, up to the opening of "delta".
sse_begin:
    lea rsi, [rip+lit21]
    call rb_cstr
    mov rax, [rip+created]
    call rb_u64
    lea rsi, [rip+lit22]
    call rb_cstr
    ret

# End of a stream chunk and send.  rsi = finish reason (zero-terminated) or 0.
sse_end:
    push rsi
    lea rsi, [rip+lit23]
    call rb_cstr
    pop rsi
    test rsi, rsi
    jnz 1f
    lea rsi, [rip+lit24]
    call rb_cstr
    jmp 2f
1:  push rsi
    lea rsi, [rip+lit25]
    call rb_cstr
    pop rsi
    call rb_cstr
    lea rsi, [rip+lit26]
    call rb_cstr
2:  lea rsi, [rip+lit27]
    call rb_cstr
    jmp rb_send

# rsi = start, rdx = end of UTF-8 text -> rdx = its end without a character whose last
# bytes are missing.  Clobbers rax, rcx, r8.
utf8_cut:
    mov ecx, 1
1:  mov rax, rdx
    sub rax, rcx
    cmp rax, rsi
    jb 3f
    movzx eax, byte ptr [rax]
    cmp al, 0x80
    jb 3f                           # ASCII: complete
    cmp al, 0xc0
    jae 2f
    inc ecx                         # continuation byte: look further back
    cmp ecx, 4
    jbe 1b
    jmp 3f
2:  mov r8d, 2                      # lead byte: bytes its character needs
    cmp al, 0xe0
    jb 21f
    inc r8d
    cmp al, 0xf0
    jb 21f
    inc r8d
21: cmp r8d, ecx
    jbe 3f
    sub rdx, rcx
3:  ret

# Send the content that is complete UTF-8 and not sent yet (stream only).
flush_content:
    cmp qword ptr [rip+f_stream], 0
    je 9f
    mov rdx, [rip+ct_p]
    mov rsi, [rip+ct_sent]
    sub rdx, [rip+stop_hold]        # and what may be the start of a stop string
    cmp rdx, rsi
    jbe 9f
    call utf8_cut                   # hold back an unfinished character at the end
    cmp rdx, rsi
    jbe 9f
    push rsi
    push rdx
    call sse_begin
    mov rsi, [rip+fl_lit]           # "content" or "reasoning_content"
    call rb_cstr
    pop rdx
    pop rsi
    mov [rip+ct_sent], rdx
    sub rdx, rsi
    call rb_esc
    lea rsi, [rip+lit29]
    call rb_cstr
    xor esi, esi
    call sse_end
9:  ret

# JSON types the tool list of the request allows for a parameter -> eax = bits: 2 object,
# 4 array, 8 number or integer, 16 boolean, 32 null, 64 string (bit = 1 << the kind
# js_valid returns).  All of them when the tool, the parameter or its "type" is not
# there or names no type known here.  r12 = tool name, r13 = its length,
# keybuf = parameter name.  Clobbers all caller-saved registers.
schema_type:
    push rbx
    push r14
    mov rsi, [rip+body]
    lea rdi, [rip+k_tools]
    call js_get
    mov rsi, rax
    call js_first
    mov rbx, rax
1:  test rbx, rbx
    jz 8f
    mov rsi, rbx
    lea rdi, [rip+k_function]
    call js_get
    test rax, rax
    jnz 2f
    mov rax, rbx
2:  push rax
    mov rsi, rax
    lea rdi, [rip+k_name]
    call js_get
    pop r9
    test rax, rax
    jz 7f
    cmp byte ptr [rax], '"'
    jne 7f
    xor ecx, ecx
3:  cmp rcx, r13
    jae 4f
    mov dl, [rax+rcx+1]
    cmp dl, [r12+rcx]
    jne 7f
    inc rcx
    jmp 3b
4:  cmp byte ptr [rax+rcx+1], '"'
    jne 7f
    mov rsi, r9                     # the tool: parameters.properties.<key>.type
    lea rdi, [rip+k_parameters]
    call js_get
    mov rsi, rax
    lea rdi, [rip+k_properties]
    call js_get
    mov rsi, rax
    lea rdi, [rip+keybuf]
    call js_get
    mov rsi, rax                    # the schema of the parameter, or 0
    call ty_of_schema
    jmp 9f
7:  mov rsi, rbx
    call js_next
    mov rbx, rax
    jmp 1b
8:  mov eax, 0x7e
9:  pop r14
    pop rbx
    ret

# JSON types (see schema_type) the schema at rsi (or 0) allows -> eax: its "type" (a name
# or a list of names), else the kinds of the values of "enum", else that of "const",
# else all.  Clobbers rcx, rdx, rsi, rdi, r8, r9.
ty_of_schema:
    push rbx
    push r14
    mov r14, rsi
    lea rdi, [rip+k_type]
    call js_get
    test rax, rax
    jz 61f
    mov rsi, rax
    cmp byte ptr [rsi], '['
    je 5f
    call type_bit                   # one type name
    jmp 6f
61: mov rsi, r14                    # no "type": the types of the values of "enum", or of
    lea rdi, [rip+k_enum]           # "const"
    call js_get
    mov rsi, rax
    call js_first
    mov dword ptr [rip+ty_mask], 0
62: mov rbx, rax
    test rbx, rbx
    jz 63f
    mov rsi, rbx
    call kind_bit
    or [rip+ty_mask], eax
    mov rsi, rbx
    call js_next
    jmp 62b
63: mov eax, [rip+ty_mask]
    test eax, eax
    jnz 9f
    mov rsi, r14
    lea rdi, [rip+k_const]
    call js_get
    test rax, rax
    jz 8f
    mov rsi, rax
    call kind_bit
    jmp 9f
5:  call js_first                   # a list of type names
    xor r14d, r14d
51: mov rbx, rax
    test rbx, rbx
    jz 52f
    mov rsi, rbx
    call type_bit
    or r14d, eax
    mov rsi, rbx
    call js_next
    jmp 51b
52: mov eax, r14d
6:  test eax, eax
    jnz 9f
8:  mov eax, 0x7e
9:  pop r14
    pop rbx
    ret

# The table of the tools of the request for the grammar of tool calls (tg_feed in gen.s):
# per tool its name, decoded, and its parameters (the keys of "properties") with the JSON
# types ty_of_schema gives and whether "required" names them.  With tool_choice naming a
# function only that tool.  Nothing when response_format asks for JSON (llama.cpp's
# grammar is then that of the JSON), with tool_choice "none", or when the table does not
# fit (then the calls are sampled freely, as before).  Clobbers all caller-saved registers.
tg_build:
    mov qword ptr [rip+tg_on], 0
    cmp qword ptr [rip+jc_on], 0
    jne 99f
    cmp qword ptr [rip+ban_id], -1
    jne 99f
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24                     # parameters object, current key
    mov qword ptr [rip+tg_nt], 0
    mov qword ptr [rip+tg_np], 0
    mov qword ptr [rip+tg_nn], 0
    mov r15, [rip+tg_tab]
    xor ebp, ebp                    # the name tool_choice gives, or 0
    cmp qword ptr [rip+tc_force], 2
    jne 1f
    mov rsi, [rip+body]
    lea rdi, [rip+k_tool_choice]
    call js_get
    mov rsi, rax
    lea rdi, [rip+k_function]
    call js_get
    mov rsi, rax
    lea rdi, [rip+k_name]
    call js_get
    test rax, rax
    jz 90f
    cmp byte ptr [rax], '"'
    jne 90f
    mov rbp, rax
1:  mov rsi, [rip+body]
    lea rdi, [rip+k_tools]
    call js_get
    mov rsi, rax
    call js_first
    mov rbx, rax                    # rbx = a tool
2:  test rbx, rbx
    jz 50f
    mov rsi, rbx                    # {"type": "function", "function": {..}} or the function
    lea rdi, [rip+k_function]
    call js_get
    test rax, rax
    jnz 3f
    mov rax, rbx
3:  mov r12, rax
    mov rsi, r12
    lea rdi, [rip+k_name]
    call js_get
    test rax, rax
    jz 40f
    cmp byte ptr [rax], '"'
    jne 40f
    mov r13, rax
    mov rsi, rax
    call str_end
    sub rax, r13                    # the name as written, with its quotes
    cmp rax, 512
    jae 90f
    test rbp, rbp
    jz 5f
    xor ecx, ecx                    # the tool tool_choice names?
4:  mov dl, [r13+rcx]
    cmp dl, [rbp+rcx]
    jne 40f
    inc rcx
    cmp rcx, rax
    jb 4b
5:  mov r14, [rip+tg_nt]
    cmp r14, TG_TMAX
    jae 90f
    mov rdi, [rip+tg_nn]
    add rdi, rax
    cmp rdi, TG_NMAX
    ja 90f
    shl r14, 5
    add r14, r15                    # r14 = its entry
    mov rax, [rip+tg_nn]
    mov [r14], eax
    lea rdi, [r15+rax+TG_NOFF]
    mov rsi, r13
    call js_str
    sub rdi, r15
    sub rdi, TG_NOFF
    mov rax, rdi
    sub eax, [r14]
    mov [r14+4], eax
    mov [rip+tg_nn], rdi
    mov rax, [rip+tg_np]
    mov [r14+8], eax
    mov dword ptr [r14+12], 0
    mov qword ptr [r14+16], 0
    mov rsi, r12                    # its parameters
    lea rdi, [rip+k_parameters]
    call js_get
    mov [rsp], rax
    mov rsi, rax
    lea rdi, [rip+k_properties]
    call js_get
    test rax, rax
    jz 30f
    cmp byte ptr [rax], '{'
    jne 30f
    mov rsi, rax
    call js_obj_first
10: test rax, rax
    jz 30f
    mov [rsp+8], rax                # a key
    cmp qword ptr [rip+tg_np], TG_PMAX
    jae 90f
    cmp dword ptr [r14+12], 64
    jae 90f
    mov r13, rax
    mov rsi, rax
    call str_end
    sub rax, r13
    cmp rax, 250
    jae 90f
    mov rdi, [rip+tg_nn]
    add rdi, rax
    cmp rdi, TG_NMAX
    ja 90f
    lea rdi, [rip+keybuf]           # the key as written, for js_is_str
    lea rsi, [r13+1]
    lea rcx, [rax-2]
    rep movsb
    mov byte ptr [rdi], 0
    mov r13, [rip+tg_np]            # r13 = the parameter's entry
    shl r13, 4
    lea r13, [r15+r13+TG_POFF]
    mov rax, [rip+tg_nn]
    mov [r13], eax
    lea rdi, [r15+rax+TG_NOFF]
    mov rsi, [rsp+8]
    call js_str
    sub rdi, r15
    sub rdi, TG_NOFF
    mov rax, rdi
    sub eax, [r13]
    mov [r13+4], eax
    mov [rip+tg_nn], rdi
    mov rsi, [rsp+8]                # its types
    call js_obj_val
    mov rsi, rax
    call ty_of_schema
    mov [r13+8], eax
    mov dword ptr [r13+12], 0
    mov rsi, [rsp]                  # required?
    lea rdi, [rip+k_required]
    call js_get
    mov rsi, rax
    call js_first
11: test rax, rax
    jz 13f
    mov [rsp+16], rax
    mov rsi, rax
    lea rdi, [rip+keybuf]
    call js_is_str
    je 12f
    mov rsi, [rsp+16]
    call js_next
    jmp 11b
12: mov dword ptr [r13+12], 1
    mov ecx, [r14+12]
    mov eax, 1
    shl rax, cl
    or [r14+16], rax
13: inc dword ptr [r14+12]
    inc qword ptr [rip+tg_np]
    mov rsi, [rsp+8]                # the next key
    call js_obj_val
    mov rsi, rax
    call js_obj_next
    jmp 10b
30: inc qword ptr [rip+tg_nt]
40: mov rsi, rbx
    call js_next
    mov rbx, rax
    jmp 2b
50: cmp qword ptr [rip+tg_nt], 0
    je 90f
    mov qword ptr [rip+tg_on], 1
    xor eax, eax
    cmp qword ptr [rip+tc_force], 0
    setne al
    mov [rip+tg_min], rax
    mov qword ptr [rip+tg_par], 1   # further calls, unless the request says otherwise
    mov rsi, [rip+body]
    lea rdi, [rip+k_parallel]
    call js_get
    test rax, rax
    jz 51f
    cmp byte ptr [rax], 'f'
    jne 51f
    mov qword ptr [rip+tg_par], 0
51: mov eax, [rip+id_im_end]
    mov [rip+jc_end1], rax
    mov eax, [rip+id_eot]
    mov [rip+jc_end2], rax
    mov eax, [rip+id_im_start]      # the special tokens are the last ids of the vocabulary
    .irp name, im_end, eot, think, ethink, tc, etc
    mov ecx, [rip+id_\name]
    cmp ecx, eax
    cmovb eax, ecx
    .endr
    mov [rip+jc_spec], rax
    call tg_reset
90: add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
99: ret

# Bit (see schema_type) of the type of the JSON value at rsi.  Clobbers nothing else.
kind_bit:
    mov al, [rsi]
    cmp al, '"'
    jne 1f
    mov eax, 64
    ret
1:  cmp al, '{'
    jne 2f
    mov eax, 2
    ret
2:  cmp al, '['
    jne 3f
    mov eax, 4
    ret
3:  cmp al, 't'
    je 4f
    cmp al, 'f'
    jne 5f
4:  mov eax, 16
    ret
5:  cmp al, 'n'
    jne 6f
    mov eax, 32
    ret
6:  mov eax, 8
    ret

# Bit of the type name in the JSON string at rsi (see schema_type), 0 for another value.
# Clobbers rax, rcx, rdx, rdi.
type_bit:
    lea rdx, [rip+ty_names]
1:  movzx eax, byte ptr [rdx]       # entries: bit, zero-terminated name
    test eax, eax
    jz 3f
    lea rdi, [rdx+1]
    push rax
    call js_is_str
    pop rax
    je 3f
2:  inc rdx                         # next entry
    cmp byte ptr [rdx], 0
    jne 2b
    inc rdx
    jmp 1b
3:  ret

# The model closed a tool call: parse the captured text
#   <function=NAME> <parameter=KEY> VALUE </parameter> ... </function>
# into a tool_calls object, send it (stream) and keep it for the final document.
tool_finish:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rsi, [rip+cap]
    mov rdx, [rip+cap_p]
    mov byte ptr [rdx], 0
    lea rdi, [rip+m_function]
    call mem_find
    test rax, rax
    jz 90f
    lea r12, [rax+10]               # name
    mov rbx, r12
1:  mov al, [rbx]
    test al, al
    jz 90f
    cmp al, '>'
    je 2f
    inc rbx
    jmp 1b
2:  mov r13, rbx
    sub r13, r12                    # name length
    inc rbx                         # cursor in the captured text
    mov r14, [rip+argj]
    mov byte ptr [r14], '{'
    inc r14
    xor r15d, r15d                  # parameters so far
3:  mov rsi, rbx
    mov rdx, [rip+cap_p]
    lea rdi, [rip+m_parameter]
    call mem_find
    test rax, rax
    jz 20f
    lea rsi, [rax+11]               # key
    lea rdi, [rip+keybuf]
    xor ecx, ecx
4:  mov al, [rsi]
    test al, al
    jz 20f
    cmp al, '>'
    je 5f
    cmp ecx, 250
    jae 41f
    mov [rdi+rcx], al
    inc ecx
41: inc rsi
    jmp 4b
5:  mov byte ptr [rdi+rcx], 0
    lea rbx, [rsi+1]                # value
    cmp byte ptr [rbx], 10
    jne 6f
    inc rbx
6:  mov rsi, rbx
    mov rdx, [rip+cap_p]
    lea rdi, [rip+m_eparameter]
    call mem_find
    test rax, rax
    jnz 7f
    mov rax, [rip+cap_p]
7:  push rax                        # where the scan continues
    cmp rax, rbx
    jbe 8f
    cmp byte ptr [rax-1], 10
    jne 8f
    dec rax
8:  push rax                        # end of the value
    movzx ecx, byte ptr [rax]
    push rcx
    mov byte ptr [rax], 0
    test r15, r15
    jz 9f
    mov byte ptr [r14], ','
    inc r14
9:  inc r15
    mov byte ptr [r14], '"'
    inc r14
    lea rsi, [rip+keybuf]
    call cstr_len
    mov rdi, r14
    call js_esc
    mov r14, rdi
    mov word ptr [r14], 0x3a22      # '":'
    add r14, 2
    call schema_type                # the value is sent as JSON when it is a JSON value
    mov [rip+ty_mask], eax          # of a type the schema allows, else as a string
    cmp eax, 64
    je 11f                          # the schema allows strings only
    mov rsi, rbx
    call js_valid
    test eax, eax
    jz 11f                          # not JSON
    mov edx, [rip+ty_mask]
    test edx, 64
    jz 100f                         # the schema allows no string: any JSON as it is
    cmp eax, 6
    je 11f                          # quoted text for a parameter that may be a string
    bt edx, eax
    jnc 11f
100:mov rsi, rbx
10: mov al, [rsi]
    test al, al
    jz 12f
    mov [r14], al
    inc rsi
    inc r14
    jmp 10b
11: mov byte ptr [r14], '"'
    inc r14
    mov rsi, rbx
    mov rdx, [rsp+8]
    sub rdx, rbx
    mov rdi, r14
    call js_esc
    mov r14, rdi
    mov byte ptr [r14], '"'
    inc r14
12: pop rcx
    pop rax
    mov [rax], cl
    pop rbx
    add rbx, 12                     # after "</parameter>" (or past the end)
    cmp rbx, [rip+cap_p]
    jb 3b
20: mov byte ptr [r14], '}'
    inc r14
    mov rbx, [rip+tmp]              # the object without its braces, in tmp
    mov rdi, rbx
    lea rsi, [rip+j_tc_id]
    call cpy_cstr
    mov rax, [rip+call_ctr]
    inc rax
    mov [rip+call_ctr], rax
    add rax, [rip+created]
    call fmt_u64
    lea rsi, [rip+j_tc_fn]
    call cpy_cstr
    mov rsi, r12
    mov rdx, r13
    call js_esc
    lea rsi, [rip+j_tc_args]
    call cpy_cstr
    mov rsi, [rip+argj]
    mov rdx, r14
    sub rdx, rsi
    call js_esc
    mov word ptr [rdi], 0x7d22      # '"}'
    add rdi, 2
    mov r14, rdi                    # end of the text in tmp
    cmp qword ptr [rip+f_stream], 0
    je 21f
    call sse_begin
    lea rsi, [rip+lit30]
    call rb_cstr
    mov rax, [rip+n_tc]
    call rb_u64
    lea rsi, [rip+lit31]
    call rb_cstr
    mov rsi, rbx
    mov rdx, r14
    sub rdx, rbx
    call rb_mem
    lea rsi, [rip+lit32]
    call rb_cstr
    xor esi, esi
    call sse_end
21: mov rdi, [rip+tc_p]
    cmp qword ptr [rip+n_tc], 0
    je 22f
    mov byte ptr [rdi], ','
    inc rdi
22: mov byte ptr [rdi], '{'
    inc rdi
    mov rsi, rbx
    mov rcx, r14
    sub rcx, rbx
    rep movsb
    mov byte ptr [rdi], '}'
    inc rdi
    mov [rip+tc_p], rdi
    inc qword ptr [rip+n_tc]
    jmp 99f
90: mov rsi, [rip+cap]              # not a call after all: plain content
    mov rcx, [rip+cap_p]
    sub rcx, rsi
    mov rdi, [rip+ct_p]
    rep movsb
    mov [rip+ct_p], rdi
99: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# Copy a zero-terminated string from rsi to rdi (rdi advances).
cpy_cstr:
1:  mov al, [rsi]
    test al, al
    jz 2f
    mov [rdi], al
    inc rsi
    inc rdi
    jmp 1b
2:  ret

# One generated token (eax): content, tool-call text, or a tag that is left out.
take_token:
    call tk_pre                     # cmp eax, [rip+id_tc], unless the token is reasoning (D83)
    nop
    jne 1f
    call flush_content
    mov qword ptr [rip+in_tool], 1
    mov qword ptr [rip+ex_t0], 0
    mov qword ptr [rip+ex_tk], 0
    mov rax, [rip+cap]
    mov [rip+cap_p], rax
    ret
1:  cmp eax, [rip+id_etc]
    jne 2f
    cmp qword ptr [rip+in_tool], 0
    je 9f
    mov qword ptr [rip+in_tool], 0
    jmp tool_finish
2:  cmp eax, [rip+id_think]
    je 9f
    cmp eax, [rip+id_ethink]
    je 9f
    mov edi, eax
    call tok_piece
    mov rsi, rax
    mov rcx, rdx
    cmp qword ptr [rip+in_tool], 0
    je 3f
    mov rdi, [rip+cap_p]
    mov rax, rdi
    sub rax, [rip+cap]
    add rax, rcx
    cmp rax, BUF_SMALL-16
    jae 9f
    rep movsb
    mov [rip+cap_p], rdi
    ret
3:  cmp qword ptr [rip+n_tc], 0     # white space between tool calls is not content
    je 5f
    xor eax, eax
4:  cmp rax, rcx
    jae 9f
    cmp byte ptr [rsi+rax], ' '
    ja 5f
    inc rax
    jmp 4b
5:  mov rdi, [rip+ct_p]
    mov rax, rdi
    sub rax, [rip+content]
    add rax, rcx
    cmp rax, BUF_BIG-16
    jae 9f
    rep movsb
    mov [rip+ct_p], rdi
    call stop_find
    jmp flush_content
9:  ret

# A stop string in the content?  Then the content ends before it (only what was not sent
# is looked at: stop_hold keeps that much back).  Clobbers rax, rcx, rdx, rsi, rdi, r8, r9.
stop_find:
    xor r8d, r8d
1:  lea rax, [rip+stop_len]
    mov rcx, [rax+r8*8]
    test rcx, rcx
    jz 5f
    mov r9, r8
    shl r9, 8
    lea rdi, [rip+stop_s]
    add rdi, r9                     # the string, rcx bytes
    mov rsi, [rip+ct_sent]
2:  lea rax, [rsi+rcx]
    cmp rax, [rip+ct_p]
    ja 5f
    xor edx, edx
3:  cmp rdx, rcx
    jae 4f
    mov al, [rsi+rdx]
    cmp al, [rdi+rdx]
    jne 31f
    inc rdx
    jmp 3b
31: inc rsi
    jmp 2b
4:  mov [rip+ct_p], rsi
    mov qword ptr [rip+stop_hit], 1
    mov qword ptr [rip+stop_hold], 0
    ret
5:  inc r8
    cmp r8, STOP_N
    jb 1b
    ret

# "stop" of the request: a string or an array of strings; the first STOP_N that are not
# empty and shorter than STOP_L bytes are used.  Clobbers all caller-saved registers.
req_stop:
    push rbx
    push r12
    push r13
    xor eax, eax
    mov [rip+stop_hit], rax
    mov [rip+stop_hold], rax
    lea rdi, [rip+stop_len]
    mov ecx, STOP_N
    rep stosq
    mov rsi, [rip+body]
    lea rdi, [rip+k_stop]
    call js_get
    test rax, rax
    jz 9f
    xor r12d, r12d
    xor r13d, r13d                  # 1: an array
    mov rbx, rax
    cmp byte ptr [rax], '"'
    je 2f
    mov r13d, 1
    mov rsi, rax
    call js_first
    mov rbx, rax
1:  test rbx, rbx
    jz 9f
    cmp byte ptr [rbx], '"'
    jne 3f
2:  mov rsi, rbx                    # one string: is it short enough as written?
    call js_skip
    sub rax, rbx
    cmp rax, STOP_L
    jae 3f
    mov rdi, r12
    shl rdi, 8
    lea rax, [rip+stop_s]
    add rdi, rax
    push rdi
    mov rsi, rbx
    call js_str
    pop rax
    sub rdi, rax
    jz 3f
    lea rcx, [rip+stop_len]
    mov [rcx+r12*8], rdi
    dec rdi
    cmp rdi, [rip+stop_hold]
    jbe 21f
    mov [rip+stop_hold], rdi
21: inc r12
    cmp r12, STOP_N
    jae 9f
3:  test r13d, r13d
    jz 9f
    mov rsi, rbx
    call js_next
    mov rbx, rax
    jmp 1b
9:  pop r13
    pop r12
    pop rbx
    ret

# "tool_choice" of the request.  "none": the request is treated as one without tools (its
# "tools" key is made unreadable).  "required", or a function by name: the answer is made
# to begin with a tool call (force_tool).  Clobbers all caller-saved registers.
# "response_format" of the request: with the type "json_object" or "json_schema" the
# answer is one JSON object (jc_on in gen.s; a schema is not looked at).  Then the model
# cannot open a tool call either.  Clobbers all caller-saved registers.
req_format:
    mov qword ptr [rip+jc_on], 0
    mov rsi, [rip+body]
    lea rdi, [rip+k_format]
    call js_get
    test rax, rax
    jz 9f
    cmp byte ptr [rax], '{'
    jne 9f
    mov rsi, rax
    lea rdi, [rip+k_type]
    call js_get
    test rax, rax
    jz 9f
    push rax
    mov rsi, rax
    lea rdi, [rip+v_json_object]
    call js_is_str
    pop rsi
    je 1f
    lea rdi, [rip+v_json_schema]
    call js_is_str
    jne 9f
1:  mov qword ptr [rip+jc_on], 1
    mov eax, [rip+id_im_end]
    mov [rip+jc_end1], rax
    mov eax, [rip+id_eot]
    mov [rip+jc_end2], rax
    mov eax, [rip+id_im_start]      # the special tokens are the last ids of the vocabulary
    .irp name, im_end, eot, think, ethink, tc, etc
    mov ecx, [rip+id_\name]
    cmp ecx, eax
    cmovb eax, ecx
    .endr
    mov [rip+jc_spec], rax
    call jc_reset
9:  ret

req_tool_choice:
    mov qword ptr [rip+tc_force], 0
    mov qword ptr [rip+ban_id], -1
    mov rsi, [rip+body]
    lea rdi, [rip+k_tool_choice]
    call js_get
    test rax, rax
    jz 9f
    mov rsi, rax
    lea rdi, [rip+v_none]
    call js_is_str
    jne 2f
    mov rsi, [rip+body]
    lea rdi, [rip+k_tools]
    call js_get
    test rax, rax
    jz 8f
1:  dec rax                         # back to the key: its first letter becomes another
    cmp dword ptr [rax], 0x6c6f6f74 # "tool"
    jne 1b
    mov byte ptr [rax], 'x'
8:  mov eax, [rip+id_tc]            # and the model cannot open a call
    mov [rip+ban_id], rax
    ret
2:  lea rdi, [rip+v_required]
    call js_is_str
    jne 3f
    mov qword ptr [rip+tc_force], 1
    ret
3:  cmp byte ptr [rsi], '{'
    jne 9f
    mov qword ptr [rip+tc_force], 2
9:  ret

# After the prompt is tokenized: with tool_choice "required" the token <tool_call> is put
# behind the prompt, with a named function also "\n<function=NAME>\n", so that the model
# continues a tool call; the text is in the capture buffer as if the model had written it.
# Without a tool list nothing is done.  Clobbers all caller-saved registers.
force_tool:
    cmp qword ptr [rip+tc_force], 0
    je 9f
    mov rsi, [rip+body]
    lea rdi, [rip+k_tools]
    call js_get
    test rax, rax
    jz 9f
    mov rax, [rip+n_ids]
    cmp rax, MAX_CTX-80
    jae 9f
    mov rcx, [rip+ids]
    mov edx, [rip+id_tc]
    mov [rcx+rax*4], edx
    inc rax
    mov [rip+n_ids], rax
    mov qword ptr [rip+in_tool], 1
    mov qword ptr [rip+ex_t0], 0
    mov qword ptr [rip+ex_tk], 0
    mov rax, [rip+cap]
    mov [rip+cap_p], rax
    mov edi, 1                      # the grammar of the calls starts after <tool_call>
    call tg_forced
    cmp qword ptr [rip+tc_force], 2
    jne 9f
    mov rsi, [rip+body]
    lea rdi, [rip+k_tool_choice]
    call js_get
    mov rsi, rax
    lea rdi, [rip+k_function]
    call js_get
    test rax, rax
    jz 9f
    mov rsi, rax
    lea rdi, [rip+k_name]
    call js_get
    test rax, rax
    jz 9f
    cmp byte ptr [rax], '"'
    jne 9f
    push rbx
    mov rbx, rax
    mov rdi, [rip+cap]              # "\n<function=" NAME ">\n"
    lea rsi, [rip+ex_start]
    call cpy_cstr
    mov rsi, rbx
    call js_skip
    sub rax, rbx
    cmp rax, 200
    jae 8f
    mov rsi, rbx
    call js_str
    mov word ptr [rdi], 0x0a3e      # ">\n"
    add rdi, 2
    mov [rip+cap_p], rdi
    mov rsi, [rip+cap]
    mov rdx, rdi
    sub rdx, rsi
    mov rdi, [rip+n_ids]
    shl rdi, 2
    add rdi, [rip+ids]
    mov ecx, 64
    call tok_encode
    add [rip+n_ids], rax
    mov edi, 2                      # and after the line that names the function
    call tg_forced
8:  pop rbx
9:  ret

# ---- drafts for the frame of a tool call ----
# While the model writes a tool call, most of what is not a value is fixed by the tool list
# of the request: "\n<function=", the rest of a name once only one tool can be meant, the
# next required parameter, the closing tags.  tool_expect writes that text for the call
# as far as it is written (cap .. cap_p) and hands its tokens to gen_next (ext_ids), which
# offers them as drafts if the model's next token is the first of them.  The model verifies
# every one, so a wrong guess costs a pass and changes nothing.
# Clobbers all caller-saved registers.
tool_expect:
    mov qword ptr [rip+ext_n], 0
    cmp qword ptr [rip+in_tool], 0
    je 99f
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rbx, [rip+cap]
    mov r12, [rip+cap_p]
    lea r15, [rip+ex_buf]           # the expected text
    xor r14d, r14d                  # 1: the token </tool_call> follows it
    lea rdi, [rip+m_function]       # the last "<function=" of the call
    call ex_last
    test rax, rax
    jnz 10f
    mov rcx, r12                    # none yet: the call must begin "\n<function="
    sub rcx, rbx
    cmp rcx, 11
    ja 90f
    lea rsi, [rip+ex_start]
    xor eax, eax
1:  cmp rax, rcx
    jae 2f
    mov dl, [rbx+rax]
    cmp dl, [rsi+rax]
    jne 90f
    inc rax
    jmp 1b
2:  lea rsi, [rsi+rcx]
    call ex_cat
    jmp 80f
10: lea r13, [rax+10]               # r13 = start of the name
    mov rax, r13
11: cmp rax, r12
    jae 20f
    cmp byte ptr [rax], '>'
    je 30f
    inc rax
    jmp 11b
20: mov rdx, r12                    # the name is not finished: the one tool it can be
    sub rdx, r13
    xor r8d, r8d                    # tools whose name starts with it
    call ex_tools
    test rax, rax
    jz 90f
21: push rax
    push rdx
    mov rsi, rax
    call ex_name
    pop rdx
    test rax, rax
    jz 23f
    mov rcx, r12
    sub rcx, r13
    cmp rsi, rcx                    # rsi = length of the tool's name
    jb 23f
    xor edi, edi
22: cmp rdi, rcx
    jae 24f
    mov r9b, [rax+rdi]
    cmp r9b, [r13+rdi]
    jne 23f
    inc rdi
    jmp 22b
24: inc r8
    mov r10, [rsp]                  # the tool
    lea r11, [rax+rcx]              # the rest of its name
    mov r9, rsi
    sub r9, rcx
23: pop rsi
    call js_next
    test rax, rax
    jnz 21b
    cmp r8, 1
    jne 90f
    mov rsi, r11
    mov rcx, r9
    call ex_catn
    lea rsi, [rip+ex_gtnl]
    call ex_cat
    mov r13, r10
    jmp 50f
30: mov r9, rax                     # r9 = the '>' after the name: the tool of that name,
    cmp rax, [rip+ex_tk]            # looked up once for a call (the search went through
    jne 300f                        # the request document for every token of the call)
    mov r13, [rip+ex_tt]
    jmp 340f
300:call ex_tools
    test rax, rax
    jz 90f
31: push rax
    mov rsi, rax
    call ex_name
    test rax, rax
    jz 33f
    mov rcx, r9
    sub rcx, r13
    cmp rsi, rcx
    jne 33f
    xor edi, edi
32: cmp rdi, rcx
    jae 34f
    mov dl, [rax+rdi]
    cmp dl, [r13+rdi]
    jne 33f
    inc rdi
    jmp 32b
33: pop rsi
    call js_next
    test rax, rax
    jnz 31b
    jmp 90f
34: pop r13                         # r13 = the tool; where does the text stand?
    mov [rip+ex_tk], r9
    mov [rip+ex_tt], r13
340:lea rax, [r9+1]
    cmp rax, r12
    jne 35f
    lea rsi, [rip+ex_nl]            # "<function=NAME>"
    call ex_cat
    jmp 50f
35: lea rax, [r9+2]
    cmp rax, r12
    jne 36f
    cmp byte ptr [r9+1], 10         # "<function=NAME>\n"
    je 50f
36: lea rdi, [rip+ex_epar]
    call ex_ends
    jne 37f
    lea rsi, [rip+ex_nl]            # "... </parameter>"
    call ex_cat
    jmp 50f
37: lea rdi, [rip+ex_eparnl]
    call ex_ends
    je 50f                          # "... </parameter>\n"
    lea rdi, [rip+ex_efun]
    call ex_ends
    jne 38f
    lea rsi, [rip+ex_nl]            # "... </function>"
    call ex_cat
    mov r14d, 1
    jmp 80f
38: lea rdi, [rip+ex_efunnl]
    call ex_ends
    jne 90f
    mov r14d, 1                     # "... </function>\n"
    jmp 80f
50: lea rdi, [rip+k_function]       # the next parameter: the first required one of the tool
    mov rsi, r13                    # (r13) that the call does not have yet, else the end
    call js_get
    test rax, rax
    jz 60f
    mov rsi, rax
    lea rdi, [rip+k_parameters]
    call js_get
    test rax, rax
    jz 60f
    mov rsi, rax
    lea rdi, [rip+k_required]
    call js_get
    test rax, rax
    jz 60f
    mov rsi, rax
    call js_first
51: test rax, rax
    jz 60f
    cmp byte ptr [rax], '"'
    jne 60f
    push rax
    lea r8, [rax+1]                 # the name, to its closing quote
    xor r9d, r9d
52: mov dl, [r8+r9]
    cmp dl, '"'
    je 53f
    cmp dl, '\\'
    je 59f
    test dl, dl
    jz 59f
    inc r9
    cmp r9, 200
    jb 52b
    jmp 59f
53: lea rdi, [rip+ex_key]           # "<parameter=NAME>" already in the call?
    lea rsi, [rip+m_parameter]
    xor ecx, ecx
54: mov al, [rsi+rcx]
    test al, al
    jz 55f
    mov [rdi+rcx], al
    inc rcx
    jmp 54b
55: xor eax, eax
56: cmp rax, r9
    jae 57f
    mov dl, [r8+rax]
    mov [rdi+rcx], dl
    inc rcx
    inc rax
    jmp 56b
57: mov word ptr [rdi+rcx], '>'
    call ex_last
    test rax, rax
    jz 58f
    pop rsi
    call js_next
    jmp 51b
58: pop rax
    lea rsi, [rip+ex_key]
    call ex_cat
    lea rsi, [rip+ex_nl]
    call ex_cat
    jmp 80f
59: pop rax
    jmp 90f
60: lea rsi, [rip+ex_efunnl]        # no required parameter is left
    call ex_cat
    mov r14d, 1
80: lea rsi, [rip+ex_buf]           # the tokens of the expected text
    mov rdx, r15
    sub rdx, rsi
    xor eax, eax
    test rdx, rdx
    jz 81f
    lea rdi, [rip+ext_ids]
    mov ecx, 48
    call tok_encode
81: test r14d, r14d
    jz 82f
    lea rcx, [rip+ext_ids]
    mov edx, [rip+id_etc]
    mov [rcx+rax*4], edx
    inc rax
82: mov [rip+ext_n], rax
90: pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
99: ret

# Append the zero-terminated text rsi (ex_cat) or rcx bytes at rsi (ex_catn) to the
# expected text (r15), as far as its buffer goes.  Clobbers rax, rcx, rsi.
ex_cat:
    xor ecx, ecx
1:  cmp byte ptr [rsi+rcx], 0
    je ex_catn
    inc rcx
    jmp 1b
ex_catn:
    lea rax, [rip+ex_buf+400]
1:  test rcx, rcx
    jz 2f
    cmp r15, rax
    jae 2f
    mov al, [rsi]
    mov [r15], al
    lea rax, [rip+ex_buf+400]
    inc rsi
    inc r15
    dec rcx
    jmp 1b
2:  ret

# The last place of the zero-terminated text rdi in the call (rbx .. r12) -> rax, or 0.
# Clobbers rcx, rdx, rsi.
ex_last:
    xor ecx, ecx
1:  cmp byte ptr [rdi+rcx], 0
    je 2f
    inc rcx
    jmp 1b
2:  mov rax, r12
    sub rax, rcx
3:  cmp rax, rbx
    jb 6f
    xor esi, esi
4:  cmp rsi, rcx
    jae 7f
    mov dl, [rax+rsi]
    cmp dl, [rdi+rsi]
    jne 5f
    inc rsi
    jmp 4b
5:  dec rax
    jmp 3b
6:  xor eax, eax
7:  ret

# ZF set when the call (rbx .. r12) ends with the zero-terminated text rdi.
# Clobbers rax, rcx, rdx, rsi.
ex_ends:
    call ex_last
    test rax, rax
    jz 1f
    xor ecx, ecx
2:  cmp byte ptr [rdi+rcx], 0
    je 3f
    inc rcx
    jmp 2b
3:  add rax, rcx
    cmp rax, r12
    ret
1:  or eax, 1                       # clears ZF
    ret

# The first tool of the request -> rax (an element of "tools"), or 0.  Clobbers rcx, rdx,
# rsi, rdi, r8 is kept.
ex_tools:
    mov rax, [rip+ex_t0]
    test rax, rax
    jnz 2f
    push r8
    push r9
    mov rsi, [rip+body]
    lea rdi, [rip+k_tools]
    call js_get
    test rax, rax
    jz 1f
    mov rsi, rax
    call js_first
1:  pop r9
    pop r8
    mov [rip+ex_t0], rax
2:  ret

# The name of the tool at rsi -> rax = its first character, rsi = its length; rax = 0 when
# there is none that can be compared as it is written.  Clobbers rcx, rdx, rdi; r8, r9 kept.
ex_name:
    push r8
    push r9
    lea rdi, [rip+k_function]
    call js_get
    test rax, rax
    jz 3f
    mov rsi, rax
    lea rdi, [rip+k_name]
    call js_get
    test rax, rax
    jz 3f
    cmp byte ptr [rax], '"'
    jne 2f
    inc rax
    xor esi, esi
1:  mov dl, [rax+rsi]
    cmp dl, '"'
    je 3f
    cmp dl, '\\'
    je 2f
    test dl, dl
    jz 2f
    inc rsi
    cmp rsi, 200
    jb 1b
2:  xor eax, eax
3:  pop r9
    pop r8
    ret

# For tests: render the prompt of the request document at rdi -> rax = start, rdx = end
# of the rendered prompt (text, and 0xff + u32 for a special token); empty when it is too
# long.  Clobbers all caller-saved registers.
chat_render:
    push r15
    mov [rip+body], rdi
    call render_think
    mov rax, [rip+pbuf]
    mov rdx, r15
    cmp qword ptr [rip+pb_over], 0
    je 1f
    mov rdx, rax
1:  pop r15
    ret

# For tests: the tool_calls element for the text the model wrote between <tool_call> and
# </tool_call>.  rdi = request document (its tools give the types), rsi = text,
# rdx = its length -> rax = start, rdx = end of the element; empty when the text is not a
# call.  Clobbers all caller-saved registers.
chat_toolcall:
    mov [rip+body], rdi
    mov rdi, [rip+cap]
    mov rcx, rdx
    cmp rcx, BUF_SMALL-16
    jb 1f
    mov ecx, BUF_SMALL-16
1:  rep movsb
    mov [rip+cap_p], rdi
    xor eax, eax
    mov [rip+n_tc], rax
    mov [rip+f_stream], rax
    mov [rip+call_ctr], rax
    mov [rip+created], rax
    mov rax, [rip+tcall]
    mov [rip+tc_p], rax
    mov rax, [rip+content]
    mov [rip+ct_p], rax
    call tool_finish
    mov rax, [rip+tcall]
    mov rdx, [rip+tc_p]
    ret

# Read one sampling number of the request.  rdi = key -> CF clear and xmm0 (float) when
# the request has it as a number.
req_num:
    mov rsi, [rip+body]
    call js_get
    test rax, rax
    jz 1f
    mov rsi, rax
    mov al, [rsi]
    cmp al, '-'
    je 2f
    sub al, '0'
    cmp al, 9
    ja 1f
2:  call js_num
    vcvtsd2ss xmm0, xmm0, xmm0
    clc
    ret
1:  stc
    ret

# Answer a chat completion request.  rdi = the request document ('{', zero-terminated).
# Sends everything to the client socket.  Clobbers all caller-saved registers.
chat_complete:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [rip+body], rdi
    call now_ms
    mov [rip+t_start], rax
    mov eax, 201                    # time
    xor edi, edi
    syscall
    call rq_start                   # mov [rip+created], rax; a request that gave way keeps the first (zserve.s)
    .byte 0x66, 0x90
    xor eax, eax
    mov [rip+in_tool], rax
    mov [rip+n_tc], rax
    mov [rip+n_new], rax
    mov [rip+client_gone], rax
    mov rax, [rip+content]
    mov [rip+ct_p], rax
    mov [rip+ct_sent], rax
    mov rax, [rip+tcall]
    mov [rip+tc_p], rax
    call rb_reset
    # sampling settings: defaults, then the request
    vmovss xmm0, [rip+def_temp]
    vmovss [rip+smp_temp], xmm0
    vmovss xmm0, [rip+def_top_p]
    vmovss [rip+smp_top_p], xmm0
    vmovss xmm0, [rip+def_min_p]
    vmovss [rip+smp_min_p], xmm0
    mov eax, [rip+def_top_k]
    mov [rip+smp_top_k], eax
    lea rdi, [rip+k_temperature]
    call req_num
    jc 1f
    vmovss [rip+smp_temp], xmm0
1:  lea rdi, [rip+k_top_p]
    call req_num
    jc 2f
    vmovss [rip+smp_top_p], xmm0
2:  lea rdi, [rip+k_min_p]
    call req_num
    jc 3f
    vmovss [rip+smp_min_p], xmm0
3:  lea rdi, [rip+k_top_k]
    call req_num
    jc 4f
    vcvttss2si eax, xmm0
    mov [rip+smp_top_k], eax
4:  mov rsi, [rip+body]             # the seed as an integer, all of its digits
    lea rdi, [rip+k_seed]
    call js_get
    test rax, rax
    jz 5f
    mov rsi, rax
    mov al, [rsi]
    cmp al, '-'
    je 41f
    sub al, '0'
    cmp al, 9
    ja 5f
41: call js_num
    vcvttsd2si rax, xmm0
    mov rcx, 0x9e3779b97f4a7c15
    imul rax, rcx
    or rax, 1
    mov [rip+rng], rax
5:  mov qword ptr [rip+max_new], MAX_CTX
    lea rdi, [rip+k_max_tokens]
    call req_num
    jnc 6f
    lea rdi, [rip+k_max_completion_tokens]
    call req_num
    jc 7f
6:  vcvttss2si rax, xmm0
    test rax, rax
    jle 7f
    mov [rip+max_new], rax
7:  call req_stop
    call req_tool_choice
    call req_think                  # req_format, then the reasoning effort (D83)
    # Only explicit top-level effort none selects the Hermes fast default.
    # Missing effort and explicit temperatures keep standard API behaviour.
    cmp dword ptr [rip+gn_code], 2
    jne .Lchat_temp_ready
    cmp dword ptr [rip+th_eff], 0
    jne .Lchat_temp_ready
    mov rsi, [rip+body]
    lea rdi, [rip+k_effort]
    call js_get
    test rax, rax
    jz .Lchat_temp_ready
    mov rsi, rax
    lea rdi, [rip+v_none]
    call js_is_str
    jne .Lchat_temp_ready
    lea rdi, [rip+k_temperature]
    call req_num
    jnc .Lchat_temp_ready
    mov dword ptr [rip+smp_temp], 0
.Lchat_temp_ready:
    call tg_build
    mov qword ptr [rip+f_stream], 0
    mov rsi, [rip+body]
    lea rdi, [rip+k_stream]
    call js_get
    test rax, rax
    jz 8f
    cmp byte ptr [rax], 't'
    jne 8f
    mov qword ptr [rip+f_stream], 1
8:  mov qword ptr [rip+f_usage], 0
    mov rsi, [rip+body]
    lea rdi, [rip+k_stream_options]
    call js_get
    mov rsi, rax
    lea rdi, [rip+k_include_usage]
    call js_get
    test rax, rax
    jz 9f
    cmp byte ptr [rax], 't'
    jne 9f
    mov qword ptr [rip+f_usage], 1
9:  # the prompt
    mov rsi, [rip+body]
    lea rdi, [rip+k_messages]
    call js_get
    test rax, rax
    jz .Lnomsg
    cmp byte ptr [rax], '['
    jne .Lnomsg
    call render_prompt
    cmp qword ptr [rip+pb_over], 0
    jne .Ltoolong
    call lang_prime
    call prompt_tokens
    call force_tool
    mov qword ptr [rip+keep_dirty], 1   # the sequences change: see -K
    mov rax, [rip+n_ids]
    cmp rax, MAX_CTX-1
    jae .Ltoolong
    mov qword ptr [rip+n_resumed], 0
100:mov rax, [rip+n_ids]
    mov rsi, [rip+ids]              # tokens the sequence already holds
    lea rdi, [rip+seq]
    mov rcx, [rip+seq_n]
    cmp rcx, rax
    cmova rcx, rax
    xor ebx, ebx
10: cmp rbx, rcx
    jae 101f
    mov edx, [rsi+rbx*4]
    cmp edx, [rdi+rbx*4]
    jne 101f
    inc rbx
    jmp 10b
101:mov rsi, [rip+ids]              # a prompt of another conversation: the current sequence
    mov rdx, [rip+n_ids]            # is kept, and a kept one that the prompt continues comes
    mov rcx, rbx                    # back (park_switch in gen.s),
    call sv_switch                  # ... or that of the other fiber, after a wait (zserve.s)
    test rax, rax
    jz 11f
    mov rax, [rip+park_resumed]
    mov [rip+n_resumed], rax
    # park_load restored any available prompt-end logits.
    jmp 100b
11: mov [rip+n_shared], rbx
    call rq_save                    # req_save, once a request (zserve.s)
    mov rdi, [rip+ids]              # the draft head takes up the prompt's tokens (D57)
    mov rsi, [rip+n_ids]
    call mtp_follow
    xor r12d, r12d                  # a prompt that parts from the sequence inside it, after
    cmp rbx, [rip+seq_n]            # PIN_MIN tokens and before its own end: a new
    jae 110f                        # conversation that shares the beginning of an earlier
    cmp rbx, [rip+n_ids]            # one. Save the exact common prefix for later turns.
    jae 110f
    cmp rbx, PIN_MIN
    jb 110f
    lea r12, [rbx-PIN_BACK]
110:cmp rbx, [rip+seq_n]           # the cache must be a prefix of the prompt ...
    jne 12f
    cmp rbx, [rip+n_ids]            # ... and when it is all of it, its logits must be there
    jb 13f
    cmp qword ptr [rip+cur_logits], 0
    jne 13f
12: mov rdi, rbx                    # else back to a checkpoint inside the common part,
    mov rax, [rip+n_ids]            # leaving at least one token to process ...
    cmp rbx, rax
    jne 121f
    cmp rbx, [rip+pe_pos]           # ... unless this is the prompt of the last request
    je 122f                         # again: the logits of its end were kept
121:dec rax
    cmp rdi, rax
    cmova rdi, rax
122:call gen_rewind
    mov rbx, rax
    cmp rbx, [rip+n_ids]
    jne 13f
    mov rax, [rip+pe_logits]
    mov [rip+cur_logits], rax
13: call rq_cached                  # mov [rip+n_cached], rbx; without a request's own work (zserve.s)
    .byte 0x66, 0x90
    mov qword ptr [rip+pe_pos], 0   # the kept logits belong to the sequence as it was
    test r12, r12
    jnz .Lpin_found
    # The template emits tools before the system message. Find the first
    # substantial boundary beyond the restored prefix, even on a partial hit.
    mov rcx, [rip+n_ids]
    cmp rcx, 256
    jbe 131f
    mov rsi, [rip+ids]
    mov eax, [rip+id_im_start]
    mov r12d, 256
.Lpin_scan:
    cmp [rsi+r12*4], eax
    je .Lpin_boundary
    inc r12
    cmp r12, rcx
    jb .Lpin_scan
    jmp 131f
.Lpin_boundary:
    cmp r12, rbx
    jbe 131f
    sub rcx, r12
    cmp rcx, 10                     # skip the final generation marker
    jb 131f
.Lpin_found:
    cmp rbx, r12                    # the cache went back to a point after it: that
    ja 133f                         # checkpoint is pinned instead
    mov rsi, [rip+ids]              # the prompt up to that point, a checkpoint there, pinned
    lea rsi, [rsi+rbx*4]            # (ck_pin in gen.s), then the rest
    mov rdx, r12
    sub rdx, rbx
    jz 132f
    call gen_feed
    cmp rax, 1
    je .Lgone
132:call ck_take
    call ck_pin
    mov rbx, r12
    jmp 131f
133:call ck_pin
131:mov rsi, [rip+ids]
    lea rsi, [rsi+rbx*4]
    mov rdx, [rip+n_ids]
    sub rdx, rbx
    jz 14f
    call gen_feed
    cmp rax, 1
    je .Lgone                       # the client left while the prompt was processed
14: call ck_end                     # the end of the prompt: where the next request most likely continues or parts
    mov rsi, [rip+cur_logits]       # and its logits, for the same prompt asked again
    mov rdi, [rip+pe_logits]
    cmp rsi, rdi
    je 141f
    mov rcx, [rip+n_vocab]
    rep movsd
141:mov rax, [rip+n_ids]
    mov [rip+pe_pos], rax
    call now_ms
    mov [rip+t_prompt], rax
    cmp qword ptr [rip+f_stream], 0
    je 15f
    lea rsi, [rip+lit33]
    call ka_head                    # rb_cstr, unless the head was sent before (zserve.s)
    call sse_begin
    lea rsi, [rip+lit34]
    call rb_cstr
    xor esi, esi
    call sse_end
15: lea rax, [rip+fr_length]
    mov [rip+finish], rax
    call gen_begin
16: mov rax, [rip+n_new]            # generation
    cmp rax, [rip+max_new]
    jae 19f
    mov rax, [rip+ct_p]             # the answer buffers have an end too
    sub rax, [rip+content]
    cmp rax, OUT_MAX
    jae 19f
    mov rax, [rip+tc_p]
    sub rax, [rip+tcall]
    cmp rax, OUT_MAX
    jae 19f
    call tool_expect
    mov edi, [rip+id_im_end]
    mov esi, [rip+id_eot]
    call gen_next
    cmp rax, -1
    je 19f                          # context full
    cmp eax, [rip+id_im_end]
    je 18f
    cmp eax, [rip+id_eot]
    je 18f
    inc qword ptr [rip+n_new]
    call take_token
    cmp qword ptr [rip+stop_hit], 0
    jne 18f
    call client_check               # nobody to answer: stop
    test rax, rax
    jz 16b
    jmp 19f
18: lea rax, [rip+fr_stop]
    mov [rip+finish], rax
19: cmp qword ptr [rip+in_tool], 0  # an unclosed tool call is closed here
    je 20f
    mov qword ptr [rip+in_tool], 0
    call tool_finish
20: cmp qword ptr [rip+n_tc], 0
    je 21f
    lea rax, [rip+fr_tool_calls]
    mov [rip+finish], rax
21: call gen_done                   # stop_hold 0; no content when the answer ended in its reasoning (D83)
    .skip 6, 0x90
    cmp qword ptr [rip+f_stream], 0
    je 30f
    call flush_content
    call sse_begin
    mov rsi, [rip+finish]
    call sse_end
    cmp qword ptr [rip+f_usage], 0
    je 22f
    lea rsi, [rip+lit35]
    call rb_cstr
    mov rax, [rip+created]
    call rb_u64
    lea rsi, [rip+lit36]
    call rb_cstr
    call rb_usage
    lea rsi, [rip+lit37]
    call rb_cstr
22: lea rsi, [rip+lit38]
    call rb_cstr
    call rb_send
    jmp .Ldone
30: lea rsi, [rip+lit39]
    call rb_cstr
    mov rax, [rip+created]
    call rb_u64
    lea rsi, [rip+lit40]
    call rb_cstr
    mov rsi, [rip+ct_split]         # the content: behind the reasoning
    mov rdx, [rip+ct_p]
    call utf8_cut                   # an answer cut inside a character ends before it
    sub rdx, rsi
    jnz 31f
    cmp qword ptr [rip+n_tc], 0
    je 31f
    lea rsi, [rip+lit41]
    call rb_cstr
    jmp 32f
31: push rsi
    push rdx
    lea rsi, [rip+lit42]
    call rb_cstr
    pop rdx
    pop rsi
    call rb_esc
    lea rsi, [rip+lit43]
    call rb_cstr
32: cmp qword ptr [rip+n_tc], 0
    je 33f
    lea rsi, [rip+lit44]
    call rb_cstr
    mov rsi, [rip+tcall]
    mov rdx, [rip+tc_p]
    sub rdx, rsi
    call rb_mem
    lea rsi, [rip+lit45]
    call rb_cstr
33: call rb_tail                    # the reasoning, then lit46 (D83)
    .skip 7, 0x90
    mov rsi, [rip+finish]
    call rb_cstr
    lea rsi, [rip+lit47]
    call rb_cstr
    call rb_usage
    lea rsi, [rip+lit48]
    call rb_cstr
    lea rdi, [rip+st_200]
    call http_reply
    jmp .Ldone
.Lgone:
    cmp qword ptr [rip+yielded], 0  # it gave way (feed_check in http.s) and runs again: no
    jne 1f                          # log line yet
    call now_ms
    mov [rip+t_prompt], rax
.Ldone:
    call log_request
1:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.Lnomsg:
    call rb_reset
    lea rsi, [rip+lit63]
    call rb_cstr
    jmp 1f
.Ltoolong:
    call rb_reset
    lea rsi, [rip+lit49]
    call rb_cstr
1:
    lea rdi, [rip+st_400]
    call http_reply
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# "usage":{...} of the current request.
rb_usage:
    lea rsi, [rip+lit50]
    call rb_cstr
    mov rax, [rip+n_ids]
    call rb_u64
    lea rsi, [rip+lit51]
    call rb_cstr
    mov rax, [rip+n_new]
    call rb_u64
    lea rsi, [rip+lit52]
    call rb_cstr
    mov rax, [rip+n_ids]
    add rax, [rip+n_new]
    call rb_u64
    lea rsi, [rip+lit53]
    call rb_cstr
    mov rax, [rip+n_cached]
    call rb_u64
    lea rsi, [rip+lit54]
    call rb_cstr
    ret

# One line per request on stderr: token counts and times.
# -L: the request document and the token ids of its prompt go to two files of the
# directory req_dir, named by the wall clock in ms: <ms>.json as it came, and <ms>.ids,
# a u32 (little-endian) for each token.  Nothing happens without -L.  Keeps rbx, r12-r15;
# clobbers the other registers.
req_save:
    cmp qword ptr [rip+req_dir], 0
    je 9f
    push rbx
    push r12
    sub rsp, 528                    # timespec at rsp, path at rsp+16
    mov eax, 228                    # clock_gettime
    xor edi, edi                    # CLOCK_REALTIME
    mov rsi, rsp
    syscall
    lea rdi, [rsp+16]
    lea rbx, [rsp+16+400]
    mov rsi, [rip+req_dir]
1:  mov al, [rsi]                   # the directory, if it is not too long for the buffer
    test al, al
    jz 2f
    cmp rdi, rbx
    jae 8f
    mov [rdi], al
    inc rsi
    inc rdi
    jmp 1b
2:  mov byte ptr [rdi], '/'
    inc rdi
    imul rbx, [rsp], 1000
    mov rax, [rsp+8]
    xor edx, edx
    mov ecx, 1000000
    div rcx
    add rax, rbx
    call fmt_u64
    mov r12, rdi                    # where the name ends
    mov dword ptr [rdi], 0x6f736a2e # ".json"
    mov word ptr [rdi+4], 0x006e
    mov rsi, [rip+body]
    call cstr_len
    lea rdi, [rsp+16]
    call req_file
    mov dword ptr [r12], 0x7364692e # ".ids"
    mov byte ptr [r12+4], 0
    lea rdi, [rsp+16]
    mov rsi, [rip+ids]
    mov rdx, [rip+n_ids]
    shl rdx, 2
    call req_file
8:  add rsp, 528
    pop r12
    pop rbx
9:  ret

# Write rdx bytes at rsi to the new file named at rdi (mode 0600); a file that cannot be
# opened is named on stderr.  Clobbers rax, rcx, rdx, rsi, rdi, r8-r11.
req_file:
    push rbx
    push r12
    push r13
    mov r12, rsi
    mov r13, rdx
    mov rbx, rdi
    mov eax, SYS_open
    mov esi, 0x80241                # O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC
    mov edx, 0x180
    syscall
    test rax, rax
    js 7f
    mov rdi, rbx
    mov rbx, rax
1:  test r13, r13
    jz 2f
    mov eax, SYS_write
    mov rdi, rbx
    mov rsi, r12
    mov rdx, r13
    syscall
    test rax, rax
    jle 2f
    add r12, rax
    sub r13, rax
    jmp 1b
2:  mov eax, 3                      # close
    mov rdi, rbx
    syscall
    jmp 9f
7:  mov eax, SYS_write
    mov edi, 2
    lea rsi, [rip+e_reqsave]
    mov edx, offset e_reqsave_n     # "offset": the name is defined behind this line, where
    .byte 0x66, 0x90                # the bare name is a load from address 34 (tests/abs_check.py).
    syscall                         # That load stood here, two bytes longer: hence the no-op
    mov rsi, rbx
    call cstr_len
    mov eax, SYS_write
    mov edi, 2
    mov rsi, rbx
    syscall
    mov eax, SYS_write
    mov edi, 2
    lea rsi, [rip+lg_nl]
    mov edx, 1
    syscall
9:  pop r13
    pop r12
    pop rbx
    ret

log_request:
    call now_ms
    mov r8, rax
    sub r8, [rip+t_prompt]          # generation ms
    push r8
    call rb_reset
    lea rsi, [rip+lit55]
    call rb_cstr
    mov rax, [rip+n_ids]
    call rb_u64
    lea rsi, [rip+lit56]
    call rb_cstr
    mov rax, [rip+n_cached]
    call rb_u64
    lea rsi, [rip+lit57s]
    call rb_cstr
    mov rax, [rip+n_shared]
    call rb_u64
    lea rsi, [rip+lit57]
    call rb_cstr
    mov rax, [rip+t_prompt]
    sub rax, [rip+t_start]
    call rb_u64
    lea rsi, [rip+lit58]
    call rb_cstr
    mov rax, [rip+n_new]
    call rb_u64
    lea rsi, [rip+lit59]
    call rb_cstr
    mov rax, [rsp]
    call rb_u64
    lea rsi, [rip+lit60]
    call rb_cstr
    pop rcx
    mov rax, [rip+n_new]
    imul rax, rax, 10000
    xor edx, edx
    test rcx, rcx
    jz 1f
    div rcx
1:  xor edx, edx                    # tenths of a token per second
    mov ecx, 10
    div rcx
    push rdx
    call rb_u64
    lea rsi, [rip+lit61]
    call rb_cstr
    pop rax
    call rb_u64
    lea rsi, [rip+lit62]
    call rb_cstr
    lea rsi, [rip+lg_drafts]
    call rb_cstr
    mov rax, [rip+sp_accepts]
    call rb_u64
    lea rsi, [rip+lg_of]
    call rb_cstr
    mov rax, [rip+sp_drafts]
    call rb_u64
    lea rsi, [rip+lg_joint]
    call rb_cstr
    mov rax, [rip+fb_joint]
    call rb_u64
    lea rsi, [rip+lg_nl]
    call rb_cstr
    cmp qword ptr [rip+n_resumed], 0
    je 2f
    lea rsi, [rip+lg_resumed]
    call rb_cstr
    mov rax, [rip+n_resumed]
    call rb_u64
    lea rsi, [rip+lg_tokens]
    call rb_cstr
2:  mov eax, SYS_write
    mov edi, 2
    mov rsi, [rip+rbuf]
    mov rdx, [rip+rb_p]
    sub rdx, rsi
    syscall
    jmp rb_reset

.section .rodata
sp_im_start: .asciz "<|im_start|>"
sp_im_end:  .asciz "<|im_end|>"
sp_eot:     .asciz "<|endoftext|>"
sp_think:   .asciz "<think>"
sp_ethink:  .asciz "</think>"
sp_tc:      .asciz "<tool_call>"
sp_etc:     .asciz "</tool_call>"
e_special:  .asciz "q4asm: the vocabulary lacks a chat control token\n"
k_tools:    .asciz "tools"
k_function: .asciz "function"
k_type:     .asciz "type"
k_text:     .asciz "text"
k_messages: .asciz "messages"
k_role:     .asciz "role"
k_content:  .asciz "content"
k_name:     .asciz "name"
k_arguments: .asciz "arguments"
k_tool_calls: .asciz "tool_calls"
k_reasoning_content: .asciz "reasoning_content"
k_parameters: .asciz "parameters"
k_required: .asciz "required"
k_properties: .asciz "properties"
k_temperature: .asciz "temperature"
k_top_p:    .asciz "top_p"
k_min_p:    .asciz "min_p"
k_top_k:    .asciz "top_k"
k_seed:     .asciz "seed"
k_max_tokens: .asciz "max_tokens"
k_max_completion_tokens: .asciz "max_completion_tokens"
k_stream:   .asciz "stream"
k_stop:     .asciz "stop"
k_tool_choice: .asciz "tool_choice"
k_parallel: .asciz "parallel_tool_calls"
k_format:   .asciz "response_format"
v_json_object: .asciz "json_object"
v_json_schema: .asciz "json_schema"
v_none:     .asciz "none"
v_required: .asciz "required"
k_stream_options: .asciz "stream_options"
k_include_usage: .asciz "include_usage"
r_assistant: .asciz "assistant"
r_tool:     .asciz "tool"
r_user:     .asciz "user"
k_reasoning: .asciz "reasoning"
k_enum:     .asciz "enum"
k_const:    .asciz "const"
k_tool_call_id: .asciz "tool_call_id"
k_id:       .asciz "id"
ty_names:   .byte 64
            .asciz "string"
            .byte 2
            .asciz "object"
            .byte 4
            .asciz "array"
            .byte 8
            .asciz "number"
            .byte 8
            .asciz "integer"
            .byte 16
            .asciz "boolean"
            .byte 32
            .asciz "null"
            .byte 0
m_function: .asciz "<function="
ex_start:   .asciz "\n<function="
ex_gtnl:    .asciz ">\n"
ex_nl:      .asciz "\n"
ex_epar:    .asciz "</parameter>"
ex_eparnl:  .asciz "</parameter>\n"
ex_efun:    .asciz "</function>"
ex_efunnl:  .asciz "</function>\n"
m_parameter: .asciz "<parameter="
m_eparameter: .asciz "</parameter>"
j_tc_id:    .asciz "\"id\":\"call_"
j_tc_fn:    .asciz "\",\"type\":\"function\",\"function\":{\"name\":\""
j_tc_args:  .asciz "\",\"arguments\":\""
lg_drafts:  .asciz "       drafts accepted so far: "
lg_of:      .asciz " of "
lg_joint:   .asciz "; passes for two requests: "
lg_nl:      .asciz "\n"
fr_stop:    .asciz "stop"
fr_length:  .asciz "length"
fr_tool_calls: .asciz "tool_calls"
.globl st_200, st_400
st_200:     .asciz "200 OK"
st_400:     .asciz "400 Bad Request"

# literals of the responses and of the prompt template
lit0: .asciz "system\nReasoning effort is set to off."
lit1: .asciz "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
lit2: .asciz "{\"type\": \"function\", \"function\": "
lit3: .asciz "}"
lit4: .asciz "\n"
lit5: .asciz "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
lit6: .asciz "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"
lit7: .asciz "\n"
lit8: .asciz "system\n"
lit9: .asciz "user\n"
lit10: .asciz "tool\n"
lit11: .asciz "\n"
lit12: .asciz "assistant\n"
lit13: .asciz "\n<function="
lit14: .asciz ">\n"
lit15: .asciz "<parameter="
lit16: .asciz ">\n"
lit17: .asciz "\n</parameter>\n"
lit18: .asciz "</function>\n"
lit19: .asciz "\n"
lit20: .asciz "assistant\n"
lit21: .asciz "data: {\"id\":\"chatcmpl-q4asm\",\"object\":\"chat.completion.chunk\",\"created\":"
lit22: .asciz ",\"model\":\"qwen4-35b-a3b\",\"choices\":[{\"index\":0,\"delta\":{"
lit23: .asciz "},\"finish_reason\":"
lit24: .asciz "null"
lit25: .asciz "\""
lit26: .asciz "\""
lit27: .asciz "}]}\n\n"
lit28: .asciz "\"content\":\""
lit29: .asciz "\""
lit30: .asciz "\"tool_calls\":[{\"index\":"
lit31: .asciz ","
lit32: .asciz "}]"
lit33: .asciz "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
lit34: .asciz "\"role\":\"assistant\",\"content\":\"\""
lit35: .asciz "data: {\"id\":\"chatcmpl-q4asm\",\"object\":\"chat.completion.chunk\",\"created\":"
lit36: .asciz ",\"model\":\"qwen4-35b-a3b\",\"choices\":[],"
lit37: .asciz "}\n\n"
lit38: .asciz "data: [DONE]\n\n"
lit39: .asciz "{\"id\":\"chatcmpl-q4asm\",\"object\":\"chat.completion\",\"created\":"
lit40: .asciz ",\"model\":\"qwen4-35b-a3b\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
lit41: .asciz "null"
lit42: .asciz "\""
lit43: .asciz "\""
lit44: .asciz ",\"tool_calls\":["
lit45: .asciz "]"
lit46: .asciz "},\"finish_reason\":\""
lit47: .asciz "\"}],"
lit48: .asciz "}"
lit49: .asciz "{\"error\":{\"message\":\"the prompt does not fit the context of this engine\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}"
lit63: .asciz "{\"error\":{\"message\":\"the request has no messages array\",\"type\":\"invalid_request_error\"}}"
lit50: .asciz "\"usage\":{\"prompt_tokens\":"
lit51: .asciz ",\"completion_tokens\":"
lit52: .asciz ",\"total_tokens\":"
lit53: .asciz ",\"prompt_tokens_details\":{\"cached_tokens\":"
lit54: .asciz "}}"
lit55: .asciz "q4asm: prompt "
lit56: .asciz " tokens ("
lit57s: .asciz " cached of "
lit57: .asciz " shared) in "
lit58: .asciz " ms; generated "
lit59: .asciz " tokens in "
lit60: .asciz " ms = "
lg_resumed: .asciz "       went back to a kept sequence of "
lg_tokens: .asciz " tokens\n"
lit61: .asciz "."
lit62: .asciz " tokens/s\n"
.text
e_reqsave: .ascii "q4asm: cannot save the request to "   # here, not in .rodata: see below
.equ e_reqsave_n, . - e_reqsave

# ---- Reasoning (D83) ---------------------------------------------------------------------
# The model's template names a reasoning effort in the system line and opens the answer
# with <think>; with effort "off" it closes the tag at once, which is what this server did
# for every request.  A request can now ask for an effort.  The answer's reasoning lies in
# the content buffer before the content (content .. ct_split) and goes out as
# "reasoning_content"; flush_content writes whichever key fl_lit names.

# In chat_complete, in place of the call of req_format: that call, then the effort of the
# request into th_eff.  "reasoning_effort": xhigh, high, low, off (the template's names;
# medium counts as high, minimal as low, none as off).  "enable_thinking": false is off,
# true is high unless an effort other than off is named.  Both may also stand in
# "chat_template_kwargs", which is read last and so has the last word.  None of them: off.  A request that forces a tool call or a JSON
# answer gets no reasoning: the first token of its answer is already decided.
# Clobbers all caller-saved registers.
req_think:
    call req_format
    push rbx
    push r12
    push r13
    push r14
    mov ebx, -1                     # no effort named yet
    mov rsi, [rip+body]
    lea rdi, [rip+k_reasoning]
    call js_get
    test rax, rax
    jz 10f
    cmp byte ptr [rax], '{'
    jne 10f
    mov r12, rax
    lea r13, [rip+k_nested_effort]
    lea r14, [rip+k_nested_enabled]
    call 5f
10: lea r13, [rip+k_effort]
    lea r14, [rip+k_enable]
    mov r12, [rip+body]
    call 5f
    mov rsi, [rip+body]
    lea rdi, [rip+k_ctk]
    call js_get
    test rax, rax
    jz 1f
    cmp byte ptr [rax], '{'
    jne 1f
    mov r12, rax
    call 5f
1:  test ebx, ebx
    jns 2f
    xor ebx, ebx
2:  cmp qword ptr [rip+tc_force], 0
    jne 3f
    cmp qword ptr [rip+jc_on], 0
    je 4f
3:  xor ebx, ebx
4:  mov [rip+th_eff], ebx
    xor eax, eax
    test ebx, ebx
    setnz al
    mov [rip+in_think], eax
    lea rax, [rip+lit28]
    lea rcx, [rip+th_key]
    cmovnz rax, rcx
    mov [rip+fl_lit], rax
    mov rax, [rip+content]
    mov [rip+ct_split], rax
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
5:  mov rsi, r12                    # the two settings of the object at r12 into ebx
    mov rdi, r13
    call js_get
    test rax, rax
    jz 6f
    mov rsi, rax
    lea r8, [rip+th_tab]
51: movzx edx, byte ptr [r8]
    cmp dl, 0xff
    je 6f                           # no name known here: as if it were not there
    lea rdi, [r8+1]
    call js_is_str
    je 53f
    inc r8
52: cmp byte ptr [r8], 0
    lea r8, [r8+1]
    jne 52b
    jmp 51b
53: mov ebx, edx
6:  mov rsi, r12
    mov rdi, r14
    call js_get
    test rax, rax
    jz 9f
    cmp byte ptr [rax], 'f'
    jne 7f
    xor ebx, ebx
    ret
7:  cmp byte ptr [rax], 't'
    jne 9f
    test ebx, ebx
    jg 9f
    mov ebx, 2
9:  ret

# For chat_render: the effort of the request, then its prompt.
render_think:
    call req_tool_choice
    call req_think
    jmp render_prompt

# The system line of the prompt (in render_prompt, in place of lit0 and its pb_cstr).
sys_line:
    cmp dword ptr [rip+th_eff], 0
    jne 1f
    lea rsi, [rip+lit0]
    jmp pb_cstr
1:  lea rsi, [rip+th_sys]
    call pb_cstr
    mov eax, [rip+th_eff]
    lea rsi, [rip+th_low]
    cmp eax, 2
    jb 2f
    lea rsi, [rip+th_high]
    je 2f
    lea rsi, [rip+th_xhigh]
2:  call pb_cstr
    lea rsi, [rip+lit61]
    jmp pb_cstr

# The end of the generation prompt: </think> behind <think> only when the effort is off.
gen_tail:
    cmp dword ptr [rip+th_eff], 0
    jne 1f
    mov eax, [rip+id_ethink]
    jmp pb_special
1:  ret

# take_token begins here, in place of its first compare, whose flags this routine returns
# when the token is not part of the reasoning.  Inside the reasoning (in_think 1) the token
# is dealt with here and take_token's caller is returned to: text goes to the content
# buffer and out as reasoning, </think> ends it, the tags of a tool call are left out.
# Behind it (in_think 2) white space is left out until the content begins, as the template
# trims both when it renders the answer in a later prompt; so is white space before the
# reasoning.  eax = token.  gen_done, at the end of generation in place of the store it
# begins with: an answer that ended inside its reasoning has no content.  Clobbers rax, rcx.
gen_done:
    mov qword ptr [rip+stop_hold], 0
    cmp dword ptr [rip+in_think], 1
    jne 2f
    mov rax, [rip+ct_p]             # the white space at the end of what was not sent is left out
    mov rcx, [rip+ct_sent]
1:  cmp rax, rcx
    jbe 3f
    cmp byte ptr [rax-1], ' '
    ja 3f
    dec rax
    jmp 1b
3:  mov [rip+ct_p], rax
    mov [rip+ct_split], rax
2:  ret
tk_pre:
    cmp dword ptr [rip+in_think], 0
    jne 1f
0:  cmp eax, [rip+id_tc]
    ret
1:  cmp eax, [rip+id_ethink]
    je 6f
    cmp dword ptr [rip+in_think], 2
    je 4f
    cmp eax, [rip+id_tc]            # a call that begins inside the reasoning ends it: the reader
    je 7f                           # of tool calls (tg_feed) has taken the tag as a call's start
    add rsp, 8
    cmp eax, [rip+id_think]
    je 9f
    cmp eax, [rip+id_etc]
    je 9f
    mov edi, eax
    call tok_piece
    mov rsi, rax
    mov rcx, rdx
    mov rdi, [rip+ct_p]
    cmp rdi, [rip+content]
    jne 3f
    call 8f
    je 9f
3:  mov rax, rdi
    sub rax, [rip+content]
    add rax, rcx
    cmp rax, BUF_BIG-16
    jae 9f
    rep movsb
    mov [rip+ct_p], rdi
    jmp fl_reason
4:  cmp eax, [rip+id_tc]
    je 5f
    cmp eax, [rip+id_etc]
    je 5f
    cmp eax, [rip+id_think]
    je 5f
    add rsp, 8                      # text: the content begins with what is not white space
    mov edi, eax
    call tok_piece
    mov rsi, rax
    mov rcx, rdx
    call 8f
    je 9f
    mov dword ptr [rip+in_think], 0
    mov rdi, [rip+ct_p]
    mov rax, rdi
    sub rax, [rip+content]
    add rax, rcx
    cmp rax, BUF_BIG-16
    jae 9f
    rep movsb
    mov [rip+ct_p], rdi
    call stop_find
    jmp flush_content
5:  mov dword ptr [rip+in_think], 0
    jmp 0b
6:  add rsp, 8
    cmp dword ptr [rip+in_think], 1
    jne 9f
    call th_end
    mov dword ptr [rip+in_think], 2
9:  ret
7:  push rax
    call th_end
    pop rax
    jmp 5b
8:  test rcx, rcx                   # rsi, rcx go past white space; ZF set when nothing is left
    jz 81f
    cmp byte ptr [rsi], ' '
    ja 81f
    inc rsi
    dec rcx
    jmp 8b
81: ret

# The reasoning ends: what is left of it goes out, the content begins here.
# Clobbers rax, rcx, rdx, rsi, rdi, r8.
th_end:
    call fl_reason
    lea rax, [rip+lit28]
    mov [rip+fl_lit], rax
    mov rax, [rip+ct_p]
    mov [rip+ct_split], rax
    mov [rip+ct_sent], rax
    ret

# flush_content for the reasoning: no stop string is waited for (stop_hold holds bytes back
# for one), and white space at its end waits for what follows it, so that a stream gives
# the reasoning as the answer in one document does (rb_tail).
fl_reason:
    push qword ptr [rip+stop_hold]
    mov rax, [rip+ct_p]
    mov rcx, [rip+ct_sent]
    xor edx, edx
1:  cmp rax, rcx
    jbe 2f
    cmp byte ptr [rax-1], ' '
    ja 2f
    dec rax
    inc rdx
    jmp 1b
2:  mov [rip+stop_hold], rdx
    call flush_content
    pop qword ptr [rip+stop_hold]
    ret

# In the answer as one document, before the end of the message (in place of lit46 and its
# rb_cstr): the reasoning without the white space at its end, when there is any.
rb_tail:
    mov rsi, [rip+content]
    mov rdx, [rip+ct_split]
    call utf8_cut
1:  cmp rdx, rsi
    jbe 2f
    cmp byte ptr [rdx-1], ' '
    ja 3f
    dec rdx
    jmp 1b
3:  push rsi
    push rdx
    lea rsi, [rip+th_json]
    call rb_cstr
    pop rdx
    pop rsi
    sub rdx, rsi
    call rb_esc
    lea rsi, [rip+lit29]
    call rb_cstr
2:  lea rsi, [rip+lit46]
    jmp rb_cstr

th_sys:   .asciz "system\nReasoning effort is set to "   # here, not in .rodata, so that nothing there moves
th_xhigh: .asciz "xhigh"
th_high:  .asciz "high"
th_low:   .asciz "low"
th_key:   .asciz "\"reasoning_content\":\""
th_json:  .asciz ",\"reasoning_content\":\""
k_nested_effort: .asciz "effort"
k_nested_enabled: .asciz "enabled"
k_effort: .asciz "reasoning_effort"
k_enable: .asciz "enable_thinking"
k_ctk:    .asciz "chat_template_kwargs"
th_tab:   .byte 3                   # effort, name; 0xff ends the table
          .asciz "xhigh"
          .byte 3
          .asciz "max"
          .byte 3
          .asciz "ultra"
          .byte 2
          .asciz "high"
          .byte 2
          .asciz "medium"
          .byte 1
          .asciz "low"
          .byte 1
          .asciz "minimal"
          .byte 0
          .asciz "off"
          .byte 0
          .asciz "none"
          .byte 0xff
.skip 110, 0xcc                     # keeps the code of the files after this one at a multiple of 128 bytes from where it was measured (D49)

# Prime the existing rolling draft rows from the newest user message.
# No tokenizer changes. The target model still verifies every draft.
.pushsection fbss,"aw",@nobits
.balign 8
lang_start: .zero 8
.popsection
.pushsection .rodata
.balign 4
rust_ids:
    .long 12633,3297,8979,11612,17747,91550,29152,15313,22513,61574,77874,55223,22306,53061,7547,60516,8991,6674,11648,34426,38147,20750,8338,63908,16687,1190,34880,94718,73977,86133,17290,88367,25152,5561,59665,8286,30292,2614,16177,11272,16686,77064,41020,10768,27995,8003,19087,63979,53437,85904,17533,11175,8114,19373,68725,73950,2138,15000,7689,36079,26429,11762,3549,11174,11806,1555,35590,36839,7449,11093,4993,7501,50132,24173,31529
.equ rust_n, (.-rust_ids)/4
.balign 4
go_ids:
    .long 22021,17464,5323,2561,25192,9339,23690,7267,9051,3120,34025,53109,12072,5481,53635,81528,39157,50889,17560,11837,12901,1370,29679,26968,35669,84267,58385,45851,36037,29992,44023,30053,47567,5606,4306,49780,69283,28613,9729,6771,14830,11895,77711,7501,27930,8846,35286,49558,2124,30103,24863,2639,48598,62644,27354,20345,25290,8994,30436,65411,25583,17420,13428,63979,3186,51275,60003,2078,17961,12624,13784,36839,1681,9381,7407,8573
.equ go_n, (.-go_ids)/4
.balign 4
js_ids:
    .long 75336,15501,76867,67959,8563,6830,7200,20396,29641,23977,23657,16815,7888,6947,34569,33464,7945,42731,87809,48308,23540,17560,17334,73595,23342,26299,48356,55441,51465,33586,19859,26642,3831,5772,8025,46703,61161,34500,7250,2907,18006,7519,2213,7276,2898,7449,11093,45427,25434,55659,14069,31306,13105,76008,7187,7393,6897,9327,13031,24173,14108,55992,4169,11979,16615,2138
.equ js_n, (.-js_ids)/4
.popsection

.text
lang_prime:
    cmp dword ptr [rip+gn_code],0
    je .Llang_ret
    cmp qword ptr [rip+lora_count],0
    je .Llang_ret
    cmp dword ptr [rip+smp_temp],0
    jne .Llang_ret
    mov rsi,[rip+lang_start]
    test rsi,rsi
    jz .Llang_ret
.Llang_scan:
    lea rax,[rsi+4]
    cmp rax,r15
    ja .Llang_ret
    cmp byte ptr [rsi],255
    je .Llang_ret
    cmp byte ptr [rsi-1],32
    ja .Llang_next
    mov eax,[rsi]
    or eax,0x20202020
    cmp eax,0x74737572
    je .Lrust
    cmp eax,0x6176616a
    je .Ljavascript
    cmp eax,0x616c6f67
    je .Lgolang
    cmp ax,0x6f67
    jne .Llang_next
    cmp byte ptr [rsi],'G'
    jne .Llang_next
    cmp byte ptr [rsi+2],32
    jne .Llang_next
    cmp byte ptr [rsi-1],32
    jbe .Lgo
.Llang_next:
    inc rsi
    jmp .Llang_scan
.Ljavascript:
    lea rax,[rsi+10]
    cmp rax,r15
    ja .Llang_next
    mov eax,[rsi+4]
    or eax,0x20202020
    cmp eax,0x69726373
    jne .Llang_next
    mov ax,[rsi+8]
    or ax,0x2020
    cmp ax,0x7470
    jne .Llang_next
    lea rdi,[rip+js_ids]
    mov esi,js_n
    jmp mtp_follow
.Lgolang:
    lea rax,[rsi+6]
    cmp rax,r15
    ja .Llang_next
    mov ax,[rsi+4]
    or ax,0x2020
    cmp ax,0x676e
    jne .Llang_next
.Lgo:
    lea rdi,[rip+go_ids]
    mov esi,go_n
    jmp mtp_follow
.Lrust:
    lea rdi,[rip+rust_ids]
    mov esi,rust_n
    jmp mtp_follow
.Llang_ret:
    ret
