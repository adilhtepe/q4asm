# HTTP server: one request per connection.  Two chat requests are computed at a time, one
# by each fiber (fiber.s, D35); others wait in a queue, and a connection that comes while
# a request runs is read at once (side_door).
#   GET  /health                 {"status":"ok"}
#   GET  /v1/models              the one model
#   POST /v1/chat/completions    chat.s
.include "defs.inc"

.equ REQ_MAX, 16 << 20             # chat.s sizes its buffers for this

.bss
.section fbss,"aw",@nobits        # per fiber, see fiber.s
.balign 64
.balign 8
req: .space 8                       # request bytes
.balign 8
req_len: .space 8
.balign 8
h_mode: .space 8                    # handle: 0 = read and answer, 1 = side door (a chat request
                                    # is not run, rax = 1), 2 = the bytes are there (h_len)
.balign 8
h_len: .space 8                     # bytes of the request handle found to be a chat request
# The next three and pq_y let a long prompt give way to a short request (feed_check): the
# prompt that is processed on the first fiber stops (yielded = 1), goes back into the queue
# right behind the short request, and is run again, where it finds what it has done among
# the kept sequences (unless another one was kept meanwhile and took its place: below
# KEEP_SHORT tokens it is the first to give way, zpark.s; it is then read again).
.balign 8
cur_y: .space 8                     # how many times the request that runs may still give way
.balign 8
t_run: .space 8                     # now_ms when it started
.balign 8
yielded: .space 8                   # not 0: the request stopped to let another go first
.bss
.balign 64
.lcomm lfd, 8
.lcomm main_pid, 8
.lcomm main_tid, 8
.lcomm quit, 8                      # SIGTERM or SIGINT came: end after keeping the conversations
.equ PQ_N, 8                        # chat requests that can wait
.equ QUANTUM, 10000                 # initial prefill time slice, milliseconds
.equ Y_BUDGET, 8                    # maximum interruptions of a single prefill
.lcomm pq_fd, PQ_N*8                # the queue, the oldest first: connection,
.lcomm pq_buf, PQ_N*8               # request bytes,
.lcomm pq_len, PQ_N*8               # their number,
.lcomm pq_y, PQ_N*8                 # and its remaining yield budget
.lcomm pq_n, 8
.lcomm bf, (PQ_N+3)*8               # request buffers not in use
.lcomm bf_n, 8
.globl yielded, pq_n
.globl req, h_mode, h_len, quit      # zserve.s
.if PQ_N+3 - RQ_N
.error "RQ_N of defs.inc must be the number of request buffers, PQ_N + 3"
.endif
.lcomm hbuf, 512

.section .rodata
h_get_health: .asciz "GET /health"
h_get_models1: .asciz "GET /v1/models"
h_get_models2: .asciz "GET /models"
h_post_chat1: .asciz "POST /v1/chat/completions"
h_post_chat2: .asciz "POST /chat/completions"
h_clen:     .asciz "\ncontent-length:"
h_end:      .asciz "\r\n\r\n"
h_http:     .asciz "HTTP/1.1 "
h_hdr:      .asciz "\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\nContent-Length: "
j_health:   .asciz "{\"status\":\"ok\"}"
j_models:   .asciz "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\",\"created\":0,\"owned_by\":\"q4asm\"}]}"
j_404:      .asciz "{\"error\":{\"message\":\"no such route\",\"type\":\"invalid_request_error\"}}"
j_400:      .asciz "{\"error\":{\"message\":\"the request body is not a valid JSON object\",\"type\":\"invalid_request_error\"}}"
st_404:     .asciz "404 Not Found"
st_411:     .asciz "411 Length Required"
st_413:     .asciz "413 Content Too Large"
j_411:      .asciz "{\"error\":{\"message\":\"a POST needs a Content-Length\",\"type\":\"invalid_request_error\"}}"
j_413:      .asciz "{\"error\":{\"message\":\"the request is larger than 16 MiB\",\"type\":\"invalid_request_error\"}}"
e_sock:     .asciz "q4asm: cannot listen on that port\n"
s_listen:   .asciz "q4asm: listening on 127.0.0.1 port "

.text
.globl serve, sock_send, http_reply, client_check, feed_check

# Send rdx bytes at rsi to the client; a failure marks the client as gone.
# Clobbers rax, rcx, rdx, rsi, rdi, r8, r9, r10, r11.
sock_send:
1:  test rdx, rdx
    jz 2f
    cmp qword ptr [rip+client_gone], 0
    jne 2f
    mov eax, 44                     # sendto
    mov rdi, [rip+cfd]
    mov r10d, 0x4000                # MSG_NOSIGNAL
    xor r8d, r8d
    xor r9d, r9d
    syscall
    test rax, rax
    jle 3f
    add rsi, rax
    sub rdx, rax
    jmp 1b
2:  ret
3:  mov qword ptr [rip+client_gone], 1
    ret

# Has the client closed its connection (the next read would give the end of the stream,
# or an error)?  Then it is marked as gone.  -> rax = client_gone.
# Clobbers rcx, rdx, rsi, rdi, r8, r9, r10, r11.
client_check:
    call side_door
    cmp qword ptr [rip+quit], 0     # the server is to end: the request ends like one whose
    je 0f                           # client left
    mov qword ptr [rip+client_gone], 1
0:  cmp qword ptr [rip+client_gone], 0
    jne 1f
    sub rsp, 8
    mov eax, 45                     # recvfrom, MSG_PEEK | MSG_DONTWAIT
    mov rdi, [rip+cfd]
    mov rsi, rsp
    mov edx, 1
    mov r10d, 0x42
    xor r8d, r8d
    xor r9d, r9d
    syscall
    add rsp, 8
    test rax, rax
    jg 2f
    cmp rax, -11                    # EAGAIN: nothing to read, still there
    je 1f
    mov qword ptr [rip+client_gone], 1
1:  mov rax, [rip+client_gone]
    ret
2:  sub rsp, 256                    # further bytes: read and drop them, so that the end
    mov eax, 45                     # of the stream behind them is seen by a later call
    mov rdi, [rip+cfd]
    mov rsi, rsp
    mov edx, 256
    mov r10d, 0x40                  # MSG_DONTWAIT
    xor r8d, r8d
    xor r9d, r9d
    syscall
    add rsp, 256
    jmp 1b

# Send a complete JSON response whose body is the response buffer.  rdi = status text.
http_reply:
    push rbx
    mov rbx, rdi
    lea rdi, [rip+hbuf]
    lea rsi, [rip+h_http]
    call 9f
    mov rsi, rbx
    call 9f
    lea rsi, [rip+h_hdr]
    call 9f
    mov rax, [rip+rb_p]
    sub rax, [rip+rbuf]
    call fmt_u64
    mov dword ptr [rdi], 0x0a0d0a0d
    add rdi, 4
    lea rsi, [rip+hbuf]
    mov rdx, rdi
    sub rdx, rsi
    call sock_send
    mov rsi, [rip+rbuf]
    mov rdx, [rip+rb_p]
    sub rdx, rsi
    call sock_send
    call rb_reset
    pop rbx
    ret
9:  mov al, [rsi]                   # copy a zero-terminated string to rdi
    test al, al
    jz 10f
    mov [rdi], al
    inc rsi
    inc rdi
    jmp 9b
10: ret

# ZF set when the text at rsi starts with the zero-terminated string rdi, followed by a
# blank or '?'.  Clobbers rax, rcx.
route_is:
    xor ecx, ecx
1:  mov al, [rdi+rcx]
    test al, al
    jz 2f
    cmp al, [rsi+rcx]
    jne 3f
    inc rcx
    jmp 1b
2:  mov al, [rsi+rcx]
    cmp al, ' '
    je 3f
    cmp al, '?'
3:  ret

# Listen on 127.0.0.1 and serve forever.  rdi = port.
serve:
    push rbx
    push r12
    push r13
    mov r12, rdi
    xor ebx, ebx                    # request buffers: one per place in the queue, one for
1:  mov edi, REQ_MAX                # each running request, one for the side door (memory is
    call alloc                      # used as far as a request reaches)
    lea rcx, [rip+bf]
    mov [rcx+rbx*8], rax
    inc ebx
    cmp ebx, PQ_N+3
    jb 1b
    mov qword ptr [rip+bf_n], PQ_N+3
    call fb_init                    # the second fiber: two requests at a time (fiber.s)
    sub rsp, 32                     # ignore SIGPIPE: a closed stderr must not end the server
    mov qword ptr [rsp], 1          # SIG_IGN
    mov qword ptr [rsp+8], 0
    mov qword ptr [rsp+16], 0
    mov qword ptr [rsp+24], 0
    mov eax, 13                     # rt_sigaction
    mov edi, 13
    mov rsi, rsp
    xor edx, edx
    mov r10d, 8
    syscall
    mov eax, 39                     # getpid
    syscall
    mov [rip+main_pid], rax
    mov eax, 186                    # gettid
    syscall
    mov [rip+main_tid], rax
    lea rax, [rip+on_term]          # SIGTERM, SIGINT: on_term, without SA_RESTART
    mov [rsp], rax
    mov qword ptr [rsp+8], 0x04000000   # SA_RESTORER
    lea rax, [rip+sig_return]
    mov [rsp+16], rax
    mov qword ptr [rsp+24], 0
    mov eax, 13
    mov edi, 15
    mov rsi, rsp
    xor edx, edx
    mov r10d, 8
    syscall
    mov eax, 13
    mov edi, 2
    mov rsi, rsp
    xor edx, edx
    mov r10d, 8
    syscall
    add rsp, 32
    mov eax, 41                     # socket(AF_INET, SOCK_STREAM, 0)
    mov edi, 2
    mov esi, 1
    xor edx, edx
    syscall
    test rax, rax
    js .Lsock
    mov [rip+lfd], rax
    sub rsp, 16
    mov dword ptr [rsp], 1
    mov eax, 54                     # setsockopt(SOL_SOCKET, SO_REUSEADDR)
    mov rdi, [rip+lfd]
    mov esi, 1
    mov edx, 2
    mov r10, rsp
    mov r8d, 4
    syscall
    mov word ptr [rsp], 2           # sockaddr_in: family, port, address
    mov eax, r12d
    xchg al, ah
    mov [rsp+2], ax
    mov dword ptr [rsp+4], 0x0100007f
    mov qword ptr [rsp+8], 0
    mov eax, 49                     # bind
    mov rdi, [rip+lfd]
    mov rsi, rsp
    mov edx, 16
    syscall
    add rsp, 16
    test rax, rax
    js .Lsock
    mov eax, 50                     # listen
    mov rdi, [rip+lfd]
    mov esi, 16
    syscall
    test rax, rax
    js .Lsock
    lea rax, [rip+conn_waits]
    mov [rip+keep_poll], rax
    lea rsi, [rip+s_listen]
    call out_cstr
    mov rax, r12
    call out_u64
    mov al, 10
    call out_char
    call out_flush
1:  cmp qword ptr [rip+quit], 0
    jne .Lquit
    cmp qword ptr [rip+pq_n], 0
    jne 10f
    cmp qword ptr [rip+fb_state+8], 0
    je 10f
    mov qword ptr [rip+fb_state], 0 # nothing waits and the second fiber has a request: it
    call fb_switch                  # runs, until a request comes or it has none
    mov qword ptr [rip+head_last], 0
    jmp 1b
10: mov rax, [rip+bf_n]             # a buffer for the next request
    dec rax
    mov [rip+bf_n], rax
    lea rcx, [rip+bf]
    mov rax, [rcx+rax*8]
    mov [rip+req], rax
    cmp qword ptr [rip+pq_n], 0
    je 3f
    mov rax, [rip+bf_n]             # the oldest waiting request: its buffer instead
    lea rcx, [rip+bf]
    mov rdx, [rip+req]
    mov [rcx+rax*8], rdx
    inc rax
    mov [rip+bf_n], rax
    mov rax, [rip+pq_fd]
    mov [rip+cfd], rax
    mov rax, [rip+pq_buf]
    mov [rip+req], rax
    mov rax, [rip+pq_len]
    mov [rip+h_len], rax
    mov rax, [rip+pq_y]
    mov [rip+cur_y], rax
    mov rcx, [rip+pq_n]
    dec rcx
    mov [rip+pq_n], rcx
    xor eax, eax
2:  cmp rax, rcx                    # the others move up
    jae 21f
    lea rdx, [rip+pq_fd]
    mov rsi, [rdx+rax*8+8]
    mov [rdx+rax*8], rsi
    lea rdx, [rip+pq_buf]
    mov rsi, [rdx+rax*8+8]
    mov [rdx+rax*8], rsi
    lea rdx, [rip+pq_len]
    mov rsi, [rdx+rax*8+8]
    mov [rdx+rax*8], rsi
    lea rdx, [rip+pq_y]
    mov rsi, [rdx+rax*8+8]
    mov [rdx+rax*8], rsi
    inc rax
    jmp 2b
21: mov qword ptr [rip+h_mode], 2
    jmp 4f
3:  cmp qword ptr [rip+keep_secs], 0
    je 30f
    cmp qword ptr [rip+keep_dirty], 0
    je 30f
    sub rsp, 8                      # -K: when nothing comes for that long, the conversations
    mov rax, [rip+lfd]              # go to the file of -k, so that a server that is killed
    mov [rsp], eax                  # or crashes loses what came after, not everything
    mov dword ptr [rsp+4], 1        # POLLIN
    mov eax, 7                      # poll
    mov rdi, rsp
    mov esi, 1
    imul rdx, [rip+keep_secs], 1000
    syscall
    add rsp, 8
    test rax, rax
    jnz 30f                         # a connection, or a signal
    mov qword ptr [rip+keep_idle], 1
    call keep_write
    mov qword ptr [rip+keep_idle], 0
    cmp qword ptr [rip+keep_ok], 0
    je 30f                          # it gave way to a connection: again after the next request
    mov qword ptr [rip+keep_dirty], 0
30: mov eax, 43                     # accept
    mov rdi, [rip+lfd]
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    jns 31f
    mov rax, [rip+bf_n]             # nothing came (a signal): the buffer back, look again
    lea rcx, [rip+bf]
    mov rdx, [rip+req]
    mov [rcx+rax*8], rdx
    inc rax
    mov [rip+bf_n], rax
    jmp 1b
31: mov [rip+cfd], rax
    mov qword ptr [rip+h_mode], 0
    mov qword ptr [rip+cur_y], Y_BUDGET
4:  mov qword ptr [rip+client_gone], 0
    mov qword ptr [rip+yielded], 0
    mov rdi, [rip+cfd]              # 30 s to receive, 30 s for a send to make progress
    mov esi, 30
    call sock_timeouts
    call now_ms
    mov [rip+t_run], rax
    call handle
    mov qword ptr [rip+cur_logits], 0   # the workspaces they lie in are the other fiber's too
    cmp qword ptr [rip+yielded], 0
    je 5f
    # feed_check made room. Resume immediately after the short request.
    mov rax, [rip+pq_n]
.Lq_open:
    cmp rax, 1
    jbe .Lq_slot
    .irp field, fd, buf, len, y
    lea rcx, [rip+pq_\field]
    mov rdx, [rcx+rax*8-8]
    mov [rcx+rax*8], rdx
    .endr
    dec rax
    jmp .Lq_open
.Lq_slot:
    lea rcx, [rip+pq_fd]
    mov rdx, [rip+cfd]
    mov [rcx+rax*8], rdx
    lea rcx, [rip+pq_buf]
    mov rdx, [rip+req]
    mov [rcx+rax*8], rdx
    lea rcx, [rip+pq_len]
    mov rdx, [rip+h_len]
    mov [rcx+rax*8], rdx
    lea rcx, [rip+pq_y]
    mov rdx, [rip+cur_y]
    dec rdx
    mov [rcx+rax*8], rdx
    inc qword ptr [rip+pq_n]
    jmp 1b
5:  mov eax, 3                      # close
    mov rdi, [rip+cfd]
    syscall
    mov rax, [rip+bf_n]
    lea rcx, [rip+bf]
    call rq_free                    # mov rdx, [rip+req]; the request is forgotten (zserve.s)
    .byte 0x66, 0x90
    mov [rcx+rax*8], rdx
    inc rax
    mov [rip+bf_n], rax
    jmp 1b
.Lquit:
    call keep_stop                  # (zpark.s) keep_write, if a request ran since the last time
    jmp exit_ok
.Lsock:
    lea rsi, [rip+e_sock]
    jmp die

# -> rax != 0 when a connection waits at the listening socket (or the socket was shut
# down, or a signal came).  Clobbers rcx, rdx, rsi, rdi, r11.
conn_waits:
    sub rsp, 8
    mov rax, [rip+lfd]
    mov [rsp], eax
    mov dword ptr [rsp+4], 1        # POLLIN
    mov eax, 7                      # poll, no wait
    mov rdi, rsp
    mov esi, 1
    xor edx, edx
    syscall
    add rsp, 8
    ret

# The second fiber (fiber.s): whenever it is woken it takes the requests that wait, one
# after the other, and gives way when there is none.  A conversation it has served goes
# to the kept ones (gen_park).
.globl f1_main
f1_main:
1:  cmp qword ptr [rip+pq_n], 0
    je 8f
    mov rax, [rip+pq_fd]            # the oldest waiting request
    mov [rip+cfd], rax
    mov rax, [rip+pq_buf]
    mov [rip+req], rax
    mov rax, [rip+pq_len]
    mov [rip+h_len], rax
    mov rcx, [rip+pq_n]
    dec rcx
    mov [rip+pq_n], rcx
    xor eax, eax
2:  cmp rax, rcx                    # the others move up
    jae 3f
    lea rdx, [rip+pq_fd]
    mov rsi, [rdx+rax*8+8]
    mov [rdx+rax*8], rsi
    lea rdx, [rip+pq_buf]
    mov rsi, [rdx+rax*8+8]
    mov [rdx+rax*8], rsi
    lea rdx, [rip+pq_len]
    mov rsi, [rdx+rax*8+8]
    mov [rdx+rax*8], rsi
    lea rdx, [rip+pq_y]
    mov rsi, [rdx+rax*8+8]
    mov [rdx+rax*8], rsi
    inc rax
    jmp 2b
3:  mov qword ptr [rip+h_mode], 2
    mov qword ptr [rip+cur_y], 0    # the second fiber does not give way
    mov qword ptr [rip+client_gone], 0
    mov qword ptr [rip+yielded], 0
    mov qword ptr [rip+head_last], 0
    mov rdi, [rip+cfd]
    mov esi, 30
    call sock_timeouts
    call now_ms
    mov [rip+t_run], rax
    call handle
    mov eax, 3                      # close
    mov rdi, [rip+cfd]
    syscall
    mov rax, [rip+bf_n]
    lea rcx, [rip+bf]
    call rq_free                    # mov rdx, [rip+req], as in serve
    .byte 0x66, 0x90
    mov [rcx+rax*8], rdx
    inc rax
    mov [rip+bf_n], rax
    call gen_park
    jmp 1b
8:  mov qword ptr [rip+fb_state+8], 0
    call fb_switch
    jmp 1b

# SIGTERM or SIGINT.  The kernel may hand it to any thread: a worker passes it on to the
# main thread.  There it sets quit and shuts the listening socket down, so that accept
# returns now and whenever it is called (the signal may come just before the call).
on_term:
    mov r8d, edi
    mov eax, 186                    # gettid
    syscall
    cmp rax, [rip+main_tid]
    je 1f
    mov eax, 234                    # tgkill
    mov rdi, [rip+main_pid]
    mov rsi, [rip+main_tid]
    mov edx, r8d
    syscall
    ret
1:  mov qword ptr [rip+quit], 1
    mov eax, 48                     # shutdown(lfd, SHUT_RD)
    mov rdi, [rip+lfd]
    xor esi, esi
    syscall
    ret
sig_return:
    mov eax, 15                     # rt_sigreturn
    syscall

# Read one request from the client and answer it.
handle:
    push rbx
    push r12
    push r13
    push r14
    xor r14d, r14d                  # result
    xor ebx, ebx                    # bytes read
    xor r12d, r12d                  # end of the header, once found
    mov r13, -1                     # body length; -1 = the header gives none
    cmp qword ptr [rip+h_mode], 2
    jne 1f
    mov rbx, [rip+h_len]            # a request that waited: its bytes are in the buffer
    mov rax, [rip+req]
    jmp 10f
1:  mov rdx, REQ_MAX-1
    sub rdx, rbx
    jz 9f
    xor eax, eax                    # read
    mov rdi, [rip+cfd]
    call rq_new                     # mov rsi, [rip+req]; nothing is known of the request (zserve.s)
    .byte 0x66, 0x90
    add rsi, rbx
    syscall
    test rax, rax
    jle 9f
    add rbx, rax
    mov rax, [rip+req]
10: mov byte ptr [rax+rbx], 0
    test r12, r12
    jnz 3f
    mov rsi, rax
    lea rdx, [rax+rbx]
    lea rdi, [rip+h_end]
    call mem_find
    test rax, rax
    jz 1b
    lea r12, [rax+4]
    mov rsi, [rip+req]              # Content-Length at the start of a header line, in
    mov rdx, r12                    # any letter case
    lea rdi, [rip+h_clen]
    call find_nocase
    test rax, rax
    jz 3f
    lea rsi, [rax+16]
2:  cmp byte ptr [rsi], ' '
    je 20f
    cmp byte ptr [rsi], 9
    jne 21f
20: inc rsi
    jmp 2b
21: movzx eax, byte ptr [rsi]
    sub eax, '0'
    cmp eax, 9
    ja 3f                           # not a number: as if the header were not there
    xor r13d, r13d
22: movzx eax, byte ptr [rsi]       # the number, stopping once it is too large anyway
    sub eax, '0'
    cmp eax, 9
    ja 3f
    imul r13, r13, 10
    add r13, rax
    inc rsi
    cmp r13, REQ_MAX
    jbe 22b
    call rb_reset
    lea rsi, [rip+j_413]
    call rb_cstr
    lea rdi, [rip+st_413]
    call http_reply
    jmp 9f
3:  cmp r13, -1
    jne 31f
    mov rax, [rip+req]              # no length: fine for a GET, not for a POST
    cmp dword ptr [rax], 0x54534f50 # "POST"
    jne 32f
    call rb_reset
    lea rsi, [rip+j_411]
    call rb_cstr
    lea rdi, [rip+st_411]
    call http_reply
    jmp 9f
32: xor r13d, r13d
31: mov rax, r12
    sub rax, [rip+req]
    add rax, r13
    cmp rax, REQ_MAX-1
    ja 33f
    cmp rbx, rax
    jb 1b
    jmp 34f
33: call rb_reset                   # header and body together do not fit
    lea rsi, [rip+j_413]
    call rb_cstr
    lea rdi, [rip+st_413]
    call http_reply
    jmp 9f
34: call rb_reset
    mov rsi, [rip+req]
    lea rdi, [rip+h_get_health]
    call route_is
    je 4f
    lea rdi, [rip+h_get_models1]
    call route_is
    je 5f
    lea rdi, [rip+h_get_models2]
    call route_is
    je 5f
    lea rdi, [rip+h_post_chat1]
    call route_is
    je 6f
    lea rdi, [rip+h_post_chat2]
    call route_is
    je 6f
    lea rsi, [rip+j_404]
    call rb_cstr
    lea rdi, [rip+st_404]
    call http_reply
    jmp 9f
4:  lea rsi, [rip+j_health]
    call rb_cstr
    lea rdi, [rip+st_200]
    call http_reply
    jmp 9f
5:  lea rsi, [rip+j_models]
    call rb_cstr
    lea rdi, [rip+st_200]
    call http_reply
    jmp 9f
6:  mov [rip+h_len], rbx
    cmp qword ptr [rip+h_mode], 1
    jne 61f
    mov r14d, 1                     # side door: the request waits for its turn
    jmp 9f
61: mov byte ptr [r12+r13], 0        # the body ends where Content-Length says
    mov rsi, r12                    # the body must be one valid JSON object: what follows
    call js_valid                   # reads it without checking again
    cmp eax, 1
    jne 7f
    mov rsi, r12
    call js_ws
    mov rdi, rsi
    call sv_chat                    # chat_complete, unless the client left in the queue (zserve.s)
    jmp 9f
7:  lea rsi, [rip+j_400]
    call rb_cstr
    lea rdi, [rip+st_400]
    call http_reply
9:  mov rax, r14
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# Receive and send timeouts of the connection rdi: rsi seconds.  Clobbers rax, rcx, rdx,
# r8, r10, r11.
sock_timeouts:
    sub rsp, 16
    mov [rsp], rsi
    mov qword ptr [rsp+8], 0
    mov eax, 54
    mov esi, 1
    mov edx, 20                     # SO_RCVTIMEO
    mov r10, rsp
    mov r8d, 16
    syscall
    mov eax, 54
    mov esi, 1
    mov edx, 21                     # SO_SNDTIMEO
    mov r10, rsp
    mov r8d, 16
    syscall
    add rsp, 16
    ret

# While a request runs: is another connection waiting at the listening socket?  Then its
# request is read now (it has a second to arrive).  A GET and a request that is refused
# are answered at once; a chat request goes to the queue.  With a full queue connections
# stay with the system.  Keeps the running request's connection, buffer and state.
# Clobbers all caller-saved registers.
side_door:
    cmp qword ptr [rip+pq_n], PQ_N
    jae 9f
    sub rsp, 8
    mov rax, [rip+lfd]
    mov [rsp], eax
    mov dword ptr [rsp+4], 1        # POLLIN
    mov eax, 7                      # poll, no wait
    mov rdi, rsp
    mov esi, 1
    xor edx, edx
    syscall
    mov ecx, [rsp+4]
    add rsp, 8
    cmp rax, 1
    jne 9f
    test ecx, 0x00010000            # revents: POLLIN
    jz 9f
    mov eax, 43                     # accept
    mov rdi, [rip+lfd]
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js 9f
    push rbx
    push r12
    push r13
    push r14
    mov rbx, rax
    mov rdi, rbx
    mov esi, 1
    call sock_timeouts
    mov r12, [rip+cfd]              # the running request's
    mov r13, [rip+req]
    mov r14, [rip+client_gone]
    mov rax, [rip+bf_n]
    dec rax
    mov [rip+bf_n], rax
    lea rcx, [rip+bf]
    mov rax, [rcx+rax*8]
    mov [rip+req], rax
    mov [rip+cfd], rbx
    mov qword ptr [rip+client_gone], 0
    push qword ptr [rip+h_mode]
    push qword ptr [rip+h_len]
    mov qword ptr [rip+h_mode], 1
    call handle
    mov rdx, [rip+h_len]
    pop qword ptr [rip+h_len]
    pop qword ptr [rip+h_mode]
    cmp rax, 1
    jne 1f
    mov rax, [rip+pq_n]             # a chat request: to the end of the queue
    lea rcx, [rip+pq_fd]
    mov [rcx+rax*8], rbx
    lea rcx, [rip+pq_buf]
    mov rsi, [rip+req]
    mov [rcx+rax*8], rsi
    lea rcx, [rip+pq_len]
    mov [rcx+rax*8], rdx
    lea rcx, [rip+pq_y]
    mov qword ptr [rcx+rax*8], Y_BUDGET
    inc rax
    mov [rip+pq_n], rax
    jmp 2f
1:  mov eax, 3                      # answered: close, the buffer is free again
    mov rdi, rbx
    syscall
    mov rax, [rip+bf_n]
    lea rcx, [rip+bf]
    mov rsi, [rip+req]
    mov [rcx+rax*8], rsi
    inc rax
    mov [rip+bf_n], rax
2:  mov [rip+cfd], r12
    mov [rip+req], r13
    mov [rip+client_gone], r14
    pop r14
    pop r13
    pop r12
    pop rbx
9:  ret

# Only fiber zero may yield, up to Y_BUDGET times. Move the first small
# queued request to the front. Keep the rest in order, with one free slot
# for the paused request. No fiber switch between selection and reinsertion.
feed_check:
    call ka_check                   # client_check, and a stream hears of the request (zserve.s)
    test rax, rax
    jnz 9f
    cmp qword ptr [rip+cur_y], 0
    je 8f
    cmp qword ptr [rip+h_len], 65536
    jb 8f
    call pq_wait                    # rcx = pq_n, 0 while the second fiber is free (zzhook.s)
    .skip 2, 0x90                   # as long as the load it replaced
    test rcx, rcx
    jz 8f
    cmp rcx, PQ_N
    jae 8f
    call now_ms
    sub rax, [rip+t_run]
    mov edx, QUANTUM
    cmp qword ptr [rip+cur_y], Y_BUDGET
    je .Lq_time
    mov edx, QUANTUM*3              # longer slices on resumption to bound overhead
.Lq_time:
    cmp rax, rdx
    jb 8f
    xor ecx, ecx
    lea rdi, [rip+pq_len]
1:  cmp qword ptr [rdi+rcx*8], 32768
    jbe 2f
    inc rcx
    cmp rcx, [rip+pq_n]
    jb 1b
    jmp 8f
2:  test rcx, rcx
    jz 3f
    .irp field, fd, buf, len, y
    lea rdi, [rip+pq_\field]
    mov rax, [rdi+rcx*8]
    mov rdx, [rdi+rcx*8-8]
    mov [rdi+rcx*8-8], rax
    mov [rdi+rcx*8], rdx
    .endr
    dec rcx
    jmp 2b
3:  mov qword ptr [rip+yielded], 1
    mov eax, 1
    ret
8:  xor eax, eax
9:  ret

# As mem_find, with ASCII letters compared without case (the needle is lower case).
find_nocase:
1:  cmp rsi, rdx
    jae 4f
    xor ecx, ecx
2:  mov r8b, [rdi+rcx]
    test r8b, r8b
    jz 3f
    lea rax, [rsi+rcx]
    cmp rax, rdx
    jae 5f
    mov al, [rsi+rcx]
    cmp al, 'A'
    jb 21f
    cmp al, 'Z'
    ja 21f
    or al, 0x20
21: cmp r8b, al
    jne 5f
    inc rcx
    jmp 2b
3:  mov rax, rsi
    ret
5:  inc rsi
    jmp 1b
4:  xor eax, eax
    ret
