# HTTP server: one request per connection, one connection at a time.
#   GET  /health                 {"status":"ok"}
#   GET  /v1/models              the one model
#   POST /v1/chat/completions    chat.s
.include "defs.inc"

.equ REQ_MAX, 16 << 20             # chat.s sizes its buffers for this

.bss
.balign 64
.lcomm lfd, 8
.lcomm main_pid, 8
.lcomm main_tid, 8
.lcomm quit, 8                      # SIGTERM or SIGINT came: end after keeping the conversations
.lcomm req, 8                       # request bytes
.lcomm req_len, 8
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
.globl serve, sock_send, http_reply, client_check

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
    mov edi, REQ_MAX
    call alloc
    mov [rip+req], rax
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
    lea rsi, [rip+s_listen]
    call out_cstr
    mov rax, r12
    call out_u64
    mov al, 10
    call out_char
    call out_flush
1:  cmp qword ptr [rip+quit], 0
    jne .Lquit
    mov eax, 43                     # accept
    mov rdi, [rip+lfd]
    xor esi, esi
    xor edx, edx
    syscall
    test rax, rax
    js 1b
    mov [rip+cfd], rax
    mov qword ptr [rip+client_gone], 0
    sub rsp, 16                     # 30 s to receive, 30 s for a send to make progress
    mov qword ptr [rsp], 30
    mov qword ptr [rsp+8], 0
    mov eax, 54
    mov rdi, [rip+cfd]
    mov esi, 1
    mov edx, 20                     # SO_RCVTIMEO
    mov r10, rsp
    mov r8d, 16
    syscall
    mov eax, 54
    mov rdi, [rip+cfd]
    mov esi, 1
    mov edx, 21                     # SO_SNDTIMEO
    mov r10, rsp
    mov r8d, 16
    syscall
    add rsp, 16
    call handle
    mov eax, 3                      # close
    mov rdi, [rip+cfd]
    syscall
    jmp 1b
.Lquit:
    call keep_write
    jmp exit_ok
.Lsock:
    lea rsi, [rip+e_sock]
    jmp die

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
    xor ebx, ebx                    # bytes read
    xor r12d, r12d                  # end of the header, once found
    mov r13, -1                     # body length; -1 = the header gives none
1:  mov rdx, REQ_MAX-1
    sub rdx, rbx
    jz 9f
    xor eax, eax                    # read
    mov rdi, [rip+cfd]
    mov rsi, [rip+req]
    add rsi, rbx
    syscall
    test rax, rax
    jle 9f
    add rbx, rax
    mov rax, [rip+req]
    mov byte ptr [rax+rbx], 0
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
6:  mov byte ptr [r12+r13], 0        # the body ends where Content-Length says
    mov rsi, r12                    # the body must be one valid JSON object: what follows
    call js_valid                   # reads it without checking again
    cmp eax, 1
    jne 7f
    mov rsi, r12
    call js_ws
    mov rdi, rsi
    call chat_complete
    jmp 9f
7:  lea rsi, [rip+j_400]
    call rb_cstr
    lea rdi, [rip+st_400]
    call http_reply
9:  pop r13
    pop r12
    pop rbx
    ret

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
