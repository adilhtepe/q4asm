# darwin_emu: a stand-in for the kernel of macOS 10.14.6 on Linux, for the tests of the
# macOS layer (src/macos.s) on the development machine.  The build `make q4asm-macemu` calls it
# where the macOS build has its `syscall` instruction.
#
# It is written from the kernel's sources (xnu-4903.270.47, libpthread-330.250.2), not
# from macos.s: it takes the macOS numbers, flag bits and structure layouts, refuses the
# Linux ones (a flag macos.s forgot to translate is an error here, as it would be a wrong
# call there), returns as the macOS call does (carry flag and a macOS error number;
# rcx, r11 and rdx overwritten), starts a thread with the registers the kernel sets and
# no others, and enters a signal trampoline with the kernel's arguments and checks the
# token sigreturn brings back.  What it cannot show: that the real kernel agrees with
# these sources.  That takes a run on the MacBook (docs/machines/mbp2019.md).
.intel_syntax noprefix

.macro LINUX n
    mov eax, \n
    syscall
.endm
.macro EMU n, h
    cmp ebx, \n
    je \h
.endm
.macro EMU_SAME h, n
\h:
    LINUX \n
    jmp emu_lin
.endm
.equ POISON, 0x5a5a5a5a5a5a5a5a
.equ SECRET, 0x1234567887654321
.equ UC_FLAVOR, 30
.equ EMU_MEMSIZE, 8 << 30            # hw.memsize: the memory of the MacBook (e_sysctl)

.lcomm emu_reg, 8
.lcomm emu_start, 8
.lcomm emu_catch, 32*8
.lcomm emu_tramp, 32*8
.lcomm emu_sig_sp, 8
.lcomm emu_sig_uctx, 8

.section .rodata
emu_msg:    .ascii "darwin_emu: a call the macOS kernel would not take\n"
.equ emu_msg_n, . - emu_msg

.text
.globl darwin_emu
# rax = 0x2000000 + the macOS call, arguments rdi, rsi, rdx, r10, r8, r9.
# -> rax, carry.  Overwrites rcx, r11, rdx; keeps the rest.
darwin_emu:
    push r15
    push r14
    push r13
    push r12
    push rbp
    push rbx
    push r9
    push r8
    push r10
    push rsi
    push rdi
    mov ebx, eax
    shr eax, 24
    cmp eax, 2
    jne emu_fatal
    and ebx, 0xffffff
    EMU 1, e_exit
    EMU 3, e_read
    EMU 4, e_write
    EMU 5, e_open
    EMU 6, e_close
    EMU 10, e_unlink
    EMU 20, e_getpid
    EMU 29, e_recvfrom
    EMU 30, e_accept
    EMU 46, e_sigaction
    EMU 73, e_munmap
    EMU 75, e_madvise
    EMU 97, e_socket
    EMU 104, e_bind
    EMU 105, e_setsockopt
    EMU 106, e_listen
    EMU 116, e_gettimeofday
    EMU 128, e_rename
    EMU 133, e_sendto
    EMU 134, e_shutdown
    EMU 184, e_sigreturn
    EMU 197, e_mmap
    EMU 201, e_ftruncate
    EMU 202, e_sysctl
    EMU 230, e_poll
    EMU 329, e_sigmask
    EMU 339, e_fstat64
    EMU 360, e_thread_create
    EMU 366, e_thread_register
    EMU 515, e_ulock_wait
    EMU 516, e_ulock_wake
emu_fatal:
    LINUX 1
    mov edi, 2
    lea rsi, [rip+emu_msg]
    mov edx, emu_msg_n
    mov eax, 1
    syscall
    mov edi, 97
    LINUX 231

# rax = the result of a Linux call -> the macOS return.
emu_lin:
    cmp rax, -4095
    jb emu_ok
    neg rax
    cmp eax, 11                     # EAGAIN
    jne 1f
    mov eax, 35
1:  cmp eax, 110                    # ETIMEDOUT
    jne emu_err
    mov eax, 60
emu_err:                            # eax = a macOS error number
    pop rdi
    pop rsi
    pop r10
    pop r8
    pop r9
    pop rbx
    pop rbp
    pop r12
    pop r13
    pop r14
    pop r15
    mov rcx, POISON
    mov r11, rcx
    mov rdx, rcx
    stc
    ret
emu_zero:
    xor eax, eax
emu_ok:
    pop rdi
    pop rsi
    pop r10
    pop r8
    pop r9
    pop rbx
    pop rbp
    pop r12
    pop r13
    pop r14
    pop r15
    mov rcx, POISON
    mov r11, rcx
    mov rdx, rcx
    clc
    ret
emu_einval:
    mov eax, 22
    jmp emu_err

e_exit:
    LINUX 231
EMU_SAME e_read, 0
EMU_SAME e_write, 1
EMU_SAME e_close, 3
EMU_SAME e_unlink, 87
EMU_SAME e_getpid, 39
EMU_SAME e_munmap, 11
EMU_SAME e_rename, 82
EMU_SAME e_ftruncate, 77
EMU_SAME e_poll, 7
EMU_SAME e_socket, 41
EMU_SAME e_listen, 50
EMU_SAME e_accept, 43
EMU_SAME e_madvise, 28              # MADV_WILLNEED 3 and MADV_DONTNEED 4 on both

# shutdown: every socket the engine shuts down is its listening socket, which macOS
# refuses (ENOTCONN) and leaves as it was.
e_shutdown:
    mov eax, 57
    jmp emu_err

# open(path, flags, mode): O_CREAT 0x200, O_TRUNC 0x400, O_CLOEXEC 0x1000000.
e_open:
    test esi, 0xfefff9fc            # any other bit: not a flag macos.s may pass
    jnz emu_einval
    mov eax, esi
    and esi, 3
    test eax, 0x200
    jz 1f
    or esi, 0x40
1:  test eax, 0x400
    jz 1f
    or esi, 0x200
1:  test eax, 0x1000000
    jz 1f
    or esi, 0x80000
1:  LINUX 2
    jmp emu_lin

# fstat64(fd, buf): struct stat64 has the device at 0 (32 bits), the mode at 4 (16 bits),
# the inode at 8, the modification time at 48 and 56, the size at 96; 144 bytes.  The
# fields the emulator does not fill are 0xaa.
e_fstat64:
    mov r12, rsi
    sub rsp, 144
    mov rsi, rsp
    LINUX 5
    test rax, rax
    js 9f
    mov rdi, r12
    mov al, 0xaa
    mov ecx, 144
    rep stosb
    mov eax, [rsp]
    mov [r12], eax
    mov eax, [rsp+24]
    mov [r12+4], ax
    mov rax, [rsp+8]
    mov [r12+8], rax
    mov rax, [rsp+88]
    mov [r12+48], rax
    mov rax, [rsp+96]
    mov [r12+56], rax
    mov rax, [rsp+48]
    mov [r12+96], rax
    xor eax, eax
9:  add rsp, 144
    jmp emu_lin

# mmap: MAP_SHARED 1, MAP_PRIVATE 2, MAP_FIXED 0x10, MAP_ANON 0x1000.
e_mmap:
    test r10d, 0xffffefec
    jnz emu_einval
    mov eax, r10d
    and r10d, 0x13
    test eax, 0x1000
    jz 1f
    or r10d, 0x20
1:  LINUX 9
    jmp emu_lin

# setsockopt: SOL_SOCKET 0xffff with SO_REUSEADDR 4, SO_RCVTIMEO 0x1006, SO_SNDTIMEO 0x1005.
e_setsockopt:
    cmp esi, 0xffff
    jne emu_einval
    mov esi, 1
    cmp edx, 4
    jne 1f
    mov edx, 2
    jmp 3f
1:  cmp edx, 0x1006
    jne 2f
    mov edx, 20
    jmp 3f
2:  cmp edx, 0x1005
    jne emu_einval
    mov edx, 21
3:  LINUX 54
    jmp emu_lin

# bind: the address begins with its length (16) and the family (AF_INET 2), a byte each.
e_bind:
    cmp word ptr [rsi], 0x0210
    jne emu_einval
    cmp edx, 16
    jne emu_einval
    sub rsp, 16
    mov rax, [rsi]
    mov [rsp], rax
    mov rax, [rsi+8]
    mov [rsp+8], rax
    mov word ptr [rsp], 2
    mov rsi, rsp
    LINUX 49
    add rsp, 16
    jmp emu_lin

# sendto, recvfrom: MSG_OOB 1, MSG_PEEK 2, MSG_DONTWAIT 0x80; there is no MSG_NOSIGNAL.
e_sendto:
    mov ebp, 44
    jmp 1f
e_recvfrom:
    mov ebp, 45
1:  test r10d, 0xffffff7c
    jnz emu_einval
    mov eax, r10d
    and r10d, 3
    test eax, 0x80
    jz 2f
    or r10d, 0x40
2:  mov eax, ebp
    syscall
    jmp emu_lin

# gettimeofday(tp, tzp, mach_absolute_time): seconds (64 bits) and microseconds (32 bits,
# then 32 bits of 0) to tp, and the monotonic nanoseconds to the third argument.
e_gettimeofday:
    mov r12, rdi
    mov r13, rdx
    sub rsp, 16
    xor edi, edi
    mov rsi, rsp
    LINUX 228
    test r12, r12
    jz 1f
    mov rax, [rsp]
    mov [r12], rax
    mov rax, [rsp+8]
    xor edx, edx
    mov ecx, 1000
    div rcx
    mov [r12+8], rax                # the upper half is the 0 behind the microseconds
1:  test r13, r13
    jz 2f
    mov edi, 1
    mov rsi, rsp
    LINUX 228
    imul rax, [rsp], 1000000000
    add rax, [rsp+8]
    mov [r13], rax
2:  add rsp, 16
    jmp emu_zero

# sysctl(name, namelen, old, oldlenp, new, newlen): a name is 2 to 12 ints (EINVAL).  One
# name is emulated, {CTL_HW 6, HW_MEMSIZE 24}: hw.memsize, the bytes of physical memory
# in 64 bits (kern_mib.c), here EMU_MEMSIZE: the 8 GiB of the MacBook this build is for
# (docs/machines/mbp2019.md), whatever the machine below has.  So with the model the
# program chooses under the stand-in what it chooses there (the experts stay in the file
# and are read ahead): `make check-batch check-two Q=./q4asm-macemu` runs that code.  The
# small files of the checks without the model fit into 8 GiB and do not reach it.
# As kern_newsysctl.c has it (sysctl, sysctl_root, sysctl_io_number, sysctl_old_user):
# the value cannot be set (EPERM); without a buffer the length 8 is written; a buffer of 4
# bytes gets the value in 32 bits if it fits (ERANGE if not); any other buffer below 8
# bytes gets nothing and the length 0, and the call succeeds all the same; a buffer
# without a place for its length is ENOMEM.
e_sysctl:
    lea eax, [rsi-2]
    cmp eax, 10
    ja emu_einval
    cmp esi, 2
    jne emu_fatal                   # other names: not used, not emulated
    cmp dword ptr [rdi], 6
    jne emu_fatal
    cmp dword ptr [rdi+4], 24
    jne emu_fatal
    test r8, r8
    jz 1f
    mov eax, 1                      # EPERM
    jmp emu_err
1:  mov r12, rdx
    mov r13, r10
    mov rbp, EMU_MEMSIZE
    test r12, r12
    jnz 2f
    test r13, r13
    jz emu_zero
    mov qword ptr [r13], 8
    jmp emu_zero
2:  test r13, r13
    jnz 3f
    mov eax, 12                     # ENOMEM
    jmp emu_err
3:  mov rax, [r13]
    cmp rax, 4
    jne 5f
    movsxd rax, ebp
    cmp rax, rbp
    je 4f
    mov eax, 34                     # ERANGE
    jmp emu_err
4:  mov [r12], ebp
    mov qword ptr [r13], 4
    jmp emu_zero
5:  cmp rax, 8
    jae 6f
    mov qword ptr [r13], 0
    jmp emu_zero
6:  mov [r12], rbp
    mov qword ptr [r13], 8
    jmp emu_zero

# sigaction(sig, {handler, trampoline, mask (32 bits), flags (32 bits)}, old).
e_sigaction:
    test rsi, rsi
    jz emu_zero
    cmp edi, 32
    jae emu_einval
    sub rsp, 32
    mov rax, [rsi]
    cmp rax, 1
    jbe 1f                          # SIG_DFL, SIG_IGN: as they are
    lea rcx, [rip+emu_catch]
    mov [rcx+rdi*8], rax
    mov rax, [rsi+8]
    lea rcx, [rip+emu_tramp]
    mov [rcx+rdi*8], rax
    lea rax, [rip+emu_sig_entry]
1:  mov [rsp], rax
    mov eax, 0x04000004             # SA_RESTORER | SA_SIGINFO
    test dword ptr [rsi+20], 2      # SA_RESTART
    jz 2f
    or eax, 0x10000000
2:  mov [rsp+8], rax
    lea rax, [rip+emu_restorer]
    mov [rsp+16], rax
    mov qword ptr [rsp+24], 0
    mov rsi, rsp
    xor edx, edx
    mov r10d, 8
    LINUX 13
    add rsp, 32
    jmp emu_lin
emu_restorer:
    LINUX 15
# Linux delivers a signal here (edi, rsi = its information, rdx = the context); the
# trampoline is entered as the kernel enters it (unix_signal.c, sendsig).
emu_sig_entry:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [rip+emu_sig_sp], rsp
    mov [rip+emu_sig_uctx], rdx
    mov rcx, rsi
    mov r8, rdx
    mov r9, SECRET
    xor r9, rdx
    mov edx, edi
    mov esi, UC_FLAVOR
    lea rax, [rip+emu_catch]
    mov rdi, [rax+rdx*8]
    lea rax, [rip+emu_tramp]
    mov rax, [rax+rdx*8]
    mov rbx, POISON
    mov rbp, rbx
    mov r12, rbx
    mov r13, rbx
    mov r14, rbx
    mov r15, rbx
    jmp rax                         # rsp is 8 above a multiple of 16, as the kernel leaves it
# sigreturn(context, style, token)
e_sigreturn:
    cmp rdi, [rip+emu_sig_uctx]
    jne emu_fatal
    cmp esi, UC_FLAVOR
    jne emu_fatal
    mov rax, SECRET
    xor rax, rdi
    cmp rax, rdx
    jne emu_fatal
    mov rsp, [rip+emu_sig_sp]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# __pthread_sigmask(how, set, old): SIG_BLOCK 1, SIG_UNBLOCK 2, SIG_SETMASK 3; a set is 32 bits.
e_sigmask:
    dec edi
    cmp edi, 2
    ja emu_einval
    sub rsp, 16
    mov eax, [rsi]
    mov [rsp], rax
    mov rsi, rsp
    xor edx, edx
    mov r10d, 8
    LINUX 14
    add rsp, 16
    jmp emu_lin

# bsdthread_register(threadstart, wqthread, pthsize, ...): once.
e_thread_register:
    cmp qword ptr [rip+emu_reg], 0
    jne emu_einval
    mov [rip+emu_start], rdi
    mov qword ptr [rip+emu_reg], 1
    jmp emu_zero
# bsdthread_create(func, arg, stack, pthread, flags): only with PTHREAD_START_CUSTOM and
# after the registration.  The thread starts at the registered routine with rdi = pthread,
# rsi = its port, rdx = func, rcx = arg, r8 = stack, r9 = flags, rsp = stack - 128, and
# nothing else.  The caller gets pthread back.
e_thread_create:
    cmp qword ptr [rip+emu_reg], 0
    je emu_einval
    test r8d, 0x01000000
    jz emu_einval
    mov r12, r10
    lea rax, [rdx-128-56]
    mov [rax], r10
    mov qword ptr [rax+8], 0x1703
    mov [rax+16], rdi
    mov [rax+24], rsi
    mov [rax+32], rdx
    mov r8d, r8d
    mov [rax+40], r8
    mov rcx, [rip+emu_start]
    mov [rax+48], rcx
    mov rsi, rax
    mov edi, 0x50f00
    xor edx, edx
    xor r10d, r10d
    xor r8d, r8d
    LINUX 56
    test rax, rax
    jz 1f
    js emu_lin
    mov rax, r12
    jmp emu_ok
1:  pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop r8
    pop r9
    mov rax, POISON
    mov rbx, rax
    mov rbp, rax
    mov r10, rax
    mov r11, rax
    mov r12, rax
    mov r13, rax
    mov r14, rax
    mov r15, rax
    ret

# ulock_wait(operation, addr, value, timeout): UL_COMPARE_AND_WAIT 1; a word that no
# longer holds the value is no error.
e_ulock_wait:
    cmp dil, 1
    jne emu_einval
    test edi, 0xfffffe00
    jnz emu_einval
    test r10d, r10d
    jnz emu_fatal                   # timeouts: not used, not emulated
    mov rdi, rsi
    xor esi, esi
    mov edx, edx
    xor r10d, r10d
    LINUX 202
    cmp rax, -11
    je emu_zero
    jmp emu_lin
# ulock_wake(operation, addr, value): one waiter, or all with ULF_WAKE_ALL 0x100; ENOENT
# when nobody waits.
e_ulock_wake:
    cmp dil, 1
    jne emu_einval
    mov edx, 1
    test edi, 0x100
    jz 1f
    mov edx, 0x7fffffff
1:  mov rdi, rsi
    mov esi, 1
    LINUX 202
    test rax, rax
    jg emu_zero
    js emu_lin
    mov eax, 2
    jmp emu_err
