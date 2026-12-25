# The macOS layer of the MacBook Pro build (MacBook Pro 15,2: Core i5-8279U, 8 GB, macOS
# 10.14.6; assembled only with MACOS, see defs.inc and the Makefile).
#
# The engine is the Linux program: with MACOS every `syscall` of it is `call os_call`, and
# os_call makes the macOS system call that does the same.  The program stays static and
# without libc; tools/elf2macho.py turns the linked ELF file into a static Mach-O
# executable.  The numbers, flags and layouts below are those of xnu-4903.270.47 (the
# kernel of macOS 10.14.6): bsd/kern/syscalls.master, bsd/sys/{fcntl,mman,socket,signal,
# stat,sysctl,ulock}.h, bsd/kern/{kern_newsysctl,kern_mib}.c, bsd/dev/i386/unix_signal.c,
# and libpthread-330.250.2 kern/kern_support.c for the two thread calls.  A macOS system
# call has its arguments where Linux has them (rdi, rsi, rdx, r10, r8, r9), its number in
# rax with the class 0x2000000, and returns with the carry flag set and the error number
# in rax when it fails; it overwrites rcx and r11, and rdx when it succeeds.
#
# DARWIN_EMU (tests): the macOS call goes to tests/darwin_emu.s, a stand-in for that kernel
# on Linux, so that `make check` runs this layer on the development machine.
.include "defs.inc"
.ifdef MACOS

.macro DARWIN n
    mov eax, 0x2000000 + \n
.ifdef DARWIN_EMU
    call darwin_emu
.else
    .byte 0x0f, 0x05                # syscall (the mnemonic is the macro of defs.inc here)
.endif
.endm
# A Linux call that differs from the macOS call in its number only.
.macro OS_SAME name, n
\name:
    DARWIN \n
    jmp os_ret_cf
.endm
.macro OS_ENT n, h
    .org os_tab + 4*\n
    .long \h - os_tab
.endm

.equ OS_NTAB, 235
# The saved registers of os_call, from rsp: r12, rbp, rbx, rdi, rsi, rdx, r10, r8, r9, then
# the return address.
.equ F_R12, 0
.equ F_RBP, 8
.equ F_RBX, 16
.equ F_RET, 72

.lcomm os_reg, 8                    # 1: the thread start routine is registered

.text
.globl os_call

# The Linux system call rax (arguments rdi, rsi, rdx, r10, r8, r9) on macOS.
# -> rax = the result, a negative Linux error number when it failed.
# Clobbers rcx and r11, as the Linux call does; keeps every other register.  Uses 72
# bytes of the caller's stack and, for fstat, 144 more (for sysinfo, 32 more).  May be
# entered from a signal handler: its state is on the stack.
os_call:
    push r9
    push r8
    push r10
    push rdx
    push rsi
    push rdi
    push rbx
    push rbp
    push r12
    cmp rax, OS_NTAB
    jae os_enosys
    lea rcx, [rip+os_tab]
    movsxd rax, dword ptr [rcx+rax*4]
    test rax, rax
    jz os_enosys
    add rax, rcx
    jmp rax

os_enosys:
    mov rax, -38                    # ENOSYS
    jmp os_ret
os_zero:
    xor eax, eax
    jmp os_ret
# After a macOS call: carry = it failed, rax = the macOS error number.
os_ret_cf:
    jnc os_ret
    cmp eax, 35                     # EAGAIN is 11 on Linux; the engine tests for it
    jne 1f
    mov eax, 11
1:  neg rax
os_ret:
    pop r12
    pop rbp
    pop rbx
    pop rdi
    pop rsi
    pop rdx
    pop r10
    pop r8
    pop r9
    ret

.balign 4
os_tab:
    OS_ENT 0, os_read
    OS_ENT 1, os_write
    OS_ENT 2, os_open
    OS_ENT 3, os_close
    OS_ENT 5, os_fstat
    OS_ENT 7, os_poll
    OS_ENT 9, os_mmap
    OS_ENT 11, os_munmap
    OS_ENT 13, os_sigaction
    OS_ENT 28, os_madvise
    OS_ENT 39, os_getpid
    OS_ENT 41, os_socket
    OS_ENT 43, os_accept
    OS_ENT 44, os_sendto
    OS_ENT 45, os_recvfrom
    OS_ENT 48, os_shutdown
    OS_ENT 49, os_bind
    OS_ENT 50, os_listen
    OS_ENT 54, os_setsockopt
    OS_ENT 56, os_clone
    OS_ENT 77, os_ftruncate
    OS_ENT 82, os_rename
    OS_ENT 87, os_unlink
    OS_ENT 99, os_sysinfo
    OS_ENT 186, os_gettid
    OS_ENT 201, os_time
    OS_ENT 202, os_futex
    OS_ENT 203, os_zero             # sched_setaffinity: macOS does not pin threads
    OS_ENT 228, os_clock_gettime
    OS_ENT 231, os_exit
    OS_ENT 234, os_zero             # tgkill: see os_gettid
    .org os_tab + 4*OS_NTAB

OS_SAME os_read, 3
OS_SAME os_write, 4
OS_SAME os_close, 6
OS_SAME os_poll, 230
OS_SAME os_accept, 30
OS_SAME os_munmap, 73
OS_SAME os_getpid, 20
OS_SAME os_socket, 97
OS_SAME os_listen, 106
OS_SAME os_ftruncate, 201
OS_SAME os_rename, 128
OS_SAME os_unlink, 10
OS_SAME os_exit, 1                  # exit ends all threads, as exit_group does

# open: O_CREAT, O_TRUNC and O_CLOEXEC have other bits; the access mode is the same.
os_open:
    mov eax, esi
    and esi, 3
    test eax, 0x40
    jz 1f
    or esi, 0x200                   # O_CREAT
1:  test eax, 0x200
    jz 1f
    or esi, 0x400                   # O_TRUNC
1:  test eax, 0x80000
    jz 1f
    or esi, 0x1000000               # O_CLOEXEC
1:  DARWIN 5
    jmp os_ret_cf

# fstat: fstat64 into a buffer of ours, then the fields in the places Linux has them
# (device 0, inode 8, mode 24, size 48, modification time 88 and 96); the rest is 0.
os_fstat:
    mov rbx, rsi
    lea rsp, [rsp-144]
    mov rsi, rsp
    DARWIN 339
    jc 9f
    mov rdi, rbx
    xor eax, eax
    mov ecx, 18
    rep stosq
    mov eax, [rsp]                  # st_dev
    mov [rbx], rax
    mov rax, [rsp+8]                # st_ino
    mov [rbx+8], rax
    movzx eax, word ptr [rsp+4]     # st_mode
    mov [rbx+24], eax
    mov rax, [rsp+96]               # st_size
    mov [rbx+48], rax
    mov rax, [rsp+48]               # st_mtimespec
    mov [rbx+88], rax
    mov rax, [rsp+56]
    mov [rbx+96], rax
    xor eax, eax
9:  lea rsp, [rsp+144]              # (lea keeps the carry)
    jmp os_ret_cf

# shutdown.  The server ends by shutting its listening socket down, after which Linux
# lets poll and accept on it return at once, whenever they are called.  macOS refuses to
# shut a socket down that is not connected (ENOTCONN) and leaves it as it was.  Such a
# socket is closed here instead: poll then answers POLLNVAL for the descriptor and accept
# fails with EBADF, both at once.  That is the kernel's state, as on Linux, so a signal
# that comes just before the call of accept is not lost.
os_shutdown:
    mov ebx, edi
    DARWIN 134
    jnc os_zero
    cmp eax, 57                     # ENOTCONN
    jne os_zero
    mov edi, ebx
    DARWIN 6                        # close
    jmp os_zero

# mmap: MAP_ANONYMOUS is another bit; MAP_SHARED, MAP_PRIVATE and MAP_FIXED are the same.
os_mmap:
    mov eax, r10d
    and r10d, 0x13
    test eax, 0x20
    jz 1f
    or r10d, 0x1000                 # MAP_ANON
1:  DARWIN 197
    jmp os_ret_cf

# madvise: MADV_WILLNEED has the same number; other advice is dropped.  For one call
# this kernel reads ahead no more than a cluster from the start of the range, 1 MiB, and
# an eighth of that on a solid-state disk (vm_map_willneed in osfmk/vm/vm_map.c,
# vm_object_cluster_size in vm_object.c); the rest of the range is not read.  So the range
# is advised in pieces of 128 KiB.  A piece whose first page is in memory costs a lookup.
.equ WN_STEP, 0x20000
os_madvise:
    cmp edx, 3
    jne os_zero
    mov rbx, rdi                    # start
    lea rbp, [rdi+rsi]              # end
1:  cmp rbx, rbp
    jae os_zero
    mov rsi, rbp
    sub rsi, rbx
    mov eax, WN_STEP
    cmp rsi, rax
    cmova rsi, rax
    mov rdi, rbx
    mov edx, 3
    DARWIN 75
    jc os_ret_cf
    add rbx, WN_STEP
    jmp 1b

# rt_sigaction(edi = signal, rsi = {handler, flags, restorer, mask}): macOS takes
# {handler, trampoline, mask (32 bits), flags (32 bits)} and enters the trampoline, which
# calls the handler and returns through sigreturn.  The engine's flags (SA_RESTORER) mean
# nothing here: 0, so a call that a signal interrupts fails with EINTR, as the engine
# expects.  The old action is not returned.  The signal numbers used (2, 13, 15) are the
# same.
os_sigaction:
    test rsi, rsi
    jz os_zero
    lea rsp, [rsp-32]
    mov rax, [rsi]
    mov [rsp], rax
    lea rax, [rip+os_sigtramp]
    mov [rsp+8], rax
    mov qword ptr [rsp+16], 0
    mov rsi, rsp
    xor edx, edx
    DARWIN 46
    lea rsp, [rsp+32]
    jmp os_ret_cf

# The kernel enters here for a caught signal: rdi = the handler, esi = the style of the
# information, edx = the signal, rcx = its information, r8 = the context, r9 = the token
# sigreturn is to get back (unix_signal.c, sendsig).  sigreturn restores every register.
os_sigtramp:
    mov rbx, r8
    mov r12d, esi
    mov r13, r9
    and rsp, -16
    mov rax, rdi
    mov edi, edx
    call rax
    mov rdi, rbx
    mov esi, r12d
    mov rdx, r13
    DARWIN 184
    ud2

# gettid.  The handler of SIGTERM and SIGINT asks whether it runs on the main thread and
# passes the signal on (tgkill) if not.  Here the workers block the two signals
# (os_thread_start), so the kernel gives them to the main thread and every thread may
# say it is that one.
os_gettid:
    mov eax, 1
    jmp os_ret

# setsockopt: SOL_SOCKET and the three options the server sets have other numbers.  The
# timeval of the timeouts has the same 16 bytes for the values used.
os_setsockopt:
    cmp esi, 1
    jne 2f
    mov esi, 0xffff                 # SOL_SOCKET
    cmp edx, 2
    jne 1f
    mov edx, 4                      # SO_REUSEADDR
    jmp 2f
1:  cmp edx, 20
    jne 1f
    mov edx, 0x1006                 # SO_RCVTIMEO
    jmp 2f
1:  cmp edx, 21
    jne 2f
    mov edx, 0x1005                 # SO_SNDTIMEO
2:  DARWIN 105
    jmp os_ret_cf

# bind: a socket address begins with its length and a family of one byte each.
os_bind:
    lea rsp, [rsp-16]
    mov rax, [rsi]
    mov [rsp], rax
    mov rax, [rsi+8]
    mov [rsp+8], rax
    mov al, [rsp]
    mov [rsp+1], al
    mov byte ptr [rsp], 16
    mov rsi, rsp
    DARWIN 104
    lea rsp, [rsp+16]
    jmp os_ret_cf

# sendto, recvfrom: MSG_NOSIGNAL does not exist (the server ignores SIGPIPE, so a send to
# a closed connection fails with EPIPE all the same); MSG_DONTWAIT is another bit.
os_sendto:
    and r10d, 3
    DARWIN 133
    jmp os_ret_cf
os_recvfrom:
    mov eax, r10d
    and r10d, 3
    test eax, 0x40
    jz 1f
    or r10d, 0x80                   # MSG_DONTWAIT
1:  DARWIN 29
    jmp os_ret_cf

# time, clock_gettime: one call gives the wall clock (seconds and microseconds) and
# mach_absolute_time, which counts nanoseconds on this processor and is the monotonic
# clock (kern_time.c, gettimeofday).
os_time:
    mov rbx, rdi
    lea rsp, [rsp-32]
    mov rdi, rsp
    xor esi, esi
    xor edx, edx
    DARWIN 116
    mov rax, [rsp]
    lea rsp, [rsp+32]
    test rbx, rbx
    jz os_ret
    mov [rbx], rax
    jmp os_ret
os_clock_gettime:
    mov rbx, rsi
    mov ebp, edi
    lea rsp, [rsp-32]
    mov qword ptr [rsp+16], 0
    mov rdi, rsp
    xor esi, esi
    lea rdx, [rsp+16]
    DARWIN 116
    cmp ebp, 1                      # CLOCK_MONOTONIC
    jne 1f
    mov rax, [rsp+16]
    test rax, rax
    jz 1f                           # no such time: the wall clock serves
    xor edx, edx
    mov ecx, 1000000000
    div rcx
    mov [rbx], rax
    mov [rbx+8], rdx
    jmp 2f
1:  mov rax, [rsp]
    mov [rbx], rax
    mov eax, [rsp+8]
    imul rax, rax, 1000
    mov [rbx+8], rax
2:  lea rsp, [rsp+32]
    jmp os_zero

# futex(rdi = word, esi = FUTEX_WAIT or FUTEX_WAKE, edx = value or count): ulock_wait and
# ulock_wake with UL_COMPARE_AND_WAIT, which compare the same 32-bit word.  No timeout
# (the engine gives none).  The callers look at the word again, not at the result.
os_futex:
    mov rax, rdi
    and esi, 0x7f
    cmp esi, 1
    je 1f
    mov edi, 1                      # UL_COMPARE_AND_WAIT
    mov rsi, rax
    mov edx, edx
    xor r10d, r10d
    DARWIN 515
    jmp os_zero
1:  mov edi, 1
    cmp edx, 1
    je 2f
    or edi, 0x100                   # ULF_WAKE_ALL
2:  mov rsi, rax
    xor edx, edx
    DARWIN 516
    jmp os_zero

# clone(rsi = the top of the new thread's stack): bsdthread_create with a stack of ours
# (PTHREAD_START_CUSTOM).  The new thread is to leave os_call like the caller, with rax =
# 0, rsp = rsi and the caller's rbx, rbp, r12 .. r15: those and the return address go
# to the 56 bytes below rsi, and os_thread_start takes them from there.  The kernel starts
# the thread 128 bytes below the stack it is given, which is rsi - 64 here.  The first
# call registers os_thread_start.  The caller gets 1 instead of a thread id.
os_clone:
    cmp qword ptr [rip+os_reg], 0
    jne 1f
    push rsi
    lea rdi, [rip+os_thread_start]
    xor esi, esi
    xor edx, edx
    xor r10d, r10d
    xor r8d, r8d
    xor r9d, r9d
    DARWIN 366                      # bsdthread_register
    pop rsi
    jc os_ret_cf
    mov qword ptr [rip+os_reg], 1
1:  mov rax, [rsp+F_RET]
    mov [rsi-8], rax
    mov rax, [rsp+F_RBX]
    mov [rsi-16], rax
    mov rax, [rsp+F_RBP]
    mov [rsi-24], rax
    mov rax, [rsp+F_R12]
    mov [rsi-32], rax
    mov [rsi-40], r13
    mov [rsi-48], r14
    mov [rsi-56], r15
    lea rdi, [rip+os_thread_start]
    lea rdx, [rsi-64]
    lea rsi, [rsi-56]
    xor r10d, r10d
    mov r8d, 0x01000000             # PTHREAD_START_CUSTOM
    DARWIN 360                      # bsdthread_create
    jc os_ret_cf
    mov eax, 1
    jmp os_ret

# A new thread starts here: rcx = the argument of bsdthread_create (kern_support.c).
# SIGINT and SIGTERM are blocked in it, see os_gettid.
os_thread_start:
    mov rbx, rcx
    mov qword ptr [rsp], 0x4002     # signals 2 and 15
    mov edi, 1                      # SIG_BLOCK
    mov rsi, rsp
    xor edx, edx
    DARWIN 329                      # __pthread_sigmask
    mov rsp, rbx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    xor eax, eax
    ret

# sysinfo(rdi = the 112 bytes of Linux's answer): the memory of the machine, and nothing
# else of the answer.  macOS tells it as hw.memsize: sysctl with the name {CTL_HW 6,
# HW_MEMSIZE 24} and a buffer of 8 bytes gives max_mem, the bytes of physical memory
# (kern_mib.c; kern_newsysctl.c: sysctl, sysctl_io_number).  They go to totalram (at 32)
# in units of 1 (at 104); every other field is 0.  This kernel gives a buffer it finds too
# small nothing, writes the length 0 and returns without an error, so the length it
# writes back is looked at: without 8 bytes the call fails here (ENOSYS), and the engine
# takes the memory as not known.
os_end0:                            # (the end of the layer's code before this routine)
os_sysinfo:
    mov rbx, rdi
    xor eax, eax
    mov ecx, 14
    rep stosq
    lea rsp, [rsp-32]
    mov rax, (24 << 32) | 6         # the name: two ints
    mov [rsp], rax
    mov qword ptr [rsp+8], 8        # the bytes of the buffer; the kernel writes how many it filled
    mov rdi, rsp
    mov esi, 2
    lea rdx, [rsp+16]
    lea r10, [rsp+8]
    xor r8d, r8d                    # no new value
    xor r9d, r9d
    DARWIN 202
    jc 9f
    cmp qword ptr [rsp+8], 8
    jne 8f
    mov rax, [rsp+16]
    mov [rbx+32], rax
    mov dword ptr [rbx+104], 1
    xor eax, eax                    # (and no carry)
9:  lea rsp, [rsp+32]               # (lea keeps the carry)
    jmp os_ret_cf
8:  lea rsp, [rsp+32]
    jmp os_enosys

# The layer lies in the middle of the link: what its code gains moves every file behind
# it in the two macOS builds (the Linux build has none of it).  So its code ends here, a
# whole page behind where it ended before os_sysinfo (os_end0), and what lies behind it
# keeps its place within a page, as with src/main.s (docs/decisions.md, D89).  New code
# of the layer goes between os_end0 and this line and takes its bytes from the fill; when
# the fill is used up the assembler stops here, and the 4096 grows by whole pages.  The
# code above os_end0 must keep its size: a change there moves os_end0, and with it what
# lies behind the layer, and nothing reports it.
    .org os_end0 + 4096, 0xcc
.endif
