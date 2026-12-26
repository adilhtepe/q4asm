# The machine the program runs on, found when it starts, and what follows from it.
#
# Until this file every build was for one machine: main for a server with two Xeon E5-2697
# v2 (AVX, two memory nodes, memory for a private copy of all weights), the branch laptop
# for a Core Ultra 5 225H (AVX2, AVX-VNNI, 32 GB), the branch mbp2019 for a Core i5-8279U
# (AVX2, 8 GB).  Now one build asks the processor and the system and chooses:
#
#   kernels   AVX: those of qdot.s, on the private forms of model_localize (as on main).
#             AVX2, or AVX2 with AVX-VNNI: those of kfile.inc, on Q8_0 rows in the order of
#             the file and on K blocks as the file holds them (as on the two branches).
#             AVX-512 with VNNI (Zen 4 has it without AVX-VNNI): zk_zen4.s, on the same
#             K blocks and on Q8_0 rows with the values of eight blocks in turn.
#   weights   The private copy holds every matrix when memory is 1.5 times its size or
#             more and the copy has a use (the private K forms of the AVX kernels; a place
#             on the memory node that reads it).  Otherwise the expert stacks, nine tenths
#             of the bytes, stay in the mapped file; an AVX machine then reads them with
#             the AVX kernels of kfile.inc.  Where the model does not fit into memory, the
#             experts a pass has chosen are read ahead (exp_ahead).
#   threads   One for every core that is not a low-power core, unless -t says how many;
#             thread i runs on the i-th cpu of an order that takes the cores of a memory
#             node first and their second hardware threads last; half of them on each
#             chiplet of a Ryzen that has two (env_ccd).
#
# Q4ASM_ISA=avx|avx2|vnni|avx512 and Q4ASM_MEM=copy|file in the environment take the choice of
# kernels and of the copy away from this file (a level the processor does not have is
# refused).  `q4asm env` prints what was found.  Q4ASM_TEST=localize is for the checks:
# test-linear and test-linear-at then place the weights as a model run does, without the
# pass that ends model_localize, so that a file with a few tensors runs the kernels of the
# choice (tests/isa_check.py).
#
# The file is linked last and is the entry point, so that no code of the files before it
# moves: how the kernels of qdot.s lie on the cache lines was found by measuring.  The
# other files reach it through calls and jumps that take the place of instructions of the
# same length (mv_begin and mv_act in blas.s, model_localize, loc_job and ffn in model.s,
# pin_self in thread.s).
.include "defs.inc"

.equ SYS_madvise, 28
.equ SYS_sysinfo, 99
.equ SYS_setaffinity, 203
.equ SYS_getaffinity, 204
.equ SYS_getcpu, 309
.equ MAXCPU, 256                    # cpus the probe looks at
.equ MAXTHR, 48                     # MAX_THREADS of thread.s
.equ R_CPU, 0                       # a cpu of the probe (16 bytes): its number,
.equ R_NODE, 4                      # its memory node,
.equ R_KEY, 8                       # its core,
.equ R_CLASS, 12                    # 0: a core, 1: an efficiency core, 2: a low-power core,
.equ R_SIB, 13                      # 1: a second hardware thread of a core seen before
.equ R_L3, 14                       # its third-level cache (AMD; 0 on others)

# The variables lie in a section of their own, after those of the other files, and the
# strings in .text: .rodata, .data and .bss keep the sizes they had, so nothing in them
# moves within its page or its cache line either.
.section zvars,"aw",@nobits
.balign 16
env_xmask:  .skip 16                # what env_q8copy adds to a Q8_0 value: 128 with vpdpbusd
env_isa:    .skip 8                 # the kernels: 0 AVX, 1 AVX2, 2 AVX2 and AVX-VNNI, 3 AVX-512
env_hw:     .skip 8                 # the same for what the processor has
env_vnni:   .skip 8                 # 1: the processor has AVX-VNNI (level 3 does not say so)
env_fisa:   .skip 8                 # Q4ASM_ISA: the level + 1, or 0
env_fmem:   .skip 8                 # Q4ASM_MEM: 1 file, 2 copy, or 0
env_test:   .skip 8                 # Q4ASM_TEST=localize
env_tl:     .skip 8                 # 1: test-linear is placing the weights (env_find_tensor)
env_maxleaf: .skip 8
env_l7d:    .skip 8                 # CPUID 7.0 edx (bit 15: cores of two kinds)
env_ram:    .skip 8                 # bytes of memory, 0 = not known
env_nrec:   .skip 8
env_nnode:  .skip 8                 # 1, or 2: the cpus are on more than one memory node
env_na:     .skip 8                 # cpus of the first group, 0 = threads are not pinned
env_nb:     .skip 8                 # of the second group (the other memory nodes)
env_threads: .skip 8                # threads without -t
env_done:   .skip 8                 # env_policy has run
env_sall:   .skip 8                 # bytes of the private copy with every matrix
env_sexp:   .skip 8                 # of them the expert stacks
env_expcopy: .skip 8                # 1: the expert stacks are copied
env_kp:     .skip 8                 # 1: K blocks get their private form (the kernels of qdot.s)
env_q8p:    .skip 8                 # 1: Q8_0 rows in the order of the file (the kernels of kfile.inc)
env_kf:     .skip 8                 # the table of the kernels of kfile.inc in use, or 0
env_ahead:  .skip 8                 # 1: exp_ahead runs
env_tstr:   .skip 8                 # env_threads in decimal
env_mask0:  .skip MAXCPU/8          # the cpus the process may run on
env_cpu_a:  .skip MAXCPU*2          # the cpus of the first group in the order of the threads
env_cpu_b:  .skip MAXCPU*2
env_rec:    .skip MAXCPU*16

.text
v_isa:      .asciz "Q4ASM_ISA="
v_mem:      .asciz "Q4ASM_MEM="
v_test:     .asciz "Q4ASM_TEST="
s_localize: .asciz "localize"
e_test:     .asciz "q4asm: Q4ASM_TEST must be localize\n"
s_avx:      .asciz "avx"
s_avx2:     .asciz "avx2"
s_vnni:     .asciz "vnni"
s_avx512:   .asciz "avx512"
s_file:     .asciz "file"
s_copy:     .asciz "copy"
s_env:      .asciz "env"
s_opt_t:    .asciz "-t"
e_cpu:      .asciz "q4asm: this processor or system has no AVX with F16C\n"
e_isa:      .asciz "q4asm: Q4ASM_ISA must be avx, avx2, vnni or avx512\n"
e_isahw:    .asciz "q4asm: Q4ASM_ISA asks for instructions this processor does not have\n"
e_mem:      .asciz "q4asm: Q4ASM_MEM must be copy or file\n"
r_proc:     .asciz "processor: "
r_p0:       .asciz "AVX"
r_p1:       .asciz "AVX2"
r_p2:       .asciz "AVX2 and AVX-VNNI"
r_p3:       .asciz "AVX2 and AVX-512 with VNNI"
r_p4:       .asciz "AVX2, AVX-VNNI and AVX-512 with VNNI"
r_kern:     .asciz "\nkernels:   "
r_k0:       .asciz "avx (qdot.s; kfile.inc for the K blocks if the experts stay in the file)"
r_k1:       .asciz "avx2 (kfile.inc)"
r_k2:       .asciz "vnni (kfile.inc)"
r_k3:       .asciz "avx512 (zk_zen4.s, kfile.inc)"
r_mem:      .asciz "\nmemory:    "
r_mib:      .asciz " MiB"
r_unk:      .asciz "not known"
r_wall:     .asciz "\nweights:   Q4ASM_MEM=copy: every matrix in the private copy"
r_wfile:    .asciz "\nweights:   Q4ASM_MEM=file: the expert stacks stay in the mapped file"
r_wauto:    .asciz "\nweights:   decided when a model is loaded, by its size"
r_nodes:    .asciz "\nnodes:     "
r_thr:      .asciz "\nthreads:   "
r_cpus:     .asciz "\ncpus:      "
r_bar:      .asciz "| "
r_nopin:    .asciz "threads are not pinned"

.balign 16
.globl env_isa
.globl env_start, env_mv_fix, env_act, env_loc_type, env_loc_pick, env_q8copy, env_pin, env_ffn
.globl env_find_tensor, env_tab_local
.globl env_tstr                     # _start knows the -t that env_start put in front by this address

# The entry point.  rsp = argc, argv, 0, the environment, 0.
env_start:
    mov r15, rsp
    mov eax, 1                      # the level every kernel needs: AVX and F16C, and a
    cpuid                           # system that keeps the ymm registers
    and ecx, (1<<27)|(1<<28)|(1<<29)
    cmp ecx, (1<<27)|(1<<28)|(1<<29)
    jne .Lnocpu
    xor ecx, ecx
    xgetbv
    and eax, 6
    cmp eax, 6
    jne .Lnocpu
    xor eax, eax
    cpuid
    mov [rip+env_maxleaf], rax
    xor r13d, r13d                  # the level of the processor
    cmp eax, 7
    jb 1f
    mov eax, 7
    xor ecx, ecx
    cpuid
    mov r12d, eax                   # the highest subleaf of leaf 7
    mov [rip+env_l7d], edx
    test ebx, 1<<5                  # AVX2
    jz 1f
    mov r13d, 1
    mov r8d, ebx
    mov r9d, ecx
    cmp r12d, 1
    jb 11f
    mov eax, 7
    mov ecx, 1
    cpuid
    test eax, 1<<4                  # AVX-VNNI
    jz 11f
    mov r13d, 2
    mov qword ptr [rip+env_vnni], 1
11: and r8d, (1<<16)|(1<<17)|(1<<30)|(1<<31)    # AVX-512 F, DQ, BW, VL
    cmp r8d, (1<<16)|(1<<17)|(1<<30)|(1<<31)
    jne 1f
    test r9d, 1<<11                 # and VNNI
    jz 1f
    xor ecx, ecx                    # and a system that keeps the mask and zmm registers
    xgetbv
    and eax, 0xe6
    cmp eax, 0xe6
    jne 1f
    mov r13d, 3
1:  mov [rip+env_hw], r13
    mov rbx, [r15]                  # argc
    lea r12, [r15+rbx*8+16]         # the environment
2:  mov rsi, [r12]
    test rsi, rsi
    jz 5f
    add r12, 8
    lea rdi, [rip+v_isa]
    call env_after
    test rax, rax
    jz 3f
    mov rsi, rax
    mov ecx, 1
    lea rdi, [rip+s_avx]
    call env_eq
    je 21f
    mov ecx, 2
    lea rdi, [rip+s_avx2]
    call env_eq
    je 21f
    mov ecx, 3
    lea rdi, [rip+s_vnni]
    call env_eq
    je 21f
    mov ecx, 4
    lea rdi, [rip+s_avx512]
    call env_eq
    je 21f
    lea rsi, [rip+e_isa]
    jmp die
21: mov [rip+env_fisa], rcx
    jmp 2b
3:  lea rdi, [rip+v_test]
    call env_after
    test rax, rax
    jz 32f
    mov rsi, rax
    lea rdi, [rip+s_localize]
    call env_eq
    je 33f
    lea rsi, [rip+e_test]
    jmp die
33: mov qword ptr [rip+env_test], 1
    jmp 2b
32: mov rsi, [r12-8]
    lea rdi, [rip+v_mem]
    call env_after
    test rax, rax
    jz 2b
    mov rsi, rax
    mov ecx, 1
    lea rdi, [rip+s_file]
    call env_eq
    je 31f
    mov ecx, 2
    lea rdi, [rip+s_copy]
    call env_eq
    je 31f
    lea rsi, [rip+e_mem]
    jmp die
31: mov [rip+env_fmem], rcx
    jmp 2b
5:  mov rax, [rip+env_fisa]
    test rax, rax
    jz 6f
    dec rax
    cmp rax, r13
    ja 62f
    cmp rax, 2
    jne 61f
    cmp qword ptr [rip+env_vnni], 0
    jne 61f
62: lea rsi, [rip+e_isahw]
    jmp die
61: mov r13, rax
6:  mov [rip+env_isa], r13
    cmp r13, 2                      # vpdpbusd multiplies unsigned bytes: the Q8_0 values
    jb 7f                           # are stored plus 128
    mov rax, 0x8080808080808080
    mov [rip+env_xmask], rax
    mov [rip+env_xmask+8], rax
7:  sub rsp, 128                    # memory: sysinfo, totalram at 32 in units of the dword at 104
    mov eax, SYS_sysinfo            # (macOS: os_sysinfo of macos.s answers with hw.memsize)
    mov rdi, rsp
    syscall
    test rax, rax
    jnz 8f                          # (a system that does not tell it: memory counts as short)
    mov eax, [rsp+104]
    imul rax, [rsp+32]
    mov [rip+env_ram], rax
8:  add rsp, 128
    call env_topo
    mov rax, [rip+env_threads]      # in decimal, for the option
    lea rdi, [rip+env_tstr]
    cmp rax, 10
    jb 9f
    xor edx, edx
    mov ecx, 10
    div rcx
    add al, '0'
    stosb
    mov rax, rdx
9:  add al, '0'
    stosb
    mov rbx, [r15]
    cmp rbx, 2
    jb .Lgo                         # no command: _start prints the usage
    mov rsi, [r15+16]
    lea rdi, [rip+s_env]
    call env_eq
    je env_report
    mov rsi, [r15+16]
    lea rdi, [rip+s_opt_t]
    call env_eq
    je .Lgo                         # -t is given
    # The count of threads goes in front of the arguments as "-t n", where _start looks
    # for it: a new argument vector below the one of the system.
    lea rsi, [r15+rbx*8+16]
    xor r8d, r8d                    # entries of the environment
1:  cmp qword ptr [rsi+r8*8], 0
    je 2f
    inc r8
    jmp 1b
2:  lea rax, [rbx+r8+8]
    shl rax, 3
    mov rdi, r15
    sub rdi, rax
    and rdi, -16
    mov rsp, rdi                    # (first: nothing is written below the stack pointer)
    lea rax, [rbx+2]
    stosq
    mov rax, [r15+8]
    stosq
    lea rax, [rip+s_opt_t]
    stosq
    lea rax, [rip+env_tstr]
    stosq
    lea rsi, [r15+16]               # the other arguments, 0, the environment, 0
    lea rcx, [rbx+r8+1]
    rep movsq
    xor eax, eax                    # and an empty auxiliary vector
    stosq
    stosq
    jmp _start
.Lgo:
    mov rsp, r15
    jmp _start
.Lnocpu:
    lea rsi, [rip+e_cpu]
    jmp die

# rsi = a string, rdi = a prefix -> rax = the string after the prefix, or 0.
# Clobbers rcx, rdx.
env_after:
    xor ecx, ecx
1:  mov dl, [rdi+rcx]
    test dl, dl
    jz 2f
    cmp dl, [rsi+rcx]
    jne 3f
    inc rcx
    jmp 1b
2:  lea rax, [rsi+rcx]
    ret
3:  xor eax, eax
    ret

# rsi, rdi = two strings -> the zero flag: they are equal.  Clobbers rax, rdx.
env_eq:
    xor eax, eax
1:  mov dl, [rsi+rax]
    cmp dl, [rdi+rax]
    jne 2f
    inc rax
    test dl, dl
    jnz 1b
2:  ret

# The cpus the process may run on, each asked on itself: its memory node (getcpu), its
# core (CPUID leaf 0xB: the x2APIC id without the bits of the hardware threads), whether it
# is an efficiency core (leaf 0x1A) and, if so, whether it has a third-level cache (leaf
# 4): the low-power cores of a Core Ultra have none.  From that the order of the threads
# (env_cpu_a, env_cpu_b) and their number.  Where the system has no call for the cpus of a
# process (macOS), threads are not pinned and their number is the cores of the package.
# Clobbers all caller-saved registers.
env_topo:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 56                     # 0: a mask of one cpu, 32: cpu, 36: node
    mov eax, SYS_getaffinity
    xor edi, edi
    mov esi, MAXCPU/8
    lea rdx, [rip+env_mask0]
    syscall
    test rax, rax
    jle .Lt_none
    xor r15d, r15d                  # 1: leaf 0xB tells the cores
    cmp dword ptr [rip+env_maxleaf], 0xb
    jb 1f
    mov eax, 0xb
    xor ecx, ecx
    cpuid
    test ebx, ebx
    jz 1f
    mov r15d, 1
1:  xor r12d, r12d                  # cpu
    xor r13d, r13d                  # records
.Lt_cpu:
    lea rax, [rip+env_mask0]
    bt [rax], r12
    jnc .Lt_next
    xor eax, eax
    mov [rsp], rax
    mov [rsp+8], rax
    mov [rsp+16], rax
    mov [rsp+24], rax
    bts [rsp], r12
    mov eax, SYS_setaffinity
    xor edi, edi
    mov esi, MAXCPU/8
    mov rdx, rsp
    syscall
    test rax, rax
    jnz .Lt_next
    mov dword ptr [rsp+36], 0
    mov eax, SYS_getcpu
    lea rdi, [rsp+32]
    lea rsi, [rsp+36]
    xor edx, edx
    syscall
    lea rbp, [rip+env_rec]
    mov rax, r13
    shl rax, 4
    add rbp, rax
    mov [rbp+R_CPU], r12d
    mov eax, [rsp+36]
    mov [rbp+R_NODE], eax
    mov eax, r12d
    bts eax, 31                     # a core of its own, unless leaf 0xB counts more
    mov [rbp+R_KEY], eax            # than one hardware thread on it
    mov word ptr [rbp+R_CLASS], 0
    test r15d, r15d
    jz 2f
    mov eax, 0xb
    xor ecx, ecx
    cpuid
    and ebx, 0xffff
    cmp ebx, 1
    jbe 2f
    mov ecx, eax
    and ecx, 31
    shr edx, cl
    mov [rbp+R_KEY], edx
2:  test dword ptr [rip+env_l7d], 1<<15
    jz 4f
    mov eax, 0x1a
    xor ecx, ecx
    cpuid
    shr eax, 24
    cmp eax, 0x20
    jne 4f
    mov byte ptr [rbp+R_CLASS], 1
    xor r14d, r14d
3:  mov eax, 4
    mov ecx, r14d
    cpuid
    test eax, 31
    jz 31f                          # the last cache, and none of the third level
    shr eax, 5
    and eax, 7
    cmp eax, 3
    je 4f
    inc r14d
    cmp r14d, 16
    jb 3b
31: mov byte ptr [rbp+R_CLASS], 2
4:  call env_l3
    xor ecx, ecx                    # a record before it with the same core?
5:  cmp rcx, r13
    jae 6f
    lea rax, [rip+env_rec]
    mov rdx, rcx
    shl rdx, 4
    mov edi, [rax+rdx+R_KEY]
    cmp edi, [rbp+R_KEY]
    je 51f
    inc rcx
    jmp 5b
51: mov byte ptr [rbp+R_SIB], 1
6:  inc r13
.Lt_next:
    inc r12
    cmp r12, MAXCPU
    jb .Lt_cpu
    mov [rip+env_nrec], r13
    xor ecx, ecx                    # Efficiency cores without a third-level cache are
    xor edx, edx                    # low-power cores only beside efficiency cores that
1:  cmp rcx, r13                    # have one.  Where no efficiency core has one, they
    jae 2f                          # are the efficiency cores of the machine.
    lea rax, [rip+env_rec]
    mov rdi, rcx
    shl rdi, 4
    cmp byte ptr [rax+rdi+R_CLASS], 1
    sete al
    or dl, al
    inc rcx
    jmp 1b
2:  test dl, dl
    jnz 4f
    xor ecx, ecx
3:  cmp rcx, r13
    jae 4f
    lea rax, [rip+env_rec]
    mov rdi, rcx
    shl rdi, 4
    cmp byte ptr [rax+rdi+R_CLASS], 2
    jne 31f
    mov byte ptr [rax+rdi+R_CLASS], 1
31: inc rcx
    jmp 3b
4:  mov eax, SYS_setaffinity        # the cpus as they were
    xor edi, edi
    mov esi, MAXCPU/8
    lea rdx, [rip+env_mask0]
    syscall
    test r13, r13
    jz .Lt_none
    mov r8d, -1                     # the lowest node: the first group
    xor ecx, ecx
1:  lea rax, [rip+env_rec]
    mov rdx, rcx
    shl rdx, 4
    mov eax, [rax+rdx+R_NODE]
    cmp eax, r8d
    cmovb r8d, eax
    inc rcx
    cmp rcx, r13
    jb 1b
    call env_ccd
    # Twelve passes over the records: group, then first or second hardware thread, then
    # class.  A pass appends the cpus of its kind in their order.
    xor r9d, r9d
    xor r10d, r10d
    xor r11d, r11d
    xor r14d, r14d                  # the cores that count for the number of threads
.Lt_pass:
    xor ecx, ecx
.Lt_rec:
    lea rax, [rip+env_rec]
    mov rdx, rcx
    shl rdx, 4
    add rax, rdx
    xor edx, edx
    cmp [rax+R_NODE], r8d
    setne dl
    imul edx, edx, 6
    movzx edi, byte ptr [rax+R_SIB]
    lea edi, [rdi+rdi*2]
    add edx, edi
    movzx edi, byte ptr [rax+R_CLASS]
    add edx, edi
    cmp edx, r9d
    jne 3f
    mov edi, [rax+R_CPU]
    cmp byte ptr [rax+R_SIB], 0
    jne 1f
    cmp byte ptr [rax+R_CLASS], 2
    jae 1f
    inc r14
1:  cmp r9d, 6
    jae 2f
    lea rsi, [rip+env_cpu_a]
    mov [rsi+r10*2], di
    inc r10
    jmp 3f
2:  lea rsi, [rip+env_cpu_b]
    mov [rsi+r11*2], di
    inc r11
3:  inc rcx
    cmp rcx, r13
    jb .Lt_rec
    inc r9d
    cmp r9d, 12
    jb .Lt_pass
    mov [rip+env_na], r10
    mov [rip+env_nb], r11
    mov eax, 1
    test r11, r11
    setnz cl
    movzx ecx, cl
    sub ecx, [rsp+40]               # (two caches on one node are one node)
    add eax, ecx
    mov [rip+env_nnode], rax
    test r14, r14
    cmovz r14, r13                  # (cannot be zero since class-2 cores are promoted
                                    # above when no class-1 core exists; kept as a guard)
    jmp .Lt_thr
.Lt_none:
    mov qword ptr [rip+env_na], 0
    mov qword ptr [rip+env_nb], 0
    mov qword ptr [rip+env_nnode], 1
    mov r14d, 4                     # the cores of the package: its logical processors by
    cmp dword ptr [rip+env_maxleaf], 0xb    # those of a core (leaf 0xB)
    jb .Lt_thr
    mov eax, 0xb
    xor ecx, ecx
    cpuid
    and ebx, 0xffff
    jz .Lt_thr
    mov r12d, ebx
    mov eax, 0xb
    mov ecx, 1
    cpuid
    and ebx, 0xffff
    jz .Lt_thr
    mov eax, ebx
    xor edx, edx
    div r12d
    test eax, eax
    jz .Lt_thr
    mov r14d, eax
    # Where a pass is dear and a position cheap, more drafts pay (gn_tau of gen.s, D93).
.Lt_thr:
    lea rax, [rip+gn_tau]
    lea rdx, [rip+gn_sig]
    cmp qword ptr [rip+env_hw], 3
    jne 1f
    cmp qword ptr [rip+env_nnode], 1
    jne 1f
    cmp qword ptr [rip+env_na], 0   # (cpus not known: neither are the nodes)
    je 1f
    lea rax, [rip+env_tau]
    lea rdx, [rip+env_sig]
1:  mov [rip+gn_taup], rax
    mov [rip+gn_sigp], rdx
    mov eax, MAXTHR
    cmp r14, rax
    cmova r14, rax
    mov [rip+env_threads], r14
    add rsp, 56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# The third-level cache of the cpu this runs on, into the record at rbp: the x2APIC id
# without the bits of the cpus that share the cache (AMD: leaf 0x8000001D).  r15d = 1: leaf
# 0xB is there.  Clobbers rax, rbx, rcx, rdx, r14.
env_l3:
    mov word ptr [rbp+R_L3], 0
    test r15d, r15d
    jz 9f
    mov eax, 0x80000000
    cpuid
    cmp eax, 0x8000001d
    jb 9f
    mov eax, 0x80000001
    cpuid
    test ecx, 1<<22                 # the leaf is there (TOPOEXT)
    jz 9f
    mov eax, 0x8000001d
    mov ecx, 3
    cpuid
    mov ecx, eax
    and ecx, 0xe0
    cmp ecx, 3<<5                   # a cache of the third level
    jne 9f
    shr eax, 14
    and eax, 0xfff                  # cpus that share it, less one
    xor r14d, r14d
    test eax, eax
    jz 1f
    bsr r14d, eax
    inc r14d
1:  mov eax, 0xb
    xor ecx, ecx
    cpuid
    mov ecx, r14d
    shr edx, cl
    mov [rbp+R_L3], dx
9:  ret

# One memory node, but two third-level caches with as many cpus and cores each (a Ryzen of two
# chiplets): each chiplet has its own way to the memory, so half the threads go to each, as
# they do with two nodes.  Then the caches stand in the records in place of the nodes, r8d
# is the lower one and the dword at 40 of env_topo's frame is 1.  Other shapes stay as
# they are.  r8d = the lowest node, r13 = records.  Clobbers rax, rcx, rdx, rsi, rdi, r9, r10.
env_ccd:
    mov dword ptr [rsp+48], 0       # (48: behind the return address)
    lea rsi, [rip+env_rec]
    mov r9d, -1                     # the lowest cache
    xor edi, edi                    # and the highest
    xor ecx, ecx
    mov rdx, rsi
1:  cmp [rdx+R_NODE], r8d
    jne 9f
    movzx eax, word ptr [rdx+R_L3]
    cmp eax, r9d
    cmovb r9d, eax
    cmp eax, edi
    cmova edi, eax
    add rdx, 16
    inc rcx
    cmp rcx, r13
    jb 1b
    xor r10d, r10d                  # cpus of the lowest cache less those of the highest,
                                    # and 1024 times the same for the cores
    xor ecx, ecx
    mov rdx, rsi
2:  movzx eax, word ptr [rdx+R_L3]
    mov esi, 1
    cmp eax, r9d
    je 21f
    mov esi, -1
    cmp eax, edi
    jne 9f                          # a third cache
21: add r10d, esi
    cmp byte ptr [rdx+R_SIB], 0
    jne 22f
    shl esi, 10
    add r10d, esi
22: add rdx, 16
    inc rcx
    cmp rcx, r13
    jb 2b
    test r10d, r10d
    jnz 9f
    mov r8d, r9d
    mov dword ptr [rsp+48], 1
    lea rsi, [rip+env_rec]
    xor ecx, ecx
3:  movzx eax, word ptr [rsi+R_L3]
    mov [rsi+R_NODE], eax
    add rsi, 16
    inc rcx
    cmp rcx, r13
    jb 3b
9:  ret

# -s gain on a processor with AVX-512 and one memory node.  Measured on a Ryzen 9 7950X with
# two channels of DDR5: a pass costs 212 million cycles without drafts and 242, 268, 292,
# 339, 382 with 1, 2, 3, 5, 7, a draft step about 5, a token is worth 105.  The memory is
# what a pass waits for, and a further position reads little of it (D93).
.balign 4
env_tau: .float 0.286, 0.252, 0.223, 0.229, 0.229, 0.205, 0.205, 0.205
         .float 0.205, 0.205, 0.205, 0.205, 0.205, 0.205, 0.205
env_sig: .float 0.400, 0.361, 0.368, 0.368, 0.337, 0.337, 0.337

# `q4asm env`: what was found.
env_report:
    lea rsi, [rip+r_proc]
    call out_cstr
    lea rsi, [rip+r_p0]
    mov rax, [rip+env_hw]
    lea rdx, [rip+r_p1]
    cmp rax, 1
    cmove rsi, rdx
    lea rdx, [rip+r_p2]
    cmp rax, 2
    cmove rsi, rdx
    lea rdx, [rip+r_p3]
    lea rcx, [rip+r_p4]
    cmp qword ptr [rip+env_vnni], 0
    cmovne rdx, rcx
    cmp rax, 3
    cmove rsi, rdx
    call out_cstr
    lea rsi, [rip+r_kern]
    call out_cstr
    lea rsi, [rip+r_k0]
    mov rax, [rip+env_isa]
    lea rdx, [rip+r_k1]
    cmp rax, 1
    cmove rsi, rdx
    lea rdx, [rip+r_k2]
    cmp rax, 2
    cmove rsi, rdx
    lea rdx, [rip+r_k3]
    cmp rax, 3
    cmove rsi, rdx
    call out_cstr
    lea rsi, [rip+r_mem]
    call out_cstr
    mov rax, [rip+env_ram]
    test rax, rax
    jnz 1f
    lea rsi, [rip+r_unk]
    call out_cstr
    jmp 2f
1:  shr rax, 20
    call out_u64
    lea rsi, [rip+r_mib]
    call out_cstr
2:  lea rsi, [rip+r_wauto]
    mov rax, [rip+env_fmem]
    lea rdx, [rip+r_wfile]
    cmp rax, 1
    cmove rsi, rdx
    lea rdx, [rip+r_wall]
    cmp rax, 2
    cmove rsi, rdx
    call out_cstr
    lea rsi, [rip+r_nodes]
    call out_cstr
    mov rax, [rip+env_nnode]
    call out_u64
    lea rsi, [rip+r_thr]
    call out_cstr
    mov rax, [rip+env_threads]
    call out_u64
    lea rsi, [rip+r_cpus]
    call out_cstr
    cmp qword ptr [rip+env_na], 0
    jne 3f
    lea rsi, [rip+r_nopin]
    call out_cstr
    jmp 6f
3:  xor ebx, ebx
4:  cmp rbx, [rip+env_na]
    jae 5f
    lea rax, [rip+env_cpu_a]
    movzx eax, word ptr [rax+rbx*2]
    call out_u64
    mov al, ' '
    call out_char
    inc rbx
    jmp 4b
5:  cmp qword ptr [rip+env_nb], 0
    je 6f
    lea rsi, [rip+r_bar]
    call out_cstr
    xor ebx, ebx
7:  cmp rbx, [rip+env_nb]
    jae 6f
    lea rax, [rip+env_cpu_b]
    movzx eax, word ptr [rax+rbx*2]
    call out_u64
    mov al, ' '
    call out_char
    inc rbx
    jmp 7b
6:  mov al, 10
    call out_char
    jmp exit_ok

# In the place of pin_self (thread.s): the calling thread to the cpu of thread index rdi.
# The first half of the threads takes the cpus of the first group in their order, the
# second half those of the second group; with one group all threads take its cpus.
# Clobbers rax, rcx, rdx, rsi, rdi, r11.
env_pin:
    mov rcx, [rip+env_na]
    test rcx, rcx
    jz 9f
    lea rsi, [rip+env_cpu_a]
    cmp qword ptr [rip+env_nb], 0
    je 1f
    mov rax, [rip+pool_n]
    inc rax
    shr rax, 1                      # threads of the first group (pool_half)
    cmp rdi, rax
    jb 1f
    sub rdi, rax
    lea rsi, [rip+env_cpu_b]
    mov rcx, [rip+env_nb]
1:  mov rax, rdi
    xor edx, edx
    div rcx
    movzx ecx, word ptr [rsi+rdx*2]
    sub rsp, MAXCPU/8
    xor eax, eax
    mov [rsp], rax
    mov [rsp+8], rax
    mov [rsp+16], rax
    mov [rsp+24], rax
    bts [rsp], rcx
    mov eax, SYS_setaffinity
    xor edi, edi
    mov esi, MAXCPU/8
    mov rdx, rsp
    syscall
    add rsp, MAXCPU/8
9:  ret

# What the weights of the model call for, once its tensors are known: env_sall, env_sexp,
# and from them whether the expert stacks are copied, which K kernels run and whether the
# experts of a pass are read ahead.  Keeps every register.
env_policy:
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    xor r8d, r8d
    xor r9d, r9d
    xor r10d, r10d
1:  cmp r10, [rip+n_tensors]
    jae 3f
    mov rbx, r10
    shl rbx, T_SHIFT
    lea rax, [rip+tensors]
    add rbx, rax
    cmp rbx, [rip+g_tab]            # the two lookup tables are not in the copy
    je 2f
    cmp rbx, [rip+g_tab+40]
    je 2f
    call loc_type                   # (the private K forms have the bytes of the file's)
    mov edi, eax
    mov rsi, [rbx+T_DIMS]
    call type_row_bytes
    imul rax, [rbx+T_DIMS+8]
    imul rax, [rbx+T_DIMS+16]
    imul rax, [rbx+T_DIMS+24]
    add r8, rax
    cmp qword ptr [rbx+T_DIMS+16], 1
    jbe 2f
    add r9, rax
2:  inc r10
    jmp 1b
3:  mov [rip+env_sall], r8
    mov [rip+env_sexp], r9
    mov rax, [rip+env_fmem]         # the expert stacks: as Q4ASM_MEM says, else copied
    dec rax                         # when memory is 1.5 times the whole copy and the copy
    jns 4f                          # has a use
    xor eax, eax
    mov rcx, r8
    shr rcx, 1
    add rcx, r8
    cmp [rip+env_ram], rcx
    jb 4f
    cmp qword ptr [rip+env_isa], 0  # the private K forms of the AVX kernels,
    je 31f
    cmp qword ptr [rip+env_nnode], 2    # or a memory node of its own
    jb 4f
31: mov eax, 1
4:  mov [rip+env_expcopy], rax
    xor ecx, ecx                    # the kernels
    mov rdx, [rip+env_isa]
    test rdx, rdx
    jnz 5f
    lea rsi, [rip+kf_tab_avx]       # AVX: qdot.s on the private forms when the experts
    test rax, rax                   # are copied, else its Q8_0 kernels and the K
    cmovz rcx, rsi                  # kernels of kfile.inc
    mov [rip+env_kp], rax
    jmp 6f
5:  mov qword ptr [rip+env_q8p], 1
    lea rcx, [rip+kf_tab_avx2]
    lea rsi, [rip+kf_tab_vnni]
    cmp rdx, 2
    cmove rcx, rsi
    lea rsi, [rip+kf_tab_avx512]
    cmp rdx, 3
    cmove rcx, rsi
6:  mov [rip+env_kf], rcx
    test rax, rax                   # experts in the file and a model that does not fit
    jnz 7f                          # into memory beside 4 GiB for the rest: read ahead
    mov rcx, r8
    mov rax, 4 << 30
    add rcx, rax
    cmp [rip+env_ram], rcx
    jae 7f
    mov qword ptr [rip+env_ahead], 1
7:  mov qword ptr [rip+env_done], 1
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax
    ret

# In the place of loc_type (model.s) for its callers: the type a tensor has after
# model_localize.  rbx = tensor entry -> eax.  Clobbers nothing else.  Where the kernels
# read K blocks as the file holds them, those keep the file's type.
env_loc_type:
    cmp qword ptr [rip+env_done], 0
    jne 1f
    call env_policy
1:  call loc_type
    cmp qword ptr [rip+env_kp], 0
    jne 2f
    cmp eax, GT_Q4KP
    jb 2f
    cmp eax, GT_Q6KP
    ja 2f
    sub eax, GT_Q4KP-GT_Q4_K
2:  ret

# The same where model_localize sizes the copy: an expert stack that stays in the mapped
# file takes no place in it, and the loop goes on with the next tensor (loc_skip) without
# a return to the caller.  rbx = tensor entry -> eax; clobbers nothing else.
env_loc_pick:
    cmp qword ptr [rip+env_done], 0
    jne 1f
    call env_policy
1:  cmp qword ptr [rip+env_expcopy], 0
    jne env_loc_type
    cmp qword ptr [rbx+T_DIMS+16], 1
    jbe env_loc_type
    add rsp, 8
    jmp loc_skip

# From loc_job (model.s), where it copies Q8_0 rows: rsi = the rows in the file, rdi =
# their place, rdx = their number, [rsp+24] = the bytes of a row, rbx = tensor entry.
# For the kernels of qdot.s the code there goes on (loc_q8_main).  For those of kfile.inc
# a row is all its f16 block scales, then its values in the order of the file, each plus
# 128 with AVX-VNNI (lossless); for zk_zen4.s eight blocks in turn (zk_tr8).  Then on to loc_next.  r8 = the blocks of a row, as the
# two instructions it replaces leave it; clobbers rax, rcx, rdx, rsi, rdi, r11, xmm0-xmm2.
env_q8copy:
    mov r8, [rbx+T_DIMS]
    shr r8, 5
    cmp qword ptr [rip+env_q8p], 0
    je loc_q8_main
    vmovdqa xmm2, [rip+env_xmask]
1:  lea r11, [rdi+r8*2]
    xor ecx, ecx
2:  movzx eax, word ptr [rsi]
    mov [rdi+rcx*2], ax
    vpxor xmm0, xmm2, [rsi+2]
    vpxor xmm1, xmm2, [rsi+18]
    vmovdqu [r11], xmm0
    vmovdqu [r11+16], xmm1
    add rsi, 34
    add r11, 32
    inc rcx
    cmp rcx, r8
    jb 2b
    cmp qword ptr [rip+env_isa], 3
    jne 3f
    push rdi                        # the kernels of zk_zen4.s: eight blocks in turn
    lea rdi, [rdi+r8*2]
    shr rcx, 3
    call zk_tr8
    pop rdi
3:  add rdi, [rsp+24]
    dec rdx
    jnz 1b
    jmp loc_next

# From mv_begin (blas.s), in the place of its call of type_row_bytes (edi = the type of
# the rows, rsi = their elements; -> rax = the bytes of a row): the kernels of kfile.inc
# where they are in use.  Q8_0 rows in the order of the file take mv_type GT_Q8_0, so
# that mv_rows hands their activations out as for any other type; the timers of mv_run
# then count them as type 8, where the rows of qdot.s are type 31.
# Clobbers rax, rcx, rdx.
env_mv_fix:
    mov rcx, [rip+env_kf]
    test rcx, rcx
    jz type_row_bytes
    cmp edi, GT_Q8R
    jne 1f
    mov rax, [rcx]
    test rax, rax
    jz type_row_bytes
    mov [rip+mv_kern], rax
    mov rax, [rcx+8]
    mov [rip+mv_kern_m], rax
    mov qword ptr [rip+mv_type], GT_Q8_0
    jmp type_row_bytes
1:  lea eax, [rdi-GT_Q4_K]
    cmp eax, GT_Q6_K-GT_Q4_K
    ja type_row_bytes
    test rsi, 255
    jnz type_row_bytes
    mov rdx, [rcx+16+rax*8]
    mov [rip+mv_kern], rdx
    mov rdx, [rcx+40+rax*8]
    mov [rip+mv_kern_m], rdx
    jmp type_row_bytes

# From mv_act (blas.s), in the place of its jump to act_q8kp: the activation in the order
# the kernel of the product reads.  rax = mv_kern; the registers of act_q8 are set.
# Clobbers r9 and what the routine it goes to clobbers.
env_act:
    mov r9, [rip+env_kf]
    test r9, r9
    jz act_q8kp
    cmp rax, [r9]
    je 1f                           # Q8_0 rows
    mov r9, [rip+mv_type]
    sub r9, GT_Q4_K
    cmp r9, GT_Q6_K-GT_Q4_K
    jbe act_q8k                     # K blocks as the file holds them
    jmp act_q8kp
1:  cmp qword ptr [rip+env_isa], 3
    jne act_q8                      # in the order of the file
    push rdi
    push rcx
    call act_q8
    pop rcx
    pop rdi
    shr rcx, 8
    jmp zk_tr8                      # eight blocks in turn, as env_q8copy stores the rows

# From test-linear and test-linear-at (main.s), in the place of their call of find_tensor
# (rsi = the name, [rbp+16] too), and from the end of model_localize in the place of its
# call of tab_local: Q4ASM_TEST=localize.
# env_find_tensor: -> rax as find_tensor; clobbers what find_tensor clobbers, and every
# caller-saved register when it places the weights.  env_tab_local: clobbers what
# tab_local clobbers.  Other commands are not changed by the variable.
env_find_tensor:
    cmp qword ptr [rip+env_test], 0
    je find_tensor
    mov qword ptr [rip+env_tl], 1
    call model_localize
    mov qword ptr [rip+env_tl], 0
    mov rsi, [rbp+16]
    jmp find_tensor
env_tab_local:
    cmp qword ptr [rip+env_tl], 0
    je tab_local
    ret

# From ffn (model.s), in the place of the "mov rbp, [rip+ws_base]" of its loop over the
# tokens after the experts of the pass are counted.  -> rbp = ws_base.  Keeps rbx and
# r12 .. r15; clobbers the flags and, where it reads ahead, the other registers.
env_ffn:
    cmp qword ptr [rip+env_ahead], 0
    je 1f
    call exp_ahead
1:  mov rbp, [rip+ws_base]
    ret

# A model that does not fit into memory: the expert stacks stay in the mapped file and
# most of what a token needs of them is not in memory.  Read by page faults, a thread
# waits for the disk a few pages at a time.  So as soon as the experts of a pass are
# chosen (ex_cnt), the system is told which parts of the three stacks will be read
# (madvise, MADV_WILLNEED): it reads them ahead, all at once and in large pieces, while
# the products of gate and up are set up and run.  Changes no result.
# Keeps rbx, rbp, r12 .. r15; clobbers the other registers.
exp_ahead:
    push rbx
    push r12
    push r13
    push r14
    xor r12d, r12d                  # expert
1:  lea rax, [rip+ex_cnt]
    cmp dword ptr [rax+r12*4], 0
    je 4f
    mov r13d, offset X_FGE          # gate, up, down (constants of model.s: "offset", or
                                    # the assembler reads the memory at that address)
2:  mov rbx, [rip+cur_lt]
    mov rbx, [rbx+r13*8]
    mov edi, [rbx+T_TYPE]
    mov rsi, [rbx+T_DIMS]
    call type_row_bytes
    imul rax, [rbx+T_DIMS+8]        # bytes of one expert
    mov rdi, rax
    imul rdi, r12
    add rdi, [rbx+T_DATA]
    lea rsi, [rdi+rax]
    and rdi, -4096
    sub rsi, rdi
    mov edx, 3                      # MADV_WILLNEED
    mov eax, SYS_madvise            # a refusal changes nothing
    syscall
    inc r13d
    cmp r13d, offset X_FDE
    jbe 2b
4:  inc r12d
    cmp r12d, 256
    jb 1b
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# What AVX-512 added above fills a page, so that the kernels behind this file keep their
# places within a page (T-PLACE).
    .skip 4096-768
