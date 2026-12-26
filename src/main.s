# q4asm entry point.
#   q4asm list <files...>                     print the tensor table
#   q4asm dequant <tensor> <max> <files...>   write the first <max> elements as raw f32
#   q4asm test-linear <tensor> <files...>     write W x as raw f32, x[i] = ((37 i) mod 101 - 50) / 50
#   q4asm fwd <dump|-> <ids> <files...>     run the tokens (comma-separated ids) through the
#                                             model, print the argmax of the logits per position;
#                                             with a dump file, write the intermediate vectors
#   q4asm fwd-route <dump|-> <ids> <experts> <files...>
#                                             test hook: as fwd, with the experts of every block
#                                             taken from a file (tests/fwd_route.py)
#   q4asm test-exp                            write exp(x) as raw f32 for x = -90, -89.99, .. 90
#   q4asm test-math <file>                    the functions of math2.s and vec.s on the floats of a file
.include "defs.inc"

.section .rodata
s_usage:    .ascii "usage: q4asm [-t <threads>] [--lora <adapter.gguf> ...] <command>; commands:\n       q4asm list <model.gguf> [<second split file>]\n"
            .ascii "       q4asm dequant <tensor> <max elements> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm fwd <dump file or -> <id,id,...> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm test-linear <tensor> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm [--lora-scaled <adapter.gguf> <scale>] <command>\n"
            .asciz "       q4asm test-exp\n"
s_lora:     .asciz "--lora"
s_lora_scaled: .asciz "--lora-scaled"
s_list:     .asciz "list"
s_dequant:  .asciz "dequant"
s_tlinear:  .asciz "test-linear"
s_tlinear_at: .asciz "test-linear-at"
s_tlookup: .asciz "test-lookup"
s_texp:     .asciz "test-exp"
s_benchmv:  .asciz "bench-mv"
pn0: .asciz "Mcycles: hc "
pn1: .asciz " lin "
pn2: .asciz " att "
pn3: .asciz " ffn "
pn4: .asciz " head "
pn5: .asciz " ple "
pn6: .asciz " (matvec "
pn7: .asciz ") total "
.balign 8
pn8: .asciz " in-jobs "
pn9: .asciz " waiting-for-others "
prof_names: .quad pn0, pn1, pn2, pn3, pn4, pn5, pn6, pn7, pn8, pn9
s_type:     .asciz "type "
s_mcyc:     .asciz ": Mcycles "
s_mb:       .asciz " MB "
s_calls:    .asciz " calls "
s_tokenize: .asciz "tokenize"
s_serve:    .asciz "serve"
s_gen:      .asciz "gen"
s_mtp1:     .asciz "q4asm: draft block from "
s_nl:       .asciz "\n"
e_mtp_missing: .asciz "q4asm: the file of -M lacks a tensor of the draft block (blk.40)\n"
e_mtp_shape: .asciz "q4asm: a tensor of the draft block in the file of -M has another shape\n"
s_gen2:     .asciz "gen2"
s_gen2s:    .asciz "gen2s"
s_seqa:     .asciz "A: "
s_seqb:     .asciz "B: "
s_render:   .asciz "render"
s_toolcall: .asciz "toolcall"
s_state:    .asciz "state "
s_secjobs:  .asciz "in jobs (hc lin att ffn head ple rest): "
s_drafts:   .asciz "drafts "
s_accepted: .asciz " accepted "
s_fwd:      .asciz "fwd"
s_fwdr:     .asciz "fwd-route"
s_pos:      .asciz "pos "
s_argmax:   .asciz ": argmax "
.balign 4
f_50:       .float 50.0
f_step:     .float 0.01
f_m90:      .float -90.0
e_notensor: .asciz "q4asm: no tensor of that name\n"
# The constants of the test commands that came with D89 stand here, at the end, and the
# constants of this file fill a whole page more than they did before: the constants of
# the files behind it lie where they lay in their pages (docs/agent-engineering.md).
# What is added to them comes out of the .skip that ends them.
s_usage_tm: .asciz "       q4asm test-math <file of f32>\n"
s_tmath:    .asciz "test-math"
s_nomulti:  .ascii "q4asm: these rows have no kernel for several activations\n"
.equ s_nomulti_n, . - s_nomulti
# The usage text is written in three pieces: s_usage, these lines, and the line of
# test-math, which stays its last.  Every command and every option of docs/usage.md is
# named (tests/args_check.py compares).
s_usage_2:  .ascii "       q4asm env (without options)\n"
            .ascii "       q4asm serve <port> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm tokenize <text> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm gen <new tokens> <text> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm gen2 <new tokens> <text A> <text B> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm gen2s <new tokens> <text A> <text B> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm fwd-route <dump file or -> <id,id,...> <file of experts> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm render <request file> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm toolcall <request file> <text file> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm bench-mv <tensor> <rounds> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm test-linear-at <tensor> <first row> <rows> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm test-lookup <tensor> <row> <model.gguf> [<second split file>]\n"
            .ascii "       q4asm [-b <tokens per batch, 1 to 128>] [-s <drafts per round, auto, gain, code or hermes>] [-q <6, 5 or 4>] [-l] <command>\n"
            .ascii "       q4asm [-k <file>] [-c <kept conversations, 1 to 16>] [-K <seconds>] [-M <draft block.gguf>] [-F <file of token ids>] [-L <directory>] <command>\n"
            .asciz "       q4asm [-P] [-G] <command>; the options in any order, each once (--lora, --lora-scaled: eight in all)\n"
e_port:     .asciz "q4asm: the port of serve must be a number from 1 to 65535\n"
# The options of two characters, as _start reads them.  An entry: the name, the kind, for
# a number its lowest and its highest value, the variable the option sets (0: the count of
# threads, which stays in a register).  The place in the table is the option's bit in the
# set of those read; -t is the first.
.equ O_NAME, 0
.equ O_KIND, 2
.equ O_MIN, 3
.equ O_MAX, 4
.equ O_VAR, 8
.equ O_SIZE, 16
.equ OK_FLAG, 0                     # no value: the variable becomes 1
.equ OK_PATH, 1                     # a word: the variable gets its address
.equ OK_NUM, 2                      # a number from O_MIN to O_MAX: the variable gets it
.equ OK_SPEC, 3                     # -s: a number, auto, gain, code or hermes
.equ O_T, 0
.macro option name, kind, min, max, var
    .ascii "\name"
    .byte \kind, \min
    .long \max
    .quad \var
.endm
opt_tab:
    option "-t", OK_NUM, 0, 0xffffffff, 0           # threads (thread.s: 1 to 48)
    option "-b", OK_NUM, 1, TMAX, batch_n           # tokens per batch: fwd collects their ids in batch_ids
    option "-s", OK_SPEC, 0, 0, 0                   # speculative decoding
    option "-q", OK_NUM, 4, 6, lossy_bits           # lossy, fewer bits for the Q8_0 tensors
    option "-l", OK_FLAG, 0, 0, dump_logits_only    # dump files hold the logits only
    option "-k", OK_PATH, 0, 0, keep_path           # the server's kept conversations outlive it
    option "-c", OK_NUM, 1, N_PARK, n_park          # the most conversations kept besides the current one (zpark.s)
    option "-K", OK_NUM, 0, 2147483, keep_secs      # and are written when it was idle that many seconds (http.s gives poll the time in milliseconds, 31 bits)
    option "-M", OK_PATH, 0, 0, mtp_path            # the draft block (blk.40) from that file
    option "-F", OK_PATH, 0, 0, mtp_list            # token ids the draft head covers first
    option "-L", OK_PATH, 0, 0, req_dir             # every chat request is saved to that directory
    option "-P", OK_FLAG, 0, 0, tab_mem             # the lookup tables in private memory too
    option "-G", OK_FLAG, 0, 0, smp_plain           # the sampler without its short cuts (tests)
.equ O_N, (. - opt_tab) / O_SIZE
.skip 2432, 0

.bss
.lcomm batch_ids, TMAX*4
.lcomm batch_n, 8
.lcomm test_first, 8
.lcomm test_count, 8

.bss
.lcomm mtp_path, 8                # -M: file of the draft block, or 0
.globl mtp_list
.lcomm mtp_list, 8                # -F: file of token ids for the draft head, or 0
.globl req_dir
.lcomm req_dir, 8                 # -L: directory each chat request is saved to, or 0
.text
.globl _start
_start:
    mov rbx, [rsp]                  # argc
    lea rbp, [rsp+8]                # argv
    cmp rbx, 2
    jb .Lusage
    mov qword ptr [rip+batch_n], 1
    mov r14d, 24                    # threads: one per core of this server
    xor r13d, r13d                  # the options read so far, a bit each
# The options stand before the command, in any order, each at most once; --lora and
# --lora-scaled as often as there are adapters.  The first word that is no option is
# the command.  An option always has a word after it (its value, or the command), so
# the word read next exists.  The options of two characters are those of opt_tab.
.Lopt:
    mov rsi, [rbp+8]
    movzx eax, word ptr [rsi]
    lea rdi, [rip+opt_tab]
    xor ecx, ecx
1:  cmp ax, [rdi+O_NAME]
    je 2f
    add rdi, O_SIZE
    inc ecx
    cmp ecx, O_N
    jb 1b
    jmp .Lopt_lora
2:  cmp byte ptr [rsi+2], 0         # a longer word that begins like an option is none
    jne .Lopt_lora
    bts r13d, ecx                   # an option a second time
    jc .Lusage
    mov r8, [rdi+O_VAR]
    movzx edx, byte ptr [rdi+O_KIND]
    cmp edx, OK_FLAG
    jne 3f
    cmp rbx, 3                      # (a command has to follow)
    jb .Lusage
    mov qword ptr [r8], 1
    add rbp, 8
    dec rbx
    jmp .Lopt
3:  cmp rbx, 4                      # (a value and a command have to follow)
    jb .Lusage
    add rbp, 16                     # drop the option from the argument list
    sub rbx, 2
    mov rsi, [rbp]                  # its value
    cmp edx, OK_PATH
    jne 4f
    mov [r8], rsi
    jmp .Lopt
4:  cmp edx, OK_SPEC
    je .Lopt_s
    call opt_num                    # a number within the limits of the entry
    jc .Lusage
    movzx ecx, byte ptr [rdi+O_MIN]
    cmp rax, rcx
    jb .Lusage
    mov ecx, [rdi+O_MAX]
    cmp rax, rcx
    ja .Lusage
    test r8, r8
    jz 5f
    mov [r8], rax
    jmp .Lopt
5:  mov r14, rax                    # -t has no variable: pool_init gets the count, and says
    lea rax, [rip+env_tstr]         # what a count may be.  The "-t n" that env_start puts in
    cmp [rbp], rax                  # front of a line that does not begin with -t (zenv.s) is
    jne .Lopt                       # not an option of the line: the line may still have -t
    btr r13d, O_T
    jmp .Lopt
.Lopt_s:                            # -s, rsi = its value
    cmp dword ptr [rsi], 0x6f747561 # "-s auto": the drafting thresholds follow the running
    jne 32f                         # acceptance (gen.s, policy_auto)
    cmp byte ptr [rsi+4], 0
    jne 32f
    mov dword ptr [rip+sp_mode], 1
    jmp .Lopt
32: cmp dword ptr [rsi], 0x6d726568 # -s hermes, like code with a greedy chat default
    jne .Lcheck_code
    cmp word ptr [rsi+4], 0x7365
    jne 36f
    cmp byte ptr [rsi+6], 0
    jne 36f
    mov dword ptr [rip+gn_code], 2
    jmp .Lgain_common
.Lcheck_code:
    cmp dword ptr [rsi], 0x65646f63 # "-s code": LoRA greedy code generation
    jne .Lgain_default
    cmp byte ptr [rsi+4], 0
    jne 36f
    mov dword ptr [rip+gn_code], 1
    jmp .Lgain_common
.Lgain_default:
    cmp dword ptr [rsi], 0x6e696167 # "-s gain": drafts by what they are expected to gain (gen.s, gn_hook)
    jne 36f
    cmp byte ptr [rsi+4], 0
    jne 36f
.Lgain_common:
    mov dword ptr [rip+sp_mode], 2
    mov dword ptr [rip+sp_low], 0xbf800000  # no pause
    jmp .Lopt
36: call opt_num
    jc .Lusage
    mov [rip+spec_on], rax          # "-s 0": no speculative decoding
    test rax, rax
    jz .Lopt
    cmp rax, 4                      # -s 4: four drafts with thresholds of their own
    jne 33f
    call sp_four
    jmp .Lopt
33: cmp rax, 3
    jbe 30f
    mov eax, 3
30: mov [rip+sp_depth], rax         # -s N: at most N drafts per round
    jmp .Lopt
.Lopt_lora:
    mov rsi, [rbp+8]
    lea rdi, [rip+s_lora]
    call str_eq
    jne 68f
    cmp rbx, 4
    jb .Lusage
    mov rdi, [rbp+16]
    mov eax, 0x3f800000
    vmovd xmm0, eax
    call lora_register
    add rbp, 16
    sub rbx, 2
    jmp .Lopt
68: mov rsi, [rbp+8]
    lea rdi, [rip+s_lora_scaled]
    call str_eq
    jne 67f
    cmp rbx, 5
    jb .Lusage
    mov rsi, [rbp+24]
    call js_valid
    cmp eax, 3
    jne .Lusage
    mov rsi, [rbp+24]
    call js_ws
    call js_num
    vcvtsd2ss xmm0, xmm0, xmm0
    vmovd eax, xmm0
    and eax, 0x7fffffff
    cmp eax, 0x7f800000
    jae .Lusage
    mov rdi, [rbp+16]
    call lora_register
    add rbp, 24
    sub rbx, 3
    jmp .Lopt
67: mov rdi, r14
    call pool_init
    mov rsi, [rbp+8]
    lea rdi, [rip+s_texp]
    call str_eq
    je .Lcmd_texp
    cmp rbx, 3
    jb .Lusage
    mov rsi, [rbp+8]
    lea rdi, [rip+s_list]
    call str_eq
    je .Lcmd_list
    mov rsi, [rbp+8]
    lea rdi, [rip+s_dequant]
    call str_eq
    je .Lcmd_dequant
    mov rsi, [rbp+8]
    lea rdi, [rip+s_tlinear]
    call str_eq
    je .Lcmd_tlinear
    mov rsi, [rbp+8]
    lea rdi, [rip+s_tlinear_at]
    call str_eq
    je .Lcmd_tlinear_at
    mov rsi, [rbp+8]
    lea rdi, [rip+s_tlookup]
    call str_eq
    je .Lcmd_tlookup
    mov rsi, [rbp+8]
    lea rdi, [rip+s_tmath]
    call str_eq
    je .Lcmd_tmath
    mov rsi, [rbp+8]
    lea rdi, [rip+s_benchmv]
    call str_eq
    je .Lcmd_benchmv
    mov rsi, [rbp+8]
    lea rdi, [rip+s_fwd]
    call str_eq
    je .Lcmd_fwd
    mov rsi, [rbp+8]
    lea rdi, [rip+s_fwdr]
    call str_eq
    je .Lcmd_fwdr
    mov rsi, [rbp+8]
    lea rdi, [rip+s_tokenize]
    call str_eq
    je .Lcmd_tokenize
    mov rsi, [rbp+8]
    lea rdi, [rip+s_serve]
    call str_eq
    je .Lcmd_serve
    mov rsi, [rbp+8]
    lea rdi, [rip+s_gen2]
    call str_eq
    je .Lcmd_gen2
    mov rsi, [rbp+8]
    lea rdi, [rip+s_gen2s]
    call str_eq
    je .Lcmd_gen2s
    mov rsi, [rbp+8]
    lea rdi, [rip+s_gen]
    call str_eq
    je .Lcmd_gen
    mov rsi, [rbp+8]
    lea rdi, [rip+s_render]
    call str_eq
    je .Lcmd_render
    mov rsi, [rbp+8]
    lea rdi, [rip+s_toolcall]
    call str_eq
    je .Lcmd_toolcall
.Lusage:
    call out_flush
    lea rsi, [rip+s_usage]          # (the text stands in three pieces: see the end of the
    call err_cstr                   # constants)
    lea rsi, [rip+s_usage_2]
    call err_cstr
    lea rsi, [rip+s_usage_tm]
    jmp die
.Lport:
    lea rsi, [rip+e_port]
    jmp die

# rsi = a word -> rax = the number it is, in decimal, and the carry flag clear; the carry
# flag set when the word is empty, has a character that is no digit, or is a number that
# does not fit in 64 bits.  Clobbers rcx, rdx, rsi.
opt_num:
    xor eax, eax
    cmp byte ptr [rsi], 1           # (carry: the word is empty)
    jb 3f
1:  movzx ecx, byte ptr [rsi]
    sub ecx, '0'
    cmp ecx, 9
    ja 2f
    mov edx, 10
    mul rdx
    jc 3f
    add rax, rcx
    jc 3f
    inc rsi
    jmp 1b
2:  cmp byte ptr [rsi], 0           # the end of the word (no carry), or another character
    je 3f
    stc
3:  ret

.Lcmd_serve:                        # q4asm serve <port> <files...>
    cmp rbx, 4
    jb .Lusage
    mov rsi, [rbp+16]               # the port, before the files are loaded: 1 .. 65535 (the
    call opt_num                    # socket address has 16 bits for it, and 0 would leave
    jc .Lport                       # the choice to the system)
    dec rax
    cmp rax, 65535
    jae .Lport
    mov qword ptr [rip+out_serves], 1   # from here on lost output does not end the run (zzio.s)
    mov r12d, 3
    call load_files
    call tok_init
    call model_init
    call model_localize
    call chat_init
    call gen_init
    call keep_read
    mov rsi, [rbp+16]
    call parse_u64                  # (checked above)
    mov rdi, rax
    call serve

# The file rdi as zero-terminated text -> rax = address, rdx = length.
read_text:
    push rbx
    push r12
    call map_file
    mov rbx, rax
    mov r12, rdx
    lea rdi, [rdx+1]
    call alloc
    mov rdi, rax
    mov rsi, rbx
    mov rcx, r12
    rep movsb
    mov rdx, r12
    pop r12
    pop rbx
    ret

.Lcmd_render:                       # q4asm render <request file> <files...>: the prompt of a
    cmp rbx, 4                      # chat request as text, special tokens by their names
    jb .Lusage
    mov r12d, 3
    call load_files
    call tok_init
    call model_init
    call chat_init
    mov rdi, [rbp+16]
    call read_text
    mov rdi, rax
    call chat_render
    mov r12, rax
    mov r13, rdx
1:  cmp r12, r13
    jae 3f
    movzx eax, byte ptr [r12]
    cmp al, 0xff
    je 2f
    call out_char
    inc r12
    jmp 1b
2:  mov edi, [r12+1]
    call tok_piece
    mov rsi, rax
    call write_all
    add r12, 5
    jmp 1b
3:  call out_flush
    jmp exit_ok

.Lcmd_toolcall:                     # q4asm toolcall <request file> <text file> <files...>:
    cmp rbx, 5                      # the tool_calls element for a tool-call text of the model
    jb .Lusage
    mov r12d, 4
    call load_files
    call tok_init
    call model_init
    call chat_init
    mov rdi, [rbp+24]
    call read_text
    push rax
    push rdx
    mov rdi, [rbp+16]
    call read_text
    mov rdi, rax
    pop rdx
    pop rsi
    call chat_toolcall
    mov rsi, rax
    sub rdx, rax
    call write_all
    mov al, 10
    call out_char
    call out_flush
    jmp exit_ok

.Lcmd_gen:                          # q4asm gen <n> <text> <files...>: greedy ids after a raw prompt
    cmp rbx, 5
    jb .Lusage
    mov r12d, 4
    call load_files
    call tok_init
    call model_init
    call model_localize
    call gen_init
    mov edi, 1 << 20
    call alloc
    mov r13, rax
    mov rsi, [rbp+24]
    xor edx, edx
1:  cmp byte ptr [rsi+rdx], 0
    je 2f
    inc rdx
    jmp 1b
2:  mov rdi, r13
    mov ecx, 1 << 18
    call tok_encode
    push rax
    mov rdi, r13                    # as the server does with a prompt (D57)
    mov rsi, rax
    call mtp_follow
    pop rdx
    mov rsi, r13
    call gen_feed
    cmp rax, -1
    je .Lusage
    mov rsi, [rbp+16]
    call parse_u64
    mov r14, rax
    mov r15, [rip+seq_n]            # where the state checksum is taken: behind what a last
    lea r15, [r15+r14+16]           # round of 15 accepted drafts leaves in the sequence
    vxorps xmm0, xmm0, xmm0
    vmovss [rip+smp_temp], xmm0     # greedy
    call gen_begin
3:  test r14, r14
    jz 4f
    mov rdi, -2
    mov rsi, -2
    call gen_next
    cmp rax, -1
    je 4f
    call out_u64
    mov al, ' '
    call out_char
    call out_flush
    dec r14
    jmp 3b
4:  mov al, 10
    call out_char
    lea rsi, [rip+s_drafts]
    call out_cstr
    mov rax, [rip+sp_drafts]
    call out_u64
    lea rsi, [rip+s_accepted]
    call out_cstr
    mov rax, [rip+sp_accepts]
    call out_u64
    mov al, 10
    call out_char
    # Plain steps up to a fixed length of the sequence, then a checksum of the logits
    # there, which depend on the state the generation left, and of the pooled keys: two
    # runs of the same text can be compared (T-SPEC).
    mov qword ptr [rip+spec_on], 0
6:  cmp [rip+seq_n], r15
    jae 61f
    mov rdi, -2
    mov rsi, -2
    call gen_next
    cmp rax, -1
    jne 6b
61: mov rsi, [rip+cur_logits]
    xor eax, eax
    test rsi, rsi
    jz 51f
    mov rcx, [rip+n_vocab]
5:  mov edx, [rsi]
    rol rax, 5
    xor rax, rdx
    add rsi, 4
    dec rcx
    jnz 5b
51: push rax                        # and of the pooled keys the sparse attention selects from
    call state_hash
    pop rdx
    rol rdx, 7
    xor rax, rdx
    push rax
    lea rsi, [rip+s_state]
    call out_cstr
    pop rax
    call out_u64
    mov al, 10
    call out_char
    jmp 7f

# q4asm gen2 <n> <text A> <text B> <files...>: two sequences in the model at once.  The
# prompts are processed together, 9 tokens of A and 5 of B a pass, then n greedy tokens of
# each are generated, one of each a pass (fwd_batch2).  gen2s does the same with a pass
# for each sequence.  Both print the ids and a checksum of each sequence's state: they
# must print the same, and the ids of `-s 0 gen` for each text (T-TWO).
.bss
.lcomm g2_a, 8                      # ids of the two prompts, their number, how many are processed
.lcomm g2_b, 8
.lcomm g2_na, 8
.lcomm g2_nb, 8
.lcomm g2_ia, 8
.lcomm g2_ib, 8
.lcomm g2_ta, 8                     # the next token of each
.lcomm g2_tb, 8
.lcomm g2_solo, 8
.lcomm g2_oa, 8                     # the generated ids
.lcomm g2_ob, 8
.lcomm g2_buf, 8
.text
.Lcmd_gen2s:
    mov qword ptr [rip+g2_solo], 1
.Lcmd_gen2:
    cmp rbx, 6
    jb .Lusage
    mov r12d, 5
    call load_files
    call tok_init
    call model_init
    call model_localize
    mov edi, 1 << 20
    call alloc
    mov [rip+g2_a], rax
    mov rdi, rax
    mov rsi, [rbp+24]
    call .Lg2_enc
    mov [rip+g2_na], rax
    mov edi, 1 << 20
    call alloc
    mov [rip+g2_b], rax
    mov rdi, rax
    mov rsi, [rbp+32]
    call .Lg2_enc
    mov [rip+g2_nb], rax
    mov edi, 1 << 20
    call alloc
    mov [rip+g2_oa], rax
    mov edi, 1 << 20
    call alloc
    mov [rip+g2_ob], rax
    mov rdi, [rip+state_size]
    call alloc
    mov [rip+g2_buf], rax
    mov rsi, [rbp+16]
    call parse_u64
    mov r14, rax                    # tokens to generate
    cmp r14, 1 << 17
    ja .Lusage
1:  mov rsi, [rip+g2_na]            # the prompts
    sub rsi, [rip+g2_ia]
    cmp rsi, 9
    jbe 2f
    mov esi, 9
2:  mov rcx, [rip+g2_nb]
    sub rcx, [rip+g2_ib]
    cmp rcx, 5
    jbe 3f
    mov ecx, 5
3:  mov rax, rsi
    or rax, rcx
    jz 4f
    mov rdi, [rip+g2_ia]
    add [rip+g2_ia], rsi
    shl rdi, 2
    add rdi, [rip+g2_a]
    mov rdx, [rip+g2_ib]
    add [rip+g2_ib], rcx
    shl rdx, 2
    add rdx, [rip+g2_b]
    call .Lg2_round
    jmp 1b
4:  xor r15d, r15d                  # generation
5:  cmp r15, r14
    jae 6f
    mov rax, [rip+g2_oa]
    mov ecx, [rip+g2_ta]
    mov [rax+r15*4], ecx
    mov rax, [rip+g2_ob]
    mov ecx, [rip+g2_tb]
    mov [rax+r15*4], ecx
    lea rdi, [rip+g2_ta]
    mov esi, 1
    lea rdx, [rip+g2_tb]
    mov ecx, 1
    call .Lg2_round
    inc r15
    jmp 5b
6:  lea rsi, [rip+s_seqa]
    mov r13, [rip+g2_oa]
    call .Lg2_line
    lea rsi, [rip+s_seqb]
    mov r13, [rip+g2_ob]
    call .Lg2_line
    lea rsi, [rip+s_seqa]
    call .Lg2_state
    call model_swap
    lea rsi, [rip+s_seqb]
    call .Lg2_state
    jmp exit_ok
.Lg2_enc:                           # rdi = buffer, rsi = text -> rax = its tokens
    xor edx, edx
1:  cmp byte ptr [rsi+rdx], 0
    je 2f
    inc rdx
    jmp 1b
2:  mov ecx, 1 << 18
    jmp tok_encode
.Lg2_line:                          # rsi = name, r13 = ids: the r14 ids on a line
    call out_cstr
    xor r12d, r12d
1:  cmp r12, r14
    jae 2f
    mov eax, [r13+r12*4]
    call out_u64
    mov al, ' '
    call out_char
    inc r12
    jmp 1b
2:  mov al, 10
    call out_char
    jmp out_flush
.Lg2_state:                         # rsi = name: a checksum of the state of the sequence in the model
    call out_cstr
    lea rsi, [rip+s_state]
    call out_cstr
    mov rdi, [rip+g2_buf]
    call state_save
    mov rsi, [rip+g2_buf]
    mov rcx, [rip+state_size]
    shr rcx, 3
    xor eax, eax
1:  rol rax, 5
    xor rax, [rsi]
    add rsi, 8
    dec rcx
    jnz 1b
    push rax
    call state_hash
    pop rdx
    rol rdx, 7
    xor rax, rdx
    call out_u64
    mov al, 10
    call out_char
    jmp out_flush
# A round: rsi tokens of A at rdi and rcx tokens of B at rdx (either number may be 0)
# through the model, together or (gen2s, or when one has none) one after the other; the
# most likely next token of each to g2_ta, g2_tb.
.Lg2_round:
    push rbx
    push r12
    push r13
    push r15
    mov r12, rsi
    mov r13, rcx
    mov rbx, rdx
    test r12, r12
    jz 3f
    test r13, r13
    jz 1f
    cmp qword ptr [rip+g2_solo], 0
    jne 1f
    call fwd_batch2
    call .Lg2_take_a
    call model_swap
    call .Lg2_take_b
    call model_swap
    jmp 9f
1:  mov rsi, r12
    call fwd_batch
    call .Lg2_take_a
3:  test r13, r13
    jz 9f
    call model_swap
    mov rdi, rbx
    mov rsi, r13
    call fwd_batch
    call .Lg2_take_b
    call model_swap
9:  pop r15
    pop r13
    pop r12
    pop rbx
    ret
.Lg2_take_a:                        # the next token after the r12 tokens of the sequence in the model
    mov r15, r12
    call .Lg2_argmax
    push rax                        # the commit reads the ids of the pass: the new token afterwards
    mov rdi, r12
    call fwd_commit
    pop rax
    mov [rip+g2_ta], rax
    ret
.Lg2_take_b:
    mov r15, r13
    call .Lg2_argmax
    push rax                        # the commit reads the ids of the pass: the new token afterwards
    mov rdi, r13
    call fwd_commit
    pop rax
    mov [rip+g2_tb], rax
    ret
.Lg2_argmax:                        # r15 = tokens of the sequence in the last pass -> rax
    lea rsi, [r15-1]
    imul rsi, [rip+ws_size]
    add rsi, [rip+ws_base]
    add rsi, [rip+o_logits]
    mov rcx, [rip+n_vocab]
    vmovss xmm0, [rsi]
    xor edx, edx
    mov eax, 1
1:  vmovss xmm1, [rsi+rax*4]
    vucomiss xmm1, xmm0
    jbe 2f
    vmovaps xmm0, xmm1
    mov edx, eax
2:  inc rax
    cmp rax, rcx
    jb 1b
    mov eax, edx
    ret

.Lcmd_tokenize:                     # q4asm tokenize <text> <files...>: print the token ids
    cmp rbx, 4
    jb .Lusage
    mov r12d, 3
    call load_files
    call tok_init
    mov edi, 4 << 20
    call alloc
    mov r13, rax
    mov rsi, [rbp+16]
    xor edx, edx
1:  cmp byte ptr [rsi+rdx], 0
    je 2f
    inc rdx
    jmp 1b
2:  mov rdi, r13
    mov ecx, 1 << 20
    call tok_encode
    mov r14, rax
    xor r12d, r12d
3:  cmp r12, r14
    jae 4f
    mov eax, [r13+r12*4]
    call out_u64
    mov al, ' '
    call out_char
    inc r12
    jmp 3b
4:  mov al, 10
    call out_char
    jmp exit_ok

.Lcmd_fwdr:
    cmp rbx, 6
    jb .Lusage
    mov rdi, [rbp+32]
    call route_load
    mov r12d, 5
    jmp 6f
.Lcmd_fwd:
    cmp rbx, 5
    jb .Lusage
    mov r12d, 4
6:  call load_files
    call model_init
    call model_localize
    mov rdi, [rbp+16]
    cmp word ptr [rdi], '-'         # "-" and the terminator: no dump file
    je 1f
    call dump_open
1:  mov r13, [rbp+24]               # cursor in the id list
    xor r15d, r15d                  # position
2:  xor r12d, r12d                  # collect a batch of ids
3:  mov rsi, r13
    call parse_u64
    cmp rsi, r13
    je .Lusage
    mov r13, rsi
    lea rcx, [rip+batch_ids]
    mov [rcx+r12*4], eax
    inc r12
    cmp byte ptr [r13], 0
    je 4f
    cmp byte ptr [r13], ','
    jne .Lusage                     # only digits and commas
    inc r13
    cmp r12, [rip+batch_n]
    jb 3b
4:  lea rdi, [rip+batch_ids]
    mov rsi, r12
    call fwd_batch
    xor r14d, r14d                  # token of the batch
5:  mov rsi, r14
    imul rsi, [rip+ws_size]
    add rsi, [rip+ws_base]
    add rsi, [rip+o_logits]
    mov rcx, [rip+n_vocab]
    vmovss xmm0, [rsi]
    xor edx, edx
    mov eax, 1
6:  cmp rax, rcx
    jae 8f
    vmovss xmm1, [rsi+rax*4]
    vucomiss xmm1, xmm0
    jbe 9f
    vmovaps xmm0, xmm1
    mov rdx, rax
9:  inc rax
    jmp 6b
8:  push rdx
    lea rsi, [rip+s_pos]
    call out_cstr
    mov rax, r15
    call out_u64
    lea rsi, [rip+s_argmax]
    call out_cstr
    pop rax
    call out_u64
    mov al, 10
    call out_char
    inc r15
    inc r14
    cmp r14, r12
    jb 5b
    call out_flush
    mov rdi, r12
    call fwd_commit
    cmp byte ptr [r13-1], ','
    jne 7f
    cmp byte ptr [r13], 0
    jne 2b
7:
.Ltimers:
    xor r12d, r12d                  # section timer, millions of cycles
8:  lea rax, [rip+prof_names]
    mov rsi, [rax+r12*8]
    call out_cstr
    lea rax, [rip+prof]
    mov rax, [rax+r12*8]
    xor edx, edx
    mov ecx, 1000000
    div rcx
    call out_u64
    inc r12
    cmp r12, P_N+2
    jb 8b
    mov al, 10
    call out_char
    lea rsi, [rip+s_secjobs]        # of the sections, the part inside jobs
    call out_cstr
    xor r12d, r12d
81: lea rax, [rip+prof_sj]
    mov rax, [rax+r12*8]
    xor edx, edx
    mov ecx, 1000000
    div rcx
    call out_u64
    mov al, ' '
    call out_char
    inc r12
    cmp r12, 7
    jb 81b
    mov al, 10
    call out_char
    xor r12d, r12d                  # per element type: Mcycles, MB, calls
9:  imul rax, r12, 24
    lea rcx, [rip+prof2]
    lea r13, [rcx+rax]
    cmp qword ptr [r13+16], 0
    je 10f
    lea rsi, [rip+s_type]
    call out_cstr
    mov rax, r12
    call out_u64
    lea rsi, [rip+s_mcyc]
    call out_cstr
    mov rax, [r13]
    xor edx, edx
    mov ecx, 1000000
    div rcx
    call out_u64
    lea rsi, [rip+s_mb]
    call out_cstr
    mov rax, [r13+8]
    shr rax, 20
    call out_u64
    lea rsi, [rip+s_calls]
    call out_cstr
    mov rax, [r13+16]
    call out_u64
    mov al, 10
    call out_char
10: inc r12
    cmp r12, 32
    jb 9b
    jmp exit_ok

.Lcmd_tlinear_at:
    cmp rbx, 6
    jb .Lusage
    mov rsi, [rbp+24]
    call parse_u64
    mov [rip+test_first], rax
    mov rsi, [rbp+32]
    call parse_u64
    test rax, rax
    jz .Lusage
    mov [rip+test_count], rax
    mov r12d, 5
    jmp .Ltest_linear
.Lcmd_tlinear:
    cmp rbx, 4
    jb .Lusage
    mov r12d, 3
.Ltest_linear:
    call load_files
    mov rsi, [rbp+16]
    call env_find_tensor            # find_tensor; with Q4ASM_TEST=localize the weights are
                                    # placed first, as a model run places them (zenv.s)
    test rax, rax
    jz .Lnotensor
    mov r13, rax
    mov rax, [rip+test_count]
    test rax, rax
    jnz 3f
    mov rax, [r13+T_DIMS+8]
    mov [rip+test_count], rax
3:  mov rax, [rip+test_first]
    xor edx, edx
    div qword ptr [r13+T_DIMS+8]
    cmp rax, [r13+T_DIMS+16]
    jae .Lusage
    add rdx, [rip+test_count]
    jc .Lusage
    cmp rdx, [r13+T_DIMS+8]
    ja .Lusage
    cmp qword ptr [rip+batch_n], 1
    ja .Ltest_linear_b
    mov rdi, [r13+T_DIMS]
    shl rdi, 2
    call alloc
    mov r14, rax                    # x
    xor ecx, ecx
1:  cmp rcx, [r13+T_DIMS]
    jae 2f
    imul rax, rcx, 37
    xor edx, edx
    mov esi, 101
    div rsi
    sub rdx, 50
    vcvtsi2ss xmm0, xmm0, rdx
    vdivss xmm0, xmm0, [rip+f_50]
    vmovss [r14+rcx*4], xmm0
    inc rcx
    jmp 1b
2:  mov rdi, [rip+test_count]
    shl rdi, 2
    call alloc
    mov r15, rax                    # y
    mov rdi, r13
    mov rsi, r14
    mov rdx, r15
    mov rcx, [rip+test_first]
    mov r8, [rip+test_count]
    call linear_at
    mov rsi, r15
    mov rdx, [rip+test_count]
    shl rdx, 2
    call write_all
    jmp exit_ok

# test-linear and test-linear-at with -b N, N > 1: the same rows against N activations,
# activation k being x[i] = ((37 i + 11 k) mod 101 - 50) / (50 + 10 ((i / 256 + 3 k) mod 7)),
# so that the blocks of 256 and the activations differ in their scales.  First as one
# product with N pairs (the kernels for several activations), then as N products of one
# pair.  Writes the N results of the first, then the N of the second; a batch computes
# what a single pass does, so the two halves must be the same bit for bit (T-KFILE).
# Where the type of the rows has no kernel for several activations, the first product is
# N passes too, and a line on standard error says so.  r13 = the tensor.
.Ltest_linear_b:
    mov rdi, [r13+T_DIMS]
    imul rdi, [rip+batch_n]
    shl rdi, 2
    call alloc
    mov r14, rax                    # x of every activation
    mov rdi, rax
    xor r12d, r12d                  # k
1:  xor ecx, ecx
2:  cmp rcx, [r13+T_DIMS]
    jae 3f
    imul rax, rcx, 37
    imul rdx, r12, 11
    add rax, rdx
    xor edx, edx
    mov esi, 101
    div rsi
    sub rdx, 50
    vcvtsi2ss xmm0, xmm0, rdx
    mov rax, rcx
    shr rax, 8
    lea rdx, [r12+r12*2]
    add rax, rdx
    xor edx, edx
    mov esi, 7
    div rsi
    imul rdx, rdx, 10
    add rdx, 50
    vcvtsi2ss xmm1, xmm1, rdx
    vdivss xmm0, xmm0, xmm1
    vmovss [rdi], xmm0
    add rdi, 4
    inc rcx
    jmp 2b
3:  inc r12
    cmp r12, [rip+batch_n]
    jb 1b
    mov rdi, [rip+test_count]
    imul rdi, [rip+batch_n]
    shl rdi, 3
    call alloc
    mov r15, rax                    # y: 2 N vectors
    mov rdi, r13
    call mv_begin
    cmp qword ptr [rip+mv_kern_m], 0
    jne 40f
    mov eax, SYS_write
    mov edi, 2
    lea rsi, [rip+s_nomulti]
    mov edx, s_nomulti_n
    syscall
40: xor r12d, r12d
4:  mov rsi, [r13+T_DIMS]
    shl rsi, 2
    imul rsi, r12
    add rsi, r14
    mov rdi, r12
    call mv_act
    inc r12
    cmp r12, [rip+batch_n]
    jb 4b
    mov rdi, r13
    mov rsi, [rip+test_first]
    mov rdx, [rip+test_count]
    call mv_seg
    xor r12d, r12d
5:  mov rsi, [rip+test_count]
    shl rsi, 2
    imul rsi, r12
    add rsi, r15
    mov rdi, r12
    call mv_pair
    inc r12
    cmp r12, [rip+batch_n]
    jb 5b
    call mv_run
    xor r12d, r12d                  # a product for every activation
6:  mov rdi, r13
    call mv_begin
    mov rsi, [r13+T_DIMS]
    shl rsi, 2
    imul rsi, r12
    add rsi, r14
    xor edi, edi
    call mv_act
    mov rdi, r13
    mov rsi, [rip+test_first]
    mov rdx, [rip+test_count]
    call mv_seg
    mov rsi, [rip+batch_n]
    add rsi, r12
    imul rsi, [rip+test_count]
    shl rsi, 2
    add rsi, r15
    xor edi, edi
    call mv_pair
    call mv_run
    inc r12
    cmp r12, [rip+batch_n]
    jb 6b
    mov rsi, r15
    mov rdx, [rip+test_count]
    imul rdx, [rip+batch_n]
    shl rdx, 3
    call write_all
    jmp exit_ok

# test-lookup <tensor> <row> <files...>: dequantized embedding plus LoRA.
.Lcmd_tlookup:
    cmp rbx, 5
    jb .Lusage
    mov rsi, [rbp+24]
    call parse_u64
    mov r14, rax
    mov r12d, 4
    call load_files
    mov rsi, [rbp+16]
    call find_tensor
    test rax, rax
    jz .Lnotensor
    mov r13, rax
    cmp r14, [r13+T_DIMS+8]
    jae .Lusage
    mov rdi, [r13+T_DIMS]
    shl rdi, 2
    call alloc
    mov r15, rax
    mov edi, [r13+T_TYPE]
    mov rsi, [r13+T_DIMS]
    call type_row_bytes
    imul rax, r14
    mov rsi, [r13+T_DATA]
    add rsi, rax
    mov edi, [r13+T_TYPE]
    mov rdx, r15
    mov rcx, [r13+T_DIMS]
    call dequant
    mov rdi, r13
    mov rsi, r14
    mov rdx, r15
    call lora_lookup
    mov rsi, r15
    mov rdx, [r13+T_DIMS]
    shl rdx, 2
    call write_all
    jmp exit_ok

# q4asm [-b N] bench-mv <tensor> <n> <files...>: the product of one tensor n times, placed
# and stored as the server has it, then the timers (bytes and cycles per element type).
# With -b N the product has N activations, as a segment has in a batch of N tokens.
.Lcmd_benchmv:
    cmp rbx, 5
    jb .Lusage
    mov r12d, 4
    call load_files
    call model_init
    call model_localize
    mov rsi, [rbp+16]
    call find_tensor
    test rax, rax
    jz .Lnotensor
    mov r13, rax
    mov rdi, [r13+T_DIMS]
    shl rdi, 2
    call alloc
    mov r14, rax                    # x
    xor ecx, ecx
1:  cmp rcx, [r13+T_DIMS]
    jae 2f
    imul rax, rcx, 37
    xor edx, edx
    mov esi, 101
    div rsi
    sub rdx, 50
    vcvtsi2ss xmm0, xmm0, rdx
    vdivss xmm0, xmm0, [rip+f_50]
    vmovss [r14+rcx*4], xmm0
    inc rcx
    jmp 1b
2:  mov rdi, [r13+T_DIMS+8]
    shl rdi, 2
    imul rdi, [rip+batch_n]
    call alloc
    mov r15, rax                    # y, one vector per activation
    mov rsi, [rbp+24]
    call parse_u64
    mov r12, rax
3:  xor ebx, ebx                    # every tensor of the same shape and type, so that the
4:  cmp rbx, [rip+n_tensors]        # weights of a round do not stay in the caches
    jae 6f
    mov rdi, rbx
    shl rdi, T_SHIFT
    lea rax, [rip+tensors]
    add rdi, rax
    mov rax, [r13+T_DIMS]
    cmp rax, [rdi+T_DIMS]
    jne 5f
    mov rax, [r13+T_DIMS+8]
    cmp rax, [rdi+T_DIMS+8]
    jne 5f
    mov rax, [r13+T_DIMS+16]
    cmp rax, [rdi+T_DIMS+16]
    jne 5f
    mov eax, [r13+T_TYPE]
    cmp eax, [rdi+T_TYPE]
    jne 5f
    push r12
    push r13
    mov r13, rdi
    call mv_begin
    xor r12d, r12d
7:  mov rdi, r12
    mov rsi, r14
    call mv_act
    inc r12
    cmp r12, [rip+batch_n]
    jb 7b
    mov rdi, r13
    xor esi, esi
    mov rdx, [r13+T_DIMS+8]
    call mv_seg
    xor r12d, r12d
8:  mov rsi, [r13+T_DIMS+8]
    shl rsi, 2
    imul rsi, r12
    add rsi, r15
    mov rdi, r12
    call mv_pair
    inc r12
    cmp r12, [rip+batch_n]
    jb 8b
    call mv_run
    pop r13
    pop r12
5:  inc rbx
    jmp 4b
6:  dec r12
    jnz 3b
    jmp .Ltimers

.Lcmd_texp:
    mov edi, 18001*4
    call alloc
    mov r15, rax
    xor r12d, r12d
1:  vcvtsi2ss xmm0, xmm0, r12d
    vmulss xmm0, xmm0, [rip+f_step]
    vaddss xmm0, xmm0, [rip+f_m90]
    call expf
    vmovss [r15+r12*4], xmm0
    inc r12d
    cmp r12d, 18001
    jb 1b
    mov rsi, r15
    mov edx, 18001*4
    call write_all
    jmp exit_ok

# q4asm test-math <file>: the functions of math2.s and vec.s on the N floats x of a file
# (N at least 40), for a check against an oracle (T-MATH).  M = N rounded down to a multiple
# of 8, Q = N / 4 rounded down to one.  Writes, as raw f32 and in this order:
#   sigmoidf(x[i]), siluf(x[i]), softplusf(x[i])     N values each
#   sincos(|x[i]|)                                   N pairs: sin, cos
#   vec_silu, vec_sigmoid of x; swiglu(x, x)         N values each
#   vec_mul(x, x)                                    M values
#   vec_scale of x by x[0]                           N values
#   rms_norm of x[0 .. M) without weights            M values, then the scale it returns
#   rms_norm of x[0 .. M) with the weights x         M values, then the scale
#   rms_norm4 of x[0 .. 4Q) with the weights x       4 Q values
#   f16_round of x[0 .. M)                           M values
# The norms take eps = 1e-6.
.Lcmd_tmath:
    cmp rbx, 3
    jb .Lusage
    mov rdi, [rbp+16]
    call map_file
    mov r12, rax                    # x
    mov r13, rdx
    shr r13, 2                      # N
    cmp r13, 40
    jb .Lusage
    lea rdi, [r13*8+64]
    call alloc
    mov r14, rax                    # the results of one function
    lea r15, [rip+sigmoidf]
    call tm_scalar
    lea r15, [rip+siluf]
    call tm_scalar
    lea r15, [rip+softplusf]
    call tm_scalar
    xor ebx, ebx
1:  vmovss xmm0, [r12+rbx*4]
    vandps xmm0, xmm0, [rip+tm_abs]
    call sincos
    vmovss [r14+rbx*8], xmm0
    vmovss [r14+rbx*8+4], xmm1
    inc rbx
    cmp rbx, r13
    jb 1b
    lea rdx, [r13*8]
    call tm_out
    call tm_copy
    mov rsi, r14
    mov rcx, r13
    call vec_silu
    lea rdx, [r13*4]
    call tm_out
    call tm_copy
    mov rsi, r14
    mov rcx, r13
    call vec_sigmoid
    lea rdx, [r13*4]
    call tm_out
    call tm_copy
    mov rsi, r14
    mov rdx, r12
    mov rcx, r13
    call swiglu
    lea rdx, [r13*4]
    call tm_out
    mov rbp, r13
    and rbp, -8                     # M
    call tm_copy
    mov rsi, r14
    mov rdx, r12
    mov rcx, rbp
    call vec_mul
    lea rdx, [rbp*4]
    call tm_out
    call tm_copy
    vmovss xmm0, [r12]
    mov rsi, r14
    mov rcx, r13
    call vec_scale
    lea rdx, [r13*4]
    call tm_out
    mov rsi, r12
    mov rdx, r14
    mov rcx, rbp
    xor r8d, r8d
    vmovss xmm0, [rip+tm_eps]
    call rms_norm
    vmovss [r14+rbp*4], xmm0
    lea rdx, [rbp*4+4]
    call tm_out
    mov rsi, r12
    mov rdx, r14
    mov rcx, rbp
    mov r8, r12
    vmovss xmm0, [rip+tm_eps]
    call rms_norm
    vmovss [r14+rbp*4], xmm0
    lea rdx, [rbp*4+4]
    call tm_out
    mov rbx, r13
    shr rbx, 2
    and rbx, -8                     # Q
    mov rsi, r12
    mov rdx, r14
    mov rcx, rbx
    mov r8, r12
    vmovss xmm0, [rip+tm_eps]
    call rms_norm4
    mov rdx, rbx
    shl rdx, 4
    call tm_out
    call tm_copy
    mov rsi, r14
    mov rcx, rbp
    call f16_round
    lea rdx, [rbp*4]
    call tm_out
    jmp exit_ok
# r15 = a function of xmm0: its value for every x, written.  Clobbers what it clobbers, rbx.
tm_scalar:
    xor ebx, ebx
1:  vmovss xmm0, [r12+rbx*4]
    call r15
    vmovss [r14+rbx*4], xmm0
    inc rbx
    cmp rbx, r13
    jb 1b
    lea rdx, [r13*4]
tm_out:                             # write rdx bytes of the results
    mov rsi, r14
    jmp write_all
tm_copy:                            # x to where the results go
    mov rdi, r14
    mov rsi, r12
    mov rcx, r13
    jmp vec_copy
tm_abs:     .long 0x7fffffff, 0, 0, 0
tm_eps:     .float 1.0e-6

.Lcmd_list:
    mov qword ptr [rip+opt_list], 1
    mov r12d, 2
    call load_files
    jmp exit_ok

.Lcmd_dequant:
    cmp rbx, 5
    jb .Lusage
    mov r12d, 4
    call load_files
    mov rsi, [rbp+16]
    call find_tensor
    test rax, rax
    jz .Lnotensor
    mov r13, rax                    # table entry
    mov rsi, [rbp+24]
    call parse_u64
    mov r14, rax
    mov rdi, r13
    call tensor_count
    cmp r14, rax
    cmova r14, rax
    and r14, -256                   # whole blocks only
    lea rdi, [r14*4]
    call alloc
    mov r15, rax
    mov edi, [r13+T_TYPE]
    mov rsi, [r13+T_DATA]
    mov rdx, r15
    mov rcx, r14
    call dequant
    mov rsi, r15
    lea rdx, [r14*4]
    call write_all
    jmp exit_ok
.Lnotensor:
    lea rsi, [rip+e_notensor]
    jmp die

# Load argv[r12 .. argc-1] as model files.
load_files:
1:  cmp r12, rbx
    jae 2f
    mov rdi, [rbp+r12*8]
    call gguf_load
    inc r12
    jmp 1b
2:  lea rax, [rip+gn_cal]           # the table of -s gain, unless the file of -M brings one
    mov [rip+gn_calp], rax
    cmp qword ptr [rip+mtp_path], 0
    je 3f
    call mtp_merge
3:  jmp lora_load

.pushsection calstr,"a",@progbits   # after .rodata: nothing there moves
s_mtp2:     .asciz "q4asm: the draft block's file brings the table of -s gain\n"
.popsection
# -M: load the file, then every tensor of the main files whose name begins with "blk.40."
# takes the place, type and data of the one of that name in the file (same shape); the
# rest of the file (its other tensors, its metadata but the table of -s gain) is dropped.  The draft block decides
# only which tokens are proposed: the text is what the main model gives.
mtp_merge:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r14, [rip+n_tensors]        # the main files' tensors and metadata
    mov r15, [rip+n_kvs]
    mov rdi, [rip+mtp_path]
    call gguf_load
    xor ebp, ebp                    # replaced
    xor r12d, r12d                  # a tensor of the main files
1:  cmp r12, r14
    jae 8f
    mov rbx, r12
    shl rbx, T_SHIFT
    lea rax, [rip+tensors]
    add rbx, rax
    call mtp_is40
    jne 7f
    mov r13, r14                    # the one of that name in the file
3:  cmp r13, [rip+n_tensors]
    jae .Lmtp_missing
    mov rdi, r13
    shl rdi, T_SHIFT
    lea rax, [rip+tensors]
    add rdi, rax
    mov rcx, [rbx+T_NLEN]
    cmp rcx, [rdi+T_NLEN]
    jne 5f
    mov rsi, [rbx+T_NAME]
    mov rdx, [rdi+T_NAME]
4:  dec rcx
    js 6f
    mov al, [rsi+rcx]
    cmp al, [rdx+rcx]
    je 4b
5:  inc r13
    jmp 3b
6:  mov ecx, 4                      # same shape, then its type and data
61: mov rax, [rbx+T_DIMS+rcx*8-8]
    cmp rax, [rdi+T_DIMS+rcx*8-8]
    jne .Lmtp_shape
    dec ecx
    jnz 61b
    mov eax, [rdi+T_TYPE]
    mov [rbx+T_TYPE], eax
    mov rax, [rdi+T_DATA]
    mov [rbx+T_DATA], rax
    inc rbp
7:  inc r12
    jmp 1b
8:  xor r13d, r13d                  # the table of -s gain that belongs to this block, when this
    mov rax, r15                    # file (not the main ones) has the key q4asm.gain.cal:
    shl rax, K_SHIFT                # 4 x 13 floats, as gn_cal of gen.s
    lea rcx, [rip+kvs]
    add rax, rcx
    mov r8, [rip+n_kvs]
    sub r8, r15
82: test r8, r8
    jz 81f
    cmp qword ptr [rax+K_KLEN], 14
    jne 83f
    mov rdi, [rax+K_KEY]
    mov rcx, 0x61672e6d73613471     # "q4asm.ga"
    cmp [rdi], rcx
    jne 83f
    mov rcx, 0x6c61632e6e696167     # "gain.cal"
    cmp [rdi+6], rcx
    je 84f
83: add rax, 1 << K_SHIFT
    dec r8
    jmp 82b
84: cmp qword ptr [rax+K_TYPE], 9   # an array (the first key of that name decides)
    jne 81f
    mov rax, [rax+K_VAL]
    cmp dword ptr [rax], 6          # of float32
    jne 81f
    cmp qword ptr [rax+4], 52
    jne 81f
    add rax, 12
    mov [rip+gn_calp], rax          # (the file stays mapped)
    inc r13
81: mov [rip+n_tensors], r14
    mov [rip+n_kvs], r15
    test rbp, rbp                   # the file must have replaced something
    jz .Lmtp_missing
    lea rsi, [rip+s_mtp1]           # to stderr: stdout of gen begins with the token ids
    call err_cstr
    mov rsi, [rip+mtp_path]
    call err_cstr
    lea rsi, [rip+s_nl]
    call err_cstr
    test r13, r13
    jz 9f
    lea rsi, [rip+s_mtp2]
    call err_cstr
9:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.Lmtp_missing:
    lea rsi, [rip+e_mtp_missing]
    jmp die
.Lmtp_shape:
    lea rsi, [rip+e_mtp_shape]
    jmp die
# Write the zero-terminated string at rsi to stderr.  Clobbers rax, rcx, rdx, rdi, r11.
err_cstr:
    xor edx, edx
1:  cmp byte ptr [rsi+rdx], 0
    je 2f
    inc rdx
    jmp 1b
2:  mov eax, SYS_write
    mov edi, 2
    syscall
    ret
# ZF set when the name of tensor rbx begins with "blk.40.".  Clobbers rax, rcx, rsi, rdi.
mtp_is40:
    cmp qword ptr [rbx+T_NLEN], 7
    jb 1f
    mov rsi, [rbx+T_NAME]
    mov rax, [rsi]
    mov rcx, 0x00ffffffffffffff     # "blk.40." in the low seven bytes
    and rax, rcx
    mov rcx, 0x002e30342e6b6c62
    cmp rax, rcx
    ret
1:  test rsp, rsp                   # ZF clear
    ret
.text
# Keeps the code of the files after this one a whole page (so a multiple of 256 bytes) from
# where it lay before the test commands above grew (D89); the Makefile checks the size.  In
# the macOS builds a system call takes 5 bytes and not 2, and this file has one less than
# it had then, so there the padding is 3 bytes longer.
.ifdef MACOS
.skip 3286, 0xcc
.else
.skip 3283, 0xcc
.endif
