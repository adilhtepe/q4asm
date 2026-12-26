# Forward pass of the qwen4exp trunk for a batch of consecutive tokens.  Mathematics: SPEC.md.
# Every matrix product is one job for all tokens of the batch (blas.s, qdot.s).
.include "defs.inc"

.equ D, 2048                        # embedding width
.equ HCD, 8192                      # 4 residual streams
.equ N_LAYER, 40                    # trunk blocks
.equ N_BLK, 41                      # with the MTP draft block (index 40)
.equ N_SETS, 17                     # state sets: batches of up to 16 tokens keep every version
.equ LT_SHIFT, 9                    # 64 tensor slots of 8 bytes per layer
.equ N_SFX, 43
.equ VOCAB_MAX, 262144
.equ PLE_EOS, 248044

# slots of the per-layer tensor table
.equ X_HAN, 0
.equ X_HAD, 1
.equ X_HAU, 2
.equ X_HFN, 3
.equ X_HFD, 4
.equ X_HFU, 5
.equ X_FGI, 6
.equ X_FGIS, 7
.equ X_FGE, 8
.equ X_FUE, 9
.equ X_FDE, 10
.equ X_FGS, 11
.equ X_FUS, 12
.equ X_FDS, 13
.equ X_QKVG, 14
.equ X_CONV, 15
.equ X_DTB, 16
.equ X_SSA, 17
.equ X_BA, 18
.equ X_SSN, 19
.equ X_SSO, 20
.equ X_AQ, 21
.equ X_AK, 22
.equ X_AV, 23
.equ X_AO, 24
.equ X_AQN, 25
.equ X_AKN, 26
.equ X_PK, 27
.equ X_PV, 28
.equ X_PNK, 29
.equ X_PNQ, 30
.equ X_PNC, 31
.equ X_PCONV, 32
.equ X_IQP, 33
.equ X_IKP, 34
.equ X_IQN, 35
.equ X_IKN, 36
.equ X_NEH, 37
.equ X_NEN, 38
.equ X_NHN, 39
.equ X_NHCN, 40
.equ X_NHCD, 41
.equ X_NHCU, 42
.equ LORA_HC, (1<<X_HAD)|(1<<X_HAU)|(1<<X_HFD)|(1<<X_HFU)
.equ LORA_FFN, (1<<X_FGI)|(1<<X_FGIS)|(1<<X_FGE)|(1<<X_FUE)|(1<<X_FDE)|(1<<X_FGS)|(1<<X_FUS)|(1<<X_FDS)
.equ LORA_ATTN, (1<<X_QKVG)|(1<<X_BA)|(1<<X_SSO)|(1<<X_AQ)|(1<<X_AK)|(1<<X_AV)|(1<<X_AO)|(1<<X_IQP)|(1<<X_IKP)
.equ LORA_PLE_MTP, (1<<X_PK)|(1<<X_PV)|(1<<X_NEH)|(1<<X_NHCD)|(1<<X_NHCU)
.equ LORA_MATS, LORA_HC|LORA_FFN|LORA_ATTN|LORA_PLE_MTP
.equ REQ_ALL, 0x3fff                # slots every block needs
.equ REQ_L, 0x1fc000                # linear-attention blocks
.equ REQ_A, 0x1e07e00000            # full-attention blocks
.equ REQ_P, 0x1f8000000             # block 1 (PLE)
.equ REQ_M, 0x7e000000000           # block 40 (MTP)

.section .rodata
s_mtp_head: .ascii "mtp.head"
e_head:     .asciz "q4asm: no room in the tensor table for the draft head\n"
e_list:     .asciz "q4asm: a token id in the -F file is not in the vocabulary\n"
sx0:  .asciz "hc_attn_norm.weight"
sx1:  .asciz "hc_attn_down_inject.weight"
sx2:  .asciz "hc_attn_up.weight"
sx3:  .asciz "hc_ffn_norm.weight"
sx4:  .asciz "hc_ffn_down_inject.weight"
sx5:  .asciz "hc_ffn_up.weight"
sx6:  .asciz "ffn_gate_inp.weight"
sx7:  .asciz "ffn_gate_inp_shexp.weight"
sx8:  .asciz "ffn_gate_exps.weight"
sx9:  .asciz "ffn_up_exps.weight"
sx10: .asciz "ffn_down_exps.weight"
sx11: .asciz "ffn_gate_shexp.weight"
sx12: .asciz "ffn_up_shexp.weight"
sx13: .asciz "ffn_down_shexp.weight"
sx14: .asciz "attn_qkv_gate.weight"
sx15: .asciz "ssm_conv1d.weight"
sx16: .asciz "ssm_dt.bias"
sx17: .asciz "ssm_a"
sx18: .asciz "ssm_beta_alpha.weight"
sx19: .asciz "ssm_norm.weight"
sx20: .asciz "ssm_out.weight"
sx21: .asciz "attn_q.weight"
sx22: .asciz "attn_k.weight"
sx23: .asciz "attn_v.weight"
sx24: .asciz "attn_output.weight"
sx25: .asciz "attn_q_norm.weight"
sx26: .asciz "attn_k_norm.weight"
sx27: .asciz "ple_key.weight"
sx28: .asciz "ple_value.weight"
sx29: .asciz "ple_norm_key.weight"
sx30: .asciz "ple_norm_query.weight"
sx31: .asciz "ple_norm_conv.weight"
sx32: .asciz "ple_conv1d.weight"
sx33: .asciz "indexer.q_proj.weight"
sx34: .asciz "indexer.k_proj.weight"
sx35: .asciz "indexer.q_norm.weight"
sx36: .asciz "indexer.k_norm.weight"
sx37: .asciz "nextn.eh_proj.weight"
sx38: .asciz "nextn.enorm.weight"
sx39: .asciz "nextn.hnorm.weight"
sx40: .asciz "nextn.hc_head_norm.weight"
sx41: .asciz "nextn.hc_head_down.weight"
sx42: .asciz "nextn.hc_head_up.weight"
.balign 8
sfx_tab:    .quad sx0, sx1, sx2, sx3, sx4, sx5, sx6, sx7, sx8, sx9, sx10, sx11, sx12, sx13
            .quad sx14, sx15, sx16, sx17, sx18, sx19, sx20, sx21, sx22, sx23, sx24, sx25, sx26
            .quad sx27, sx28, sx29, sx30, sx31, sx32, sx33, sx34, sx35, sx36
            .quad sx37, sx38, sx39, sx40, sx41, sx42
# global tensors, in the order of the g_* slots
gn0:  .asciz "token_embd.weight"
gn1:  .asciz "output.weight"
gn2:  .asciz "output_hc_norm.weight"
gn3:  .asciz "output_hc_down.weight"
gn4:  .asciz "output_hc_up.weight"
gn5:  .asciz "per_layer_token_embd.weight"
.balign 8
gn_tab:     .quad gn0, gn1, gn2, gn3, gn4, gn5

# PLE hash constants (SPEC.md 7.1; the values of the ple.* keys of this model file, which
# hp_check of zhparam.s compares with the keys of the file that is loaded)
ple_mul:    .quad 23703573157769, 20109073645365, 8052911324071
ple_off:    .quad 0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771
            .quad 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747
ple_voc:    .quad 10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189
            .quad 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339

.balign 16
f_abs:      .long 0x7fffffff, 0, 0, 0
.balign 4
f_eps:      .float 1.0e-6
f_eps_l2:   .float 7.8125e-9                # 1e-6 / 128
f_rs128:    .float 0.08838834764831845      # 1 / sqrt(128)
f_rs2048:   .float 0.022097086912079608     # 1 / sqrt(2048)
f_quarter:  .float 0.25
f_kq:       .float 0.0625                   # 1 / sqrt(256)
f_clamp:    .float 6.103515625e-5
f_one:      .float 1.0
f_127:      .float 127.0
f_theta:    .long 0x3f1ab32b                # powf(1e7, -2/64) in single precision

# names of the dump records
d_hc_norm:  .asciz "hc_norm"
d_hc_mixed: .asciz "hc_mixed"
d_hc_inj:   .asciz "hc_inject"
d_hc_comb:  .asciz "hc_combine"
d_embd:     .asciz "embd"
d_ple_embd: .asciz "ple_embd"
d_ple_gv:   .asciz "ple_gv"
d_ple_conv: .asciz "ple_conv"
d_qkvz:     .asciz "qkvz"
d_ba:       .asciz "beta_alpha"
d_beta:     .asciz "beta"
d_decay:    .asciz "decay"
d_conv_silu:.asciz "conv_silu"
d_qk_l2:    .asciz "qk_l2"
d_delta:    .asciz "delta_out"
d_lnorm:    .asciz "lin_norm"
d_lfinal:   .asciz "lin_final"
d_lout:     .asciz "lin_out"
d_aq:       .asciz "attn_q"
d_ak:       .asciz "attn_k"
d_av:       .asciz "attn_v"
d_agated:   .asciz "attn_gated"
d_aout:     .asciz "attn_out"
d_mlogits:  .asciz "moe_logits"
d_mprobs:   .asciz "moe_probs"
d_mtopk:    .asciz "moe_topk"
d_mwn:      .asciz "moe_weights"
d_mout:     .asciz "moe_out"
d_fout:     .asciz "ffn_out"
d_logits:   .asciz "logits"

e_missing:  .asciz ": q4asm: the model has no such tensor, the engine needs it\n"
e_shape:    .asciz "q4asm: token_embd / output do not have the shape this engine is built for\n"
e_ctx:      .asciz "q4asm: the context is capped at 131072 tokens\n"
e_ktype:    .asciz "q4asm: a tensor of a type that is not supported\n"
e_tok:      .asciz "q4asm: token id is outside the vocabulary\n"
e_route:    .asciz "q4asm: the expert file is too short or names an expert above 255\n"
e_exptype:  .asciz "q4asm: the expert gate and up tensors differ in type\n"
e_batch:    .asciz "q4asm: batches hold 1 to 128 tokens\n"
e_commit:   .asciz "q4asm: internal error: a long batch must be committed whole\n"
e_dump:     .asciz "q4asm: cannot write the dump file\n"
s_blk:      .ascii "blk."

.macro WSF name, size
    .equ O_\name, ws_off
    .set ws_off, ws_off + \size
.endm
.set ws_off, 0
WSF R, HCD*4                        # residual streams
WSF xn, HCD*4                       # normalized streams
WSF sgt, HCD*4                      # stream gates
WSF li, 264*4                       # low-rank bottleneck and inject rows
WSF xm, D*4                         # mixed input of a sub-block
WSF inj, 16
WSF bo, D*4                         # output of a sub-block
WSF pz, 12288*4
WSF ba, 64*4
WSF beta, 32*4
WSF gdec, 32*4
WSF dec, 32*4                       # exp(gdec)
WSF cv, HCD*4
WSF dout, 4096*4
WSF lg, 256*4
WSF pb, 256*4
WSF top_i, 8*4
WSF top_w, 8*4
WSF eu, 8*512*4                     # up of the eight chosen experts
WSF eg, 8*512*4                     # their gate, then silu(gate) * up
WSF seu, 512*4                      # up of the shared expert
WSF seg, 512*4                      # its gate, then silu(gate) * up
WSF exs, 8*D*4                      # their outputs
WSF ex, D*4
WSF moe, D*4
WSF sgate, 16
WSF qf, HCD*4
WSF kf, 512*4
WSF vf, 512*4
WSF rope_cs, 64*4                   # cos[32], sin[32]
WSF ple_emb, D*4
WSF pkey, HCD*4
WSF pval, D*4
WSF pq, HCD*4
WSF gv, HCD*4
WSF nv, HCD*4
WSF kr, 128*4                      # raw indexer key of the token
WSF iq, 512*4                      # indexer query, 4 heads
WSF nsel, 8                        # cache cells the token attends to
WSF sel, SEL_MAX*4
WSF asc, 16*SEL_MAX*4               # attention: score, then weight, of every cell per head
WSF logits, VOCAB_MAX*4
.equ WS_SIZE, (ws_off + 4095) & -4096

.equ CW_SIZE, 3*HCD*4               # conv window of a linear-attention block
.equ LSTATE, CW_SIZE + 128*128*32*4 # + its delta-net state
.equ O_RING, 30*LSTATE              # PLE history, 9 columns, oldest first
.equ SET_SIZE, O_RING + 9*HCD*4

.macro LT reg, idx
    mov \reg, [rip+cur_lt]
    mov \reg, [\reg+\idx*8]
.endm

# Loop over the tokens of the batch: r12 = index, rbp = workspace of the token.
.equ PAD_FILL, 51
.equ PAD_FILL2, 234
.equ PAD_PC, 83
.equ PAD_FOL, 145
.equ PAD_QS, 8
.equ PAD_SC, 91
.equ PAD_V, 156
.equ PAD_EMB, 126
.equ PAD_LP1, 211
.equ PAD_DJB, 214
.equ PAD_PLE, 21
.macro TLOOP
    xor r12d, r12d
    mov rbp, [rip+ws_base]
77:
.endm
# The cache \tab (st_a .. st_p) of the current block for the token r12 -> \reg.
.macro TKC reg, tab
    lea \reg, [rip+tk_cx]
    mov \reg, [\reg+r12*8]
    add \reg, [rip+cur_co]
    mov \reg, [\reg+\tab-mcx]
.endm
# The position of the token r12 -> \reg.
.macro TKPOS reg
    lea \reg, [rip+tk_pos]
    mov \reg, [\reg+r12*8]
.endm
.macro TNEXT
    add rbp, WS_SIZE
    inc r12
    cmp r12, [rip+bt]
    jb 77b
.endm
# A body between TPAR_BEGIN and TPAR_END is run once for every token of the batch, as the
# body of TLOOP is, but through tok_par: on the worker threads when the batch has several
# tokens, in no order.  It is entered with rbp = the token's workspace and r12 = its
# index, may clobber every register, must touch only that token's workspace and
# activation slots, and sees no register of the routine around it.
.macro TPAR_BEGIN
    lea rdi, [rip+78f]
    call tok_par
    jmp 79f
78:
.endm
# Tell pool_rows what the main thread reads after the next product: bytes off .. off + len
# of the first token's workspace.  Clobbers rax.
.macro MWARM off, len
    mov rax, [rip+ws_base]
    add rax, \off
    mov [rip+mw_ptr], rax
    mov qword ptr [rip+mw_len], \len
.endm
# The same for the norm weights of the next mixer (tensor entry in rax; only f32 weights
# are read where they lie).  Clobbers rax.
.macro NWARM
    cmp dword ptr [rax+T_TYPE], GT_F32
    jne .Lnw\@
    mov rax, [rax+T_DATA]
    mov [rip+mw2_ptr], rax
    mov qword ptr [rip+mw2_len], HCD*4
.Lnw\@:
.endm
.macro TPAR_END
    ret
79:
.endm

# Dump a workspace vector of the current token (inside TLOOP).
.macro DUMPW name, field, n, off=0
    lea rdi, [rip+\name]
    lea rsi, [rbp+O_\field+\off]
    mov edx, \n
    mov rcx, r12
    call dump_vec
.endm

.bss
.balign 64
.lcomm side_body, 8                 # side_set: the body for side_run
.lcomm side_late, 8                 # the body side_done runs through tok_par (0 = none)
.lcomm tk_rd, TMAX*8                # the layout of a batch (lay_seg), per token: the state set it reads,
.lcomm tk_wr, TMAX*8                # the set it writes,
.lcomm tk_pos, TMAX*8               # its position,
.lcomm tk_s0, TMAX*8                # the first token of its sequence in the batch,
.lcomm tk_e, TMAX*8                 # the token after the last of its sequence,
.lcomm tk_cx, TMAX*8                # its sequence: mcx or mcx1
.lcomm tk_sa, TMAX*8                # the K and the V cache of its sequence in the current
.lcomm tk_sb, TMAX*8                # full-attention block (attn_tok)
.lcomm bt_big, 8                    # the batch keeps only its last state (more than N_SETS - 1 tokens)
.lcomm cur_co, 8                    # 8 * index of the current block: offset in st_a .. st_p
.lcomm at_top, 8                    # full_attn: the highest position of the batch + 1
.lcomm ws0, 8                       # TMAX workspaces
.lcomm bt_ids, TMAX*4               # fwd_batch2: the ids of both sequences
.lcomm fb_two, 8                    # the pass is one of fwd_batch2,
.lcomm fb_na, 8                     # with so many tokens of the first
.lcomm fb_nb, 8                     # and of the second sequence
.lcomm ltab, N_BLK << LT_SHIFT
.lcomm mtp_tens, 8                  # the draft head: a tensor entry of its own (mtp_head_init)
.lcomm mtp_tmp, 8                   # its rows as gathered, until model_localize has copied them,
.lcomm mtp_tmpn, 8                  # and their bytes
.lcomm g_tab, 6*8                   # token_embd, output, output_hc_norm, _down, _up, per_layer_token_embd
.lcomm cur_sr, 8
.lcomm cur_sp, 8
.lcomm sc_q, 8                      # scoring job: query, pooled keys, pools of node 0
.lcomm sc_pk, 8
.lcomm sc_half, 8
.lcomm q_scores, 8                  # -> score of every pool, per token of the batch (model_init)
.lcomm sc_n, TMAX*8                 # per token: the pools it scores, 0 = it attends to every cell
.lcomm qsa_iqn, 8                   # norm weights of the indexer query
.lcomm q_cs, 64*4
.lcomm tp_fn, 8                     # tok_par: the routine, tokens of node 0, two values
.lcomm tp_r0, 8                     # a body may read (set by the routine around it)
.lcomm tp_a, 8
.lcomm tp_b, 8
.lcomm ex_cnt, 256*4                # batch: tokens per expert, first item, fill cursor
.lcomm ex_start, 257*4
.lcomm ex_fill, 256*4
.lcomm ex_items, TMAX*8*4           # (token << 8) | rank in the token's choice, grouped by expert
.lcomm cur_lt, 8
.lcomm cur_sa, 8
.lcomm cur_sb, 8
.lcomm cur_il, 8
.lcomm cur_sub, 8                   # 0 = attention half, 1 = feed-forward half of a block
.lcomm cur_lidx, 8                  # index of the block among the linear-attention blocks
.lcomm n_vocab, 8
.lcomm dj_src, 8                    # delta job: state read, state written, workspace
.lcomm dj_dst, 8
.lcomm dj_ws, 8
.lcomm dj_nt, 8                     # 1: write the state past the caches
.lcomm djb_off, 8                   # batch delta job: offset of the block's delta-net state in a set
.lcomm djb_all, 8                   # 1: every token's version of the state is kept
.lcomm namebuf, 128
.lcomm loc_new, MAX_TENSORS*8       # new address of every tensor, 0 = not copied
.lcomm loc_both, 8
.globl lossy_bits
.lcomm lossy_bits, 8                # 0, or 6 / 5 / 4: bits per value for the Q8_0 tensors
.lcomm lossy_L, 8
.lcomm lossy_rs, 8
.lcomm lossy_tab, 256
.globl dump_logits_only
.lcomm dump_logits_only, 8
.globl head_last
.lcomm head_last, 8                 # 0: all logits, 1: last only, 2: no logits (intermediate prefill)
.lcomm bt_save, 8
.lcomm ws_shift, 8
.lcomm gam_p, 8
.lcomm cvw_p, 8
.lcomm route, 8                     # test hook: forced expert choice, or 0
.lcomm route_n, 8                   # number of i32 entries in it
.balign 32
.lcomm gam, HCD*4                   # a norm weight vector
.lcomm ple_gk, HCD*4                # PLE: norm weights of key and query (the third is gam)
.lcomm ple_gq, HCD*4
.lcomm mtp_ge, 8                    # mtp_input: norm weights of the embedding and of the hidden state
.lcomm mtp_gh, 8
.lcomm cvw, 4*HCD*4                 # conv weights [4, 8192]
.lcomm t32a, 32*4
.lcomm t32b, 32*4

.balign 64
# What one sequence has in the model.  The routines work on the sequence in mcx; a second
# one lies in mcx1 (model_swap exchanges the two) and takes part in a pass through
# fwd_batch2, where every token of the batch has its sequence in tk_cx.
mcx:
sets:       .space N_SETS*8         # the state sets; sets[0] is the committed state
st_a:       .space N_BLK*8          # full-attention blocks: K cache, f16, 512 per token
st_b:       .space N_BLK*8          # full-attention blocks: V cache, f16, 512 per token
st_r:       .space N_BLK*8          # raw indexer keys of the last 32 positions, 32 x 128 f32, see qsa_pool
st_p:       .space N_BLK*8          # pooled indexer keys, 128 f32 per pool of 4 tokens
n_past:     .space 8                # committed tokens = position of the sequence's next token
prev1:      .space 8                # last committed token id, -1 when there is none
prev2:      .space 8
bt:         .space 8                # tokens of the sequence in the last batch (during a pass: of the batch)
bt_tok:     .space 8                # their ids (u32)
ws_base:    .space 8                # the workspace of the first of them (during a pass: of the batch)
mtp_tok:    .space 8
mtp_tok2:   .space 8
mtp_p:      .space 8
mtp_hs:     .space 8                # -> HCD*4 bytes, see mtp_draft
mtp_h:      .space 8                # -> (TMAX+1)*HCD*4: hidden states for the MTP block, see mtp_fill
.balign 64
mcx_end:
mcx1:       .space mcx_end - mcx

.data
.balign 8
dump_fd:    .quad -1
.globl ws_size, o_logits, mtp_rows, mtp_ids
mtp_rows:   .quad 32768             # rows of the output layer the draft head computes
mtp_ids:    .quad 0                 # -> u32 per row of the draft head: its token id
state_size: .quad SET_SIZE + 11*32*128*4 + HCD*4 + 16
ws_size:    .quad WS_SIZE
o_logits:   .quad O_logits

.text
.globl mtp_follow, par_copy, SET_SIZE
.globl model_init, model_localize, fwd_batch, fwd_commit, dump_open, route_load
.globl loc_type, loc_skip, loc_q8_main, loc_next, g_tab, cur_lt, ex_cnt, X_FGE, X_FDE, tab_local   # zenv.s
.globl model_init_go, ple_mul, ple_off, ple_voc    # zhparam.s
.globl fwd_batch2, model_swap
.globl mtp_fill, mtp_commit, mtp_draft, mtp_draft_end
.globl n_vocab, n_past, ws_base, model_reset, state_save, state_restore, state_size, state_hash
.globl ctx_save, ctx_load, ctx_size

# Open the dump file.  rdi = path.  Clobbers rax, rcx, rdx, rsi, rdi, r11.
dump_open:
    mov eax, SYS_open
    mov esi, 0x241                  # O_WRONLY | O_CREAT | O_TRUNC
    mov edx, 0644
    syscall
    test rax, rax
    js 1f
    mov [rip+dump_fd], rax
    ret
1:  lea rsi, [rip+e_dump]
    jmp die

# Test hook: take the experts of every block from a file instead of the engine's own top-8.
# The file holds i32 expert ids, 8 per block, 40 blocks per position.  The weights still
# come from the engine's own router probabilities.  rdi = path.
# Clobbers rax, rcx, rdx, rsi, rdi, r8-r11.
route_load:
    call map_file
    mov [rip+route], rax
    shr rdx, 2
    mov [rip+route_n], rdx
    ret

# Write rdx bytes at rsi to the dump file.  Clobbers rax, rcx, rdx, rsi, rdi, r11.
dump_write:
1:  test rdx, rdx
    jz 2f
    mov eax, SYS_write
    mov rdi, [rip+dump_fd]
    syscall
    test rax, rax
    jle 3f
    add rsi, rax
    sub rdx, rax
    jmp 1b
2:  ret
3:  lea rsi, [rip+e_dump]
    jmp die

# Append one record to the dump file, when one is open: a 40-byte header (name[24], block
# i32, half i32, position i32, count i32) and count 4-byte values.
# rdi = name, rsi = values, rdx = count, rcx = index of the token in the batch.
# Clobbers rax, rcx, rdx, rsi, rdi, r8, r9, r11.
dump_vec:
    cmp qword ptr [rip+dump_fd], 0
    jl 9f
    cmp qword ptr [rip+dump_logits_only], 0
    je 10f
    cmp rdx, [rip+n_vocab]
    jne 9f
10:
    mov r8, rsi
    mov r9, rdx
    sub rsp, 40
    add rcx, [rip+n_past]
    mov [rsp+32], ecx
    vxorps xmm0, xmm0, xmm0
    vmovups [rsp], xmm0
    vmovups [rsp+8], xmm0
    xor ecx, ecx
1:  mov al, [rdi+rcx]
    test al, al
    jz 2f
    mov [rsp+rcx], al
    inc ecx
    cmp ecx, 23
    jb 1b
2:  mov eax, [rip+cur_il]
    mov [rsp+24], eax
    mov eax, [rip+cur_sub]
    mov [rsp+28], eax
    mov [rsp+36], r9d
    mov rsi, rsp
    mov edx, 40
    call dump_write
    mov rsi, r8
    lea rdx, [r9*4]
    call dump_write
    add rsp, 40
9:  ret

# rsi = adapter target name (NUL-terminated).
# eax = 1 matmul, 2 embedding lookup, 3 convolution, 0 unsupported.
# Clobbers caller-saved registers.
.globl model_lora_kind
model_lora_kind:
    push rbx
    push r12
    mov r12, rsi
    xor ebx, ebx
1:  lea rax, [rip+gn_tab]
    mov rdi, [rax+rbx*8]
    mov rsi, r12
    call str_eq
    je 2f
    inc ebx
    cmp ebx, 6
    jb 1b
    jmp 3f
2:  mov eax, 2
    test ebx, ebx
    je 9f
    cmp ebx, 5
    je 9f
    xor eax, eax
    cmp ebx, 2
    je 9f
    mov eax, 1
    jmp 9f
3:  mov rsi, r12
    cmp dword ptr [rsi], 0x2e6b6c62
    jne 8f
    add rsi, 4
    movzx eax, byte ptr [rsi]
    sub eax, '0'
    cmp eax, 9
    ja 8f
    xor ecx, ecx
4:  movzx eax, byte ptr [rsi]
    sub eax, '0'
    cmp eax, 9
    ja 5f
    imul ecx, ecx, 10
    add ecx, eax
    cmp ecx, 40
    ja 8f
    inc rsi
    jmp 4b
5:  cmp byte ptr [rsi], '.'
    jne 8f
    lea r12, [rsi+1]
    xor ebx, ebx
6:  lea rax, [rip+sfx_tab]
    mov rdi, [rax+rbx*8]
    mov rsi, r12
    call str_eq
    je 7f
    inc ebx
    cmp ebx, N_SFX
    jb 6b
    jmp 8f
7:  mov eax, 3
    cmp ebx, X_CONV
    je 9f
    cmp ebx, X_PCONV
    je 9f
    mov rax, LORA_MATS
    bt rax, rbx
    setc al
    movzx eax, al
    jmp 9f
8:  xor eax, eax
9:  pop r12
    pop rbx
    ret

# Find every tensor the forward pass uses and allocate the per-block state.  Before that
# the numbers the engine is built for are compared with the metadata of the files
# (hp_check, zhparam.s).  Stops with a message on a number, a tensor or a shape that is
# not the engine's.
# Call once, after the model files are loaded.  Clobbers all caller-saved registers.
model_init:
    jmp hp_check                    # (zhparam.s) the engine's numbers against the metadata of
model_init_go:                      # the files; it comes back with rbx, r12 and r13 pushed,
    push r14                        # which the jump took the place of
    xor r12d, r12d
1:  lea rax, [rip+gn_tab]
    mov rsi, [rax+r12*8]
    mov r14, rsi
    call find_tensor
    test rax, rax
    jz .Lmissing
    lea rcx, [rip+g_tab]
    mov [rcx+r12*8], rax
    mov rsi, r12
    shl rsi, 5
    lea rcx, [rip+gn_dims]
    add rsi, rcx
    call dims_ok
    inc r12
    cmp r12, 6
    jb 1b
    mov rax, [rip+g_tab]            # token_embd [2048, vocab]
    mov rcx, [rip+g_tab+8]          # output [2048, vocab]
    cmp qword ptr [rax+T_DIMS], D
    jne .Lshape
    cmp qword ptr [rcx+T_DIMS], D
    jne .Lshape
    mov rax, [rax+T_DIMS+8]
    cmp rax, [rcx+T_DIMS+8]
    jne .Lshape
    cmp rax, VOCAB_MAX
    ja .Lshape
    cmp qword ptr [rip+tok_n], 0    # with a tokenizer: a piece for every id of the output
    je .Lvoc_ok
    cmp rax, [rip+tok_n]
    ja .Lshape
.Lvoc_ok:
    mov [rip+n_vocab], rax
    mov qword ptr [rip+prev1], -1
    mov qword ptr [rip+prev2], -1

    xor r12d, r12d                  # block
2:  mov rbx, REQ_ALL | REQ_L
    mov eax, r12d
    and eax, 3
    cmp eax, 3
    jne 3f
    mov rbx, REQ_ALL | REQ_A
3:  cmp r12d, 40
    jne 31f
    mov rbx, REQ_ALL | REQ_A
    mov rax, REQ_M
    or rbx, rax
31: cmp r12d, 1
    jne 4f
    mov rax, REQ_P
    or rbx, rax
4:  xor r13d, r13d                  # slot
5:  lea rdi, [rip+namebuf]
    mov eax, [rip+s_blk]
    mov [rdi], eax
    add rdi, 4
    mov eax, r12d
    cmp eax, 10
    jb 6f
    xor edx, edx
    mov ecx, 10
    div ecx
    add al, '0'
    mov [rdi], al
    inc rdi
    mov eax, edx
6:  add al, '0'
    mov [rdi], al
    mov byte ptr [rdi+1], '.'
    add rdi, 2
    lea rax, [rip+sfx_tab]
    mov rsi, [rax+r13*8]
7:  mov al, [rsi]
    mov [rdi], al
    inc rsi
    inc rdi
    test al, al
    jnz 7b
    lea rsi, [rip+namebuf]
    mov r14, rsi
    call find_tensor
    test rax, rax
    jnz 8f
    bt rbx, r13
    jc .Lmissing
    jmp 81f
8:  mov rsi, r13
    shl rsi, 5
    lea rcx, [rip+sfx_dims]
    add rsi, rcx
    call dims_ok
81: mov rcx, r12
    shl rcx, LT_SHIFT
    lea rdx, [rip+ltab]
    add rdx, rcx
    mov [rdx+r13*8], rax
    inc r13
    cmp r13, N_SFX
    jb 5b
    cmp r12d, 40                    # caches of a full-attention block (the MTP block is one)
    je 91f
    mov eax, r12d
    and eax, 3
    cmp eax, 3
    jne 10f
91:
    mov edi, MAX_CTX*1024           # K cache (memory is used as the context grows)
    call alloc
    lea rcx, [rip+st_a]
    mov [rcx+r12*8], rax
    mov edi, MAX_CTX*1024           # V cache
    call alloc
    lea rcx, [rip+st_b]
    mov [rcx+r12*8], rax
    mov edi, 32*128*4
    call alloc
    lea rcx, [rip+st_r]
    mov [rcx+r12*8], rax
    mov edi, (MAX_CTX/4)*512
    call alloc
    lea rcx, [rip+st_p]
    mov [rcx+r12*8], rax
10: inc r12
    cmp r12, N_BLK
    jb 2b
    xor r12d, r12d                  # state sets
11: mov edi, SET_SIZE
    call alloc
    lea rcx, [rip+sets]
    mov [rcx+r12*8], rax
    inc r12
    cmp r12, N_SETS
    jb 11b
    mov rdi, TMAX*WS_SIZE
    call alloc
    mov [rip+ws_base], rax
    mov [rip+ws0], rax
    mov edi, 2*TMAX*(MAX_CTX/4)*4+TMAX*2048 # and as much again for qsa_sel, then the
    call alloc                      # indexer queries of a batch side by side (score_job)
    mov [rip+q_scores], rax
    mov edi, (TMAX+1)*HCD*4         # the hidden states for the MTP block, both sequences
    call alloc
    mov [rip+mtp_h], rax
    mov edi, (TMAX+1)*HCD*4
    call alloc
    mov [rip+mcx1+(mtp_h-mcx)], rax
    mov edi, HCD*4
    call alloc
    mov [rip+mtp_hs], rax
    mov edi, HCD*4
    call alloc
    mov [rip+mcx1+(mtp_hs-mcx)], rax
    xor r12d, r12d                  # the second sequence: its caches (memory is used as
12: lea rcx, [rip+st_a]             # far as it grows) and its sets
    cmp qword ptr [rcx+r12*8], 0
    je 13f
    mov edi, MAX_CTX*1024
    call alloc
    lea rcx, [rip+mcx1+(st_a-mcx)]
    mov [rcx+r12*8], rax
    mov edi, MAX_CTX*1024
    call alloc
    lea rcx, [rip+mcx1+(st_b-mcx)]
    mov [rcx+r12*8], rax
    mov edi, 32*128*4
    call alloc
    lea rcx, [rip+mcx1+(st_r-mcx)]
    mov [rcx+r12*8], rax
    mov edi, (MAX_CTX/4)*512
    call alloc
    lea rcx, [rip+mcx1+(st_p-mcx)]
    mov [rcx+r12*8], rax
13: inc r12
    cmp r12, N_BLK
    jb 12b
    xor r12d, r12d
14: mov edi, SET_SIZE
    call alloc
    lea rcx, [rip+mcx1+(sets-mcx)]
    mov [rcx+r12*8], rax
    inc r12
    cmp r12, N_SETS
    jb 14b
    mov qword ptr [rip+mcx1+(prev1-mcx)], -1
    mov qword ptr [rip+mcx1+(prev2-mcx)], -1
    mov rax, [rip+ws0]
    mov [rip+mcx1+(ws_base-mcx)], rax
    call mtp_head_init
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.Lmissing:                          # r14 = the name
    xor edx, edx
1:  cmp byte ptr [r14+rdx], 0
    je 2f
    inc rdx
    jmp 1b
2:  mov eax, SYS_write
    mov edi, 2
    mov rsi, r14
    syscall
    lea rsi, [rip+e_missing]
    jmp die
.Lshape:
    lea rsi, [rip+e_shape]
    jmp die
.Ldims:                             # r14 = the name
    xor edx, edx
1:  cmp byte ptr [r14+rdx], 0
    je 2f
    inc rdx
    jmp 1b
2:  mov eax, SYS_write
    mov edi, 2
    mov rsi, r14
    syscall
    lea rsi, [rip+e_dims]
    jmp die
.skip 146, 0xcc                       # keeps the code after it a multiple of 256 bytes from where it was measured

# Copy the weights the products read into private memory, placed like the row jobs use
# them: thread t of a node copies its share of that node's half of every matrix, so the
# pages land on the node that will read them.  Q8_0 rows are rearranged on the way
# (GT_Q8R: scales first, then values, those of four blocks interleaved; lossless), K blocks
# are stored with the weights of every two sub-blocks interleaved (GT_Q4KP, GT_Q5KP, GT_Q6KP;
# lossless) or, with the option lossy_bits = 6, 5 or 4, Q8_0 rows are
# stored with that many bits per value (GT_N6 / GT_N5 / GT_N4; not lossless).  The two
# lookup tables (token_embd, per_layer_token_embd) stay in the mapped file, unless -P asks
# for their copy (tab_local).
# Call once, after model_init.  Clobbers all caller-saved registers.
model_localize:
    push rbx
    push r12
    push r13
    xor r12d, r12d                  # rows of every matrix that go to node 0: half, or
90: cmp r12, [rip+n_tensors]        # node_split / 256 of a matrix the products give out
    jae 92f                         # in fixed shares (blas.s)
    mov rbx, r12
    shl rbx, T_SHIFT
    lea rax, [rip+tensors]
    add rbx, rax
    mov r13, [rbx+T_DIMS+8]
    shr r13, 1
    cmp qword ptr [rip+pool_n], 2
    jb 91f
    cmp qword ptr [rbx+T_DIMS+16], 1
    jne 91f
    cmp qword ptr [rbx+T_DIMS+24], 1
    jne 91f
    call env_loc_type
    mov edi, eax
    mov rsi, [rbx+T_DIMS]
    call type_row_bytes
    imul rax, [rbx+T_DIMS+8]
    cmp rax, [rip+mv_static]
    jae 91f
    mov r13, [rbx+T_DIMS+8]
    imul r13, [rip+node_split]
    shr r13, 8
91: lea rax, [rip+t_split]
    mov [rax+r12*8], r13
    inc r12
    jmp 90b
92:
    mov rax, [rip+lossy_bits]       # table for the lossy formats: int8 value -> stored value
    test rax, rax
    jz 2f
    mov ecx, 1
    lea rdx, [rax-1]
    xchg rcx, rdx
    shl rdx, cl                     # L = 2^(bits - 1)
    mov [rip+lossy_L], rdx
    lea eax, [rdx-1]
    vcvtsi2ss xmm1, xmm1, eax
    vdivss xmm1, xmm1, [rip+f_127]  # (L - 1) / 127
    vmovss xmm2, [rip+f_one]
    vdivss xmm2, xmm2, xmm1
    vmovss [rip+lossy_rs], xmm2     # scale factor for the block scales
    lea rsi, [rip+lossy_tab]
    mov rcx, -128
1:  vcvtsi2ss xmm0, xmm0, ecx
    vmulss xmm0, xmm0, xmm1
    vcvtss2si eax, xmm0
    add eax, edx
    mov r8d, 1
    cmp eax, r8d
    cmovl eax, r8d
    mov [rsi+rcx+128], al
    inc rcx
    cmp rcx, 128
    jl 1b
2:  xor r12d, r12d                  # tensor index
    xor r13d, r13d                  # bytes so far
1:  cmp r12, [rip+n_tensors]
    jae 3f
    mov rbx, r12
    shl rbx, T_SHIFT
    lea rax, [rip+tensors]
    add rbx, rax
    cmp rbx, [rip+g_tab]
    je 2f
    cmp rbx, [rip+g_tab+40]
    je 2f
    call env_loc_pick               # loc_type, or on to loc_skip: an expert stack that
    mov edi, eax                    # stays in the mapped file (zenv.s)
    mov rsi, [rbx+T_DIMS]
    call type_row_bytes
    imul rax, [rbx+T_DIMS+8]
    imul rax, [rbx+T_DIMS+16]
    imul rax, [rbx+T_DIMS+24]
    lea rcx, [rip+loc_new]
    lea rdx, [r13+1]                # offset + 1 for now, 0 stays "not copied"
    mov [rcx+r12*8], rdx
    add r13, rax
    add r13, 4095
    and r13, -4096
loc_skip:
2:  inc r12
    jmp 1b
3:  mov rdi, r13
    call alloc
    lea rcx, [rip+loc_new]
    xor r12d, r12d
4:  cmp r12, [rip+n_tensors]
    jae 5f
    mov rdx, [rcx+r12*8]
    test rdx, rdx
    jz 6f
    lea rdx, [rdx+rax-1]
    mov [rcx+r12*8], rdx
6:  inc r12
    jmp 4b
5:  mov qword ptr [rip+loc_both], 0
    lea rdi, [rip+loc_job]
    call pool_run
    cmp qword ptr [rip+pool_n], 1
    ja 10f
    mov qword ptr [rip+loc_both], 1 # one thread: it also does the part of node 1
    xor edi, edi
    call loc_job
10: xor r12d, r12d                  # switch every copied tensor to its copy
7:  cmp r12, [rip+n_tensors]
    jae 9f
    lea rcx, [rip+loc_new]
    mov rdx, [rcx+r12*8]
    test rdx, rdx
    jz 8f
    mov rbx, r12
    shl rbx, T_SHIFT
    lea rax, [rip+tensors]
    add rbx, rax
    call env_loc_type
    mov [rbx+T_DATA], rdx
    mov [rbx+T_TYPE], eax
8:  inc r12
    jmp 7b
9:  mov rdi, [rip+mtp_tmp]          # the draft head's rows as gathered: copied now
    test rdi, rdi
    jz 11f
    mov rsi, [rip+mtp_tmpn]
    mov eax, SYS_munmap
    syscall
    mov qword ptr [rip+mtp_tmp], 0
11: call env_tab_local              # tab_local (not under Q4ASM_TEST=localize, zenv.s)
    pop r13
    pop r12
    pop rbx
    ret

# The end of model_localize: a warm-up pass, and with tab_mem set (-P) the two lookup
# tables (token_embd, per_layer_token_embd) are copied into private memory too.  A token
# reads 17 of their rows; where the file lies on a filesystem with large compressed
# records, a row that is not in the page cache costs most of a millisecond, and the page
# cache does not keep 10 GB of rows read once (D54).  The copy is a row job over pieces
# of TL_CH bytes.  Clobbers all caller-saved registers.
.equ TL_CH, 1 << 20
.section tabvars,"aw",@nobits         # after .bss: nothing there moves
.globl tab_mem
tab_mem: .space 8                    # -P
tl_dst: .space 8
tl_src: .space 8
tl_len: .space 8
tl_half: .space 8
mtp_bits: .space 8                   # one bit per token: the draft head holds it
mtp_dynp: .space 8                   # mtp_follow: the next of its rows
at_fill: .space 8                    # full_attn: only the caches (mtp_fill)
pc_dst: .space 8                     # par_copy
pc_src: .space 8
pc_len: .space 8
pc_half: .space 8
.text
tab_local:
    push rbx
    push r12
    push qword ptr [rip+route]      # (the pass chooses its own experts)
    mov qword ptr [rip+route], 0
    mov qword ptr [rip+djf_off], 1  # (every version of the delta-net state is written)
    lea rdi, [rip+tl_ids]           # first a pass of 16 tokens that leaves nothing behind:
    mov esi, 16                     # the state sets, workspaces and caches are touched by
    call fwd_batch                  # the threads that use them while their nodes still have
    mov qword ptr [rip+djf_off], 0
    call model_reset                # free memory; later, and after the tables, they would
    pop qword ptr [rip+route]       # land where some is left
    cmp qword ptr [rip+tab_mem], 0
    je 8f
    mov rbx, [rip+g_tab]
    call 1f
    mov rbx, [rip+g_tab+40]
    call 1f
8:  xor eax, eax                    # the timers start after this
    lea rdi, [rip+prof]
    mov ecx, 16
    rep stosq
    lea rdi, [rip+prof2]
    mov ecx, 32*3
    rep stosq
    lea rdi, [rip+prof_sj]
    mov ecx, 7
    rep stosq
    pop r12
    pop rbx
    ret
tl_ids: .long 760, 6511, 314, 9338, 369, 11751, 13, 561, 6511, 314, 9564, 369, 19241, 13, 561, 6511
1:  mov edi, [rbx+T_TYPE]
    mov rsi, [rbx+T_DIMS]
    call type_row_bytes
    imul rax, [rbx+T_DIMS+8]        # bytes of the table
    mov r12, rax
    mov rdi, rax
    call alloc
    mov [rip+tl_dst], rax
    mov rcx, [rbx+T_DATA]
    mov [rip+tl_src], rcx
    mov [rip+tl_len], r12
    lea rax, [r12+TL_CH-1]
    shr rax, 20                     # pieces: half to the threads of each node
    mov rsi, rax
    shr rsi, 1
    mov [rip+tl_half], rsi
    mov rdx, rax
    sub rdx, rsi
    lea rdi, [rip+tl_job]
    mov ecx, 1
    call pool_rows
    mov rax, [rip+tl_dst]
    mov [rbx+T_DATA], rax
    ret
# rdi = node, rsi = first piece, rdx = end piece (of the node's half).
tl_job:
    mov rax, [rip+tl_half]
    imul rdi, rax
    add rsi, rdi
    add rdx, rdi
1:  mov rax, rsi
    shl rax, 20
    mov rcx, [rip+tl_len]
    sub rcx, rax
    cmp rcx, TL_CH
    jbe 2f
    mov ecx, TL_CH
2:  push rsi
    push rdx
    mov rsi, [rip+tl_src]
    add rsi, rax
    mov rdi, [rip+tl_dst]
    add rdi, rax
    mov r8, rsi
    lea r9, [rsi+rcx]
    rep movsb
    lea rdi, [r8+4095]              # the pages of the file that this piece brought into the
    and rdi, -4096                  # page cache are given back at once (MADV_PAGEOUT; pages
    and r9, -4096                   # another process has mapped stay): 10 GB of them would
    mov rsi, r9                     # fill a node, and what is allocated later would land
    sub rsi, rdi                    # on the other one
    jbe 3f
    mov edx, 21
    mov eax, 28                     # madvise
    syscall
3:  pop rdx
    pop rsi
    inc rsi
    cmp rsi, rdx
    jb 1b
    ret
.skip 44, 0xcc                      # keeps the code after it a multiple of 128 bytes from where it was measured

# The draft head as a tensor of its own: the rows mtp_ids[0 .. mtp_rows) of the output
# layer, gathered, and appended to the tensor table, so that model_localize places half of
# it on each node like any matrix.  (Read in place, the first rows of the output layer all
# lie in node 0's half, and node 1's threads would fetch their share across the link.)
# mtp_ids: the numbers in the -F file in order (repeats skipped), then the lowest ids not
# listed; without -F the first mtp_rows ids.  Called at the end of model_init.
# Clobbers all caller-saved registers.
mtp_head_init:
    push rbx
    push r12
    push r13
    push r14
    mov rbx, [rip+g_tab+8]          # output [2048, vocab]
    mov edi, [rbx+T_TYPE]
    mov rsi, [rbx+T_DIMS]
    call type_row_bytes
    mov r12, rax                    # bytes per row
    mov rdi, [rip+mtp_rows]
    shl rdi, 2
    call alloc
    mov [rip+mtp_ids], rax
    mov rdi, [rip+n_vocab]          # one bit per token: taken
    add rdi, 63
    shr rdi, 3
    call alloc
    mov r13, rax
    mov [rip+mtp_bits], rax
    xor r14d, r14d                  # ids taken
    mov rdi, [rip+mtp_list]
    test rdi, rdi
    jz 5f
    call map_file
    mov rsi, rax
    lea r8, [rax+rdx]               # end of the text
4:  cmp rsi, r8                     # skip to the next number
    jae 5f
    movzx ecx, byte ptr [rsi]
    sub ecx, '0'
    cmp ecx, 9
    jbe 41f
    inc rsi
    jmp 4b
41: xor eax, eax
42: imul rax, rax, 10
    add rax, rcx
    inc rsi
    cmp rsi, r8
    jae 43f
    movzx ecx, byte ptr [rsi]
    sub ecx, '0'
    cmp ecx, 9
    jbe 42b
43: cmp rax, [rip+n_vocab]
    jae 8f
    bts qword ptr [r13], rax
    jc 4b                           # listed before
    mov rdx, [rip+mtp_ids]
    mov [rdx+r14*4], eax
    inc r14
    cmp r14, [rip+mtp_rows]
    jb 4b
5:  xor eax, eax                    # the rest: the lowest ids not taken
6:  cmp r14, [rip+mtp_rows]
    jae 2f
    cmp rax, [rip+n_vocab]
    jae 2f
    bts qword ptr [r13], rax
    jc 7f
    mov rdx, [rip+mtp_ids]
    mov [rdx+r14*4], eax
    inc r14
7:  inc rax
    jmp 6b
8:  lea rsi, [rip+e_list]
    jmp die
2:  mov rdi, [rip+mtp_rows]
    imul rdi, r12
    mov [rip+mtp_tmpn], rdi
    call alloc
    mov [rip+mtp_tmp], rax
    mov rdi, rax
    xor r14d, r14d                  # row of the draft head
3:  mov rax, [rip+mtp_ids]
    mov esi, [rax+r14*4]
    imul rsi, r12
    add rsi, [rbx+T_DATA]
    mov rcx, r12
    rep movsb
    inc r14
    cmp r14, [rip+mtp_rows]
    jb 3b
    mov rax, [rip+n_tensors]
    cmp rax, MAX_TENSORS
    jae 9f
    mov rdi, rax
    shl rdi, T_SHIFT
    lea rcx, [rip+tensors]
    add rdi, rcx
    inc rax
    mov [rip+n_tensors], rax
    mov [rip+mtp_tens], rdi
    mov rsi, rbx                    # a copy of the output layer's entry, then its own
    mov ecx, 1 << T_SHIFT           # name, rows and data
    rep movsb
    mov rdi, [rip+mtp_tens]
    lea rax, [rip+s_mtp_head]
    mov [rdi+T_NAME], rax
    mov qword ptr [rdi+T_NLEN], 8
    mov rax, [rip+mtp_rows]
    mov [rdi+T_DIMS+8], rax
    mov rax, [rip+mtp_tmp]
    mov [rdi+T_DATA], rax
    mov rsi, rbx
    mov rdx, [rip+mtp_ids]
    call lora_alias
    call s1_init                    # Q6_K rows: stored with 4 bits (D78); then the first stage
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
9:  lea rsi, [rip+e_head]
    jmp die

# The draft head follows the conversation (D57): its last MTP_DYN rows go, in turn, to
# the tokens of a prompt that the head does not hold.  An answer repeats the names and
# words of its conversation, and a token without a row cannot be drafted: of the tokens of
# the framework's answers the head held 92.6%, with the prompt's tokens 99.7%.  A row is
# copied from the output layer as the products read it; the token that had the row leaves.
# Drafts change, the text does not.  Call between passes, or in mtp_draft while no product is under way (s1_head).
# rdi = token ids (u32), rsi = their number.  Clobbers all caller-saved registers.
.equ MTP_DYN, 2048                  # a power of two; a prompt of the framework brings 550
mtp_follow:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r14, rdi
    mov r15, rsi
    mov rbx, [rip+mtp_tens]
    test rbx, rbx
    jz 9f
    cmp qword ptr [rip+mtp_rows], MTP_DYN
    jbe 9f
    mov edi, [rbx+T_TYPE]
    mov rsi, [rbx+T_DIMS]
    call type_row_bytes
    mov r12, rax                    # bytes of a row
    mov r13, [rip+mtp_bits]
    xor r8d, r8d
.Lmf_next:
1:  cmp r8, r15
    jae 9f
    mov eax, [r14+r8*4]
    inc r8
    call s1_follow                  # (first stage) ends with: cmp rax, [rip+n_vocab]
    .byte 0x66, 0x90
    jae 1b
    bts qword ptr [r13], rax
    jc 1b                           # the head holds it
    mov rdx, [rip+mtp_dynp]         # the next of the rows that follow
    lea rcx, [rdx+1]
    and ecx, MTP_DYN-1
    mov [rip+mtp_dynp], rcx
    add rdx, [rip+mtp_rows]
    sub rdx, MTP_DYN
    mov r9, [rip+mtp_ids]
    mov ecx, [r9+rdx*4]             # the token that leaves
    btr qword ptr [r13], rcx
    mov [r9+rdx*4], eax
    mov rdi, rdx
    imul rdi, r12
    add rdi, [rbx+T_DATA]
    cmp qword ptr [rip+mtp_n4], 0
    jne n4_follow                   # the row with 4 bits (D78)
    mov rsi, rax
    imul rsi, r12
    mov r9, [rip+g_tab+8]
    add rsi, [r9+T_DATA]
    mov rcx, r12
    rep movsb
    jmp 1b
9:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.skip PAD_FOL, 0xcc                 # keeps the code after it a multiple of 256 bytes from where it was measured

# Type a tensor has after model_localize.  rbx = tensor entry -> eax.  Clobbers nothing else.
loc_type:
    mov eax, [rbx+T_TYPE]
    cmp eax, GT_Q8_0
    jne 2f
    test qword ptr [rbx+T_DIMS], 255
    jnz 1f
    mov eax, GT_Q8R
    cmp qword ptr [rip+lossy_bits], 0
    je 1f
    mov eax, GT_N6+6
    sub eax, [rip+lossy_bits]
1:  ret
2:  cmp eax, GT_Q4_K                # K blocks of rows of whole blocks: their private form
    jb 1b
    cmp eax, GT_Q6KP
    ja 1b
    cmp eax, GT_Q6_K
    ja 3f                           # (the numbers of the private forms, in a file)
    test qword ptr [rbx+T_DIMS], 255
    jnz 1b
    add eax, GT_Q4KP-GT_Q4_K
    ret
3:  lea rsi, [rip+e_ktype]
    jmp die

# Pool job of model_localize.  rdi = thread index.
loc_job:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 88                     # 0: destination, 8: source row bytes, 16: first row of the
    xor ebp, ebp                    # matrix, 24: destination row bytes, 32: stored type, 40: values
    mov r14, [rip+pool_half]        # threads on the node
    mov r15, rdi                    # index among them
    cmp qword ptr [rip+loc_both], 0
    je 10f
    mov ebp, 1                      # second call of a single thread: all of node 1
    mov r14d, 1
    xor r15d, r15d
    jmp 1f
10: cmp rdi, r14
    jb 1f
    mov ebp, 1
    sub r15, r14
    mov rax, [rip+pool_n]
    sub rax, r14
    mov r14, rax
1:  xor r12d, r12d
2:  cmp r12, [rip+n_tensors]
    jae 9f
    lea rax, [rip+loc_new]
    mov rax, [rax+r12*8]
    test rax, rax
    jz 8f
    mov [rsp], rax
    mov rbx, r12
    shl rbx, T_SHIFT
    lea rax, [rip+tensors]
    add rbx, rax
    mov edi, [rbx+T_TYPE]
    mov rsi, [rbx+T_DIMS]
    call type_row_bytes
    mov [rsp+8], rax
    call env_loc_type
    mov [rsp+32], rax
    mov edi, eax
    mov rsi, [rbx+T_DIMS]
    call type_row_bytes
    mov [rsp+24], rax
    mov r13, [rbx+T_DIMS+16]
    imul r13, [rbx+T_DIMS+24]       # matrices
    mov qword ptr [rsp+16], 0
3:  mov rdi, [rbx+T_DIMS+8]         # rows of a matrix
    lea rax, [rip+t_split]
    mov rax, [rax+r12*8]
    xor r9d, r9d                    # first row of this node
    test ebp, ebp
    jz 4f
    mov r9, rax
    sub rdi, rax
    jmp 5f
4:  mov rdi, rax
5:  mov rsi, r15
    mov rcx, r14
    push r9
    call part_range                 # share of this thread: rax .. rdx
    pop r9
    sub rdx, rax
    jz 6f
    add rax, r9
    add rax, [rsp+16]               # first row to copy, rdx rows
    mov rsi, rax
    imul rsi, [rsp+8]
    add rsi, [rbx+T_DATA]
    mov rdi, rax
    imul rdi, [rsp+24]
    add rdi, [rsp]
    mov eax, [rsp+32]
    cmp dword ptr [rbx+T_TYPE], GT_N6
    jae 79f                         # (the draft head, D78)
    cmp eax, GT_Q8R
    je 12f
    cmp eax, GT_N6
    jae 20f
    lea ecx, [rax-GT_Q4KP]
    cmp ecx, GT_Q6KP-GT_Q4KP
    jbe 30f
79: imul rdx, [rsp+8]               # any other type: as it is
    mov rcx, rdx
    rep movsb
    jmp 6f
12: jmp env_q8copy                  # Q8_0: r8 = the blocks of a row, and here again for
    .skip 3, 0x90                   # the kernels of qdot.s (zenv.s) -> scales first, then
loc_q8_main:                        # values: of every four blocks, four values of each in
13: lea r11, [rdi+r8*2]             # turn (kern_q8r)
    xor ecx, ecx
14: movzx eax, word ptr [rsi]
    mov [rdi+rcx*2], ax
    mov r9, rcx
    and r9, -4
    shl r9, 5
    add r9, r11                     # the four blocks of this one
    mov eax, ecx
    and eax, 3
    lea r9, [r9+rax*4]
    .irp v, 0, 1, 2, 3, 4, 5, 6, 7
    mov eax, [rsi+2+4*\v]
    mov [r9+16*\v], eax
    .endr
    add rsi, 34
    inc rcx
    cmp rcx, r8
    jb 14b
    add rdi, [rsp+24]
    dec rdx
    jnz 13b
    jmp 6f
20: mov r8, [rbx+T_DIMS]            # Q8_0 -> fewer bits per value
    shr r8, 5
    mov [rsp+40], rdx               # rows left
21: lea r11, [rdi+r8*2]
    xor ecx, ecx                    # block
22: movzx eax, word ptr [rsi]       # scale * 127 / (L - 1)
    vmovd xmm0, eax
    vcvtph2ps xmm0, xmm0
    vmulss xmm0, xmm0, [rip+lossy_rs]
    vcvtps2ph xmm0, xmm0, 0
    vmovd eax, xmm0
    mov [rdi+rcx*2], ax
    lea r10, [rip+lossy_tab+128]
    xor edx, edx                    # the 32 stored values of the block, one per byte
23: movsx rax, byte ptr [rsi+rdx+2]
    mov al, [r10+rax]
    mov [rsp+48+rdx], al
    inc edx
    cmp edx, 32
    jb 23b
    xor edx, edx                    # low nibbles: value j and value j + 16
24: mov al, [rsp+48+rdx]
    and al, 15
    mov r9b, [rsp+64+rdx]
    shl r9b, 4
    or al, r9b
    mov [r11+rdx], al
    inc edx
    cmp edx, 16
    jb 24b
    add r11, 16
    mov eax, [rsp+32]
    cmp eax, GT_N4
    je 28f
    cmp eax, GT_N5
    je 26f
    xor edx, edx                    # 6 bits: two high bits of values j, j + 8, j + 16, j + 24
25: movzx eax, byte ptr [rsp+48+rdx]
    shr eax, 4
    movzx r9d, byte ptr [rsp+56+rdx]
    shr r9d, 4
    shl r9d, 2
    or eax, r9d
    movzx r9d, byte ptr [rsp+64+rdx]
    shr r9d, 4
    shl r9d, 4
    or eax, r9d
    movzx r9d, byte ptr [rsp+72+rdx]
    shr r9d, 4
    shl r9d, 6
    or eax, r9d
    mov [r11+rdx], al
    inc edx
    cmp edx, 8
    jb 25b
    add r11, 8
    jmp 28f
26: xor edx, edx                    # 5 bits: one high bit per value, value i at bit i
    xor r9d, r9d
27: movzx eax, byte ptr [rsp+48+rdx]
    shr eax, 4
    xchg ecx, edx
    shl eax, cl
    xchg ecx, edx
    or r9d, eax
    inc edx
    cmp edx, 32
    jb 27b
    mov [r11], r9d
    add r11, 4
28: add rsi, 34
    inc rcx
    cmp rcx, r8
    jb 22b
    add rdi, [rsp+24]
    dec qword ptr [rsp+40]
    jnz 21b
    jmp 6f
30: mov rcx, [rbx+T_DIMS]           # K blocks: the weights of every two sub-blocks
    shr rcx, 8                      # interleaved (k_perm)
    imul rcx, rdx
    call k_perm
loc_next:
6:  mov rax, [rbx+T_DIMS+8]
    add [rsp+16], rax
    dec r13
    jnz 3b
8:  inc r12
    jmp 2b
9:  add rsp, 88
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.skip 250, 0xcc                     # keeps the code after it a multiple of 256 bytes from where it was measured

# rdi = tensor entry, rdx = scratch (f32) -> rax = the tensor as f32: its own data when it
# is stored as f32, else the scratch, filled.  Clobbers what tensor_f32 clobbers.
tensor_ptr:
    cmp dword ptr [rdi+T_TYPE], GT_F32
    jne 1f
    mov rax, [rdi+T_DATA]
    ret
1:  push rdx
    call tensor_f32
    pop rax
    ret

# y = softmax(x): exp(x - max) / sum, the sum in double precision.  Eight values at a time
# (vexp8 computes each value exactly as expf does), the sum in index order.
# rsi = x, rdx = y (may be x), rcx = n > 0; both hold n rounded up to a multiple of 8.
# Clobbers rax, r8, ymm0-ymm5.
softmax:
    vmovss xmm4, [rsi]
    mov r8d, 1
1:  cmp r8, rcx
    jae 2f
    vmaxss xmm4, xmm4, [rsi+r8*4]
    inc r8
    jmp 1b
2:  vshufps xmm4, xmm4, xmm4, 0
    vinsertf128 ymm4, ymm4, xmm4, 1
    xor r8d, r8d
3:  vmovups ymm0, [rsi+r8*4]
    vsubps ymm0, ymm0, ymm4
    call vexp8
    vmovups [rdx+r8*4], ymm0
    add r8, 8
    cmp r8, rcx
    jb 3b
    vxorpd xmm5, xmm5, xmm5
    xor r8d, r8d
5:  vcvtss2sd xmm0, xmm0, dword ptr [rdx+r8*4]
    vaddsd xmm5, xmm5, xmm0
    inc r8
    cmp r8, rcx
    jb 5b
    vcvtsd2ss xmm5, xmm5, xmm5
    vmovss xmm0, [rip+f_one]
    vdivss xmm0, xmm0, xmm5
    vshufps xmm0, xmm0, xmm0, 0
    vinsertf128 ymm0, ymm0, xmm0, 1
    xor r8d, r8d
4:  vmulps ymm1, ymm0, [rdx+r8*4]
    vmovups [rdx+r8*4], ymm1
    add r8, 8
    cmp r8, rcx
    jb 4b
    ret

# Run fn (rdi) for every token of the batch: rbp = its workspace, r12 = its index (see
# TPAR_BEGIN).  One token, or a dump of the intermediate vectors being written: the calls
# are made here, in order.  Two or three tokens: with the helper threads (pool_pair).
# More: as a row job on all threads.  Clobbers all caller-saved registers.
tok_par:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [rip+tp_fn], rdi
    cmp qword ptr [rip+bt], 2
    jb 1f
    cmp qword ptr [rip+dump_fd], 0
    jl 2f
    cmp qword ptr [rip+dump_logits_only], 0
    jne 2f
1:  TLOOP
    push rbp
    push r12
    call [rip+tp_fn]                # (the body may clobber every register)
    pop r12
    pop rbp
    TNEXT
    jmp 9f
2:  cmp qword ptr [rip+bt], 4       # a row job for the tokens costs more than it saves below
    jae 3f                          # 4 tokens (measured); a token and its drafts go to the
    lea rdi, [rip+tp_one]           # main thread and its helper
    mov rsi, [rip+bt]
    call pool_pair
    jmp 9f
3:  mov rsi, [rip+bt]               # the first half of the tokens to the threads of node 0
    mov rdx, rsi
    shr rsi, 1
    sub rdx, rsi
    mov [rip+tp_r0], rsi
    lea rdi, [rip+tp_job]
    mov ecx, 1
    call pool_rows
9:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
# Call of pool_pair for tok_par: rdi = token.
tp_one:
    mov r12, rdi
    mov rbp, rdi
    imul rbp, [rip+ws_size]
    add rbp, [rip+ws_base]
    jmp [rip+tp_fn]
# Row job of tok_par: rdi = node, rsi = first, rdx = end token of that node's half.
tp_job:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12, rsi
    mov r13, rdx
    test rdi, rdi
    jz 1f
    add r12, [rip+tp_r0]
    add r13, [rip+tp_r0]
1:  mov rbp, r12
    imul rbp, [rip+ws_size]
    add rbp, [rip+ws_base]
    push r12
    push r13
    call [rip+tp_fn]
    pop r13
    pop r12
    inc r12
    cmp r12, r13
    jb 1b
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# One product for the whole batch: y_t = W x_t for every token t.
# rdi = tensor entry (all its rows), rsi = workspace offset of x, rdx = workspace offset
# of y, rcx = 0 or a routine the worker threads run on every finished part of a result:
# fn(rbp = view with SEG_Y, rsi = first row, rdx = end row), free to clobber registers.
# Clobbers all caller-saved registers.
prod_dense:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov rbx, rdi
    mov r13, rsi
    mov r14, rdx
    push rcx
    PROF_ON P_MATVEC
    mov rdi, rbx
    call mv_begin
    pop rcx
    mov [rip+mv_post], rcx
    mov [rip+tp_a], r13
    TPAR_BEGIN
    mov rsi, [rip+tp_a]
    add rsi, rbp
    mov rdi, r12
    jmp mv_act
    TPAR_END
    mov rdi, rbx
    xor esi, esi
    mov rdx, [rbx+T_DIMS+8]
    call mv_seg
    TLOOP
    mov rdi, r12
    lea rsi, [rbp+r14]
    call mv_pair
    TNEXT
    call mv_run
    PROF_OFF P_MATVEC
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# Several products of the same x in one job: y_k,t = W_k x_t for every tensor k of a list
# and every token t.  A job costs the same few microseconds however small it is, and the
# main thread waits for its last chunk, so two small products are cheaper as one.
# rdi = list of pairs {tensor entry, workspace offset of y}, rsi = workspace offset of x,
# rcx = pairs (> 0).  The tensors must have one element type and one row length; a list
# that does not is done one product after the other.  Clobbers all caller-saved registers.
prod_multi:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi
    mov r13, rsi
    mov r15, rcx
    mov rax, [rbx]                  # one type, one row length?
    mov r8d, [rax+T_TYPE]
    mov r9, [rax+T_DIMS]
    mov rcx, r15
    mov rdx, rbx
1:  mov rax, [rdx]
    cmp r8d, [rax+T_TYPE]
    jne 5f
    cmp r9, [rax+T_DIMS]
    jne 5f
    add rdx, 16
    dec rcx
    jnz 1b
    PROF_ON P_MATVEC
    mov rdi, [rbx]
    call mv_begin
    mov qword ptr [rip+mv_post], 0
    mov [rip+tp_a], r13
    TPAR_BEGIN
    mov rsi, [rip+tp_a]
    add rsi, rbp
    mov rdi, r12
    jmp mv_act
    TPAR_END
2:  mov rdi, [rbx]
    mov r14, [rbx+8]
    xor esi, esi
    mov rdx, [rdi+T_DIMS+8]
    call mv_seg
    TLOOP
    mov rdi, r12
    lea rsi, [rbp+r14]
    call mv_pair
    TNEXT
    add rbx, 16
    dec r15
    jnz 2b
    call mv_run
    PROF_OFF P_MATVEC
    jmp 9f
5:  mov rdi, [rbx]
    mov rsi, r13
    mov rdx, [rbx+8]
    xor ecx, ecx
    call prod_dense
    add rbx, 16
    dec r15
    jnz 5b
9:  pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# Hyper-connection mix (SPEC.md 3.1, 3.3) for every token: R -> xm, and inj when the down
# tensor has 260 rows.  rdi = norm, rsi = down or down_inject, rdx = up (tensor entries).
# Clobbers all caller-saved registers.
hc_mix:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r13, rsi
    mov r14, rdx
    lea rdx, [rip+gam]
    call tensor_ptr
    mov [rip+gam_p], rax
    mov [rip+tp_b], r13
    cmp dword ptr [r13+T_TYPE],GT_Q8R
    jne .Lhc_plain
    cmp qword ptr [r13+T_DIMS],HCD
    jne .Lhc_plain
    PROF_ON P_MATVEC
    mov rdi,r13
    call mv_begin
    TPAR_BEGIN
    lea rsi,[rbp+O_R]
    lea rdx,[rbp+O_xn]
    lea rax,[rip+slot_x]
    mov [rax+r12*8],rdx
    mov r8,[rip+gam_p]
    mov ecx,D
    vmovss xmm0,[rip+f_eps]
    push r12
    push r13
    push r14
    push r15
    mov rax,r12
    shl rax,10
    lea r13,[rip+act_d]
    add r13,rax
    lea r14,[rip+act_bs]
    add r14,rax
    lea r12,[rip+act_q]
    lea r12,[r12+rax*8]
    push r12
    call rms_q8_4
    pop rdi
    mov ecx,HCD
    call hc_order                   # transpose_q8r, where the kernel reads them so (zzhook.s)
    pop r15
    pop r14
    pop r13
    pop r12
    DUMPW d_hc_norm, xn, HCD
    TPAR_END
    mov rdi,r13
    xor esi,esi
    mov rdx,[rdi+T_DIMS+8]
    call mv_seg
    TLOOP
    mov rdi,r12
    lea rsi,[rbp+O_li]
    call mv_pair
    TNEXT
    call mv_run
    PROF_OFF P_MATVEC
    jmp .Lhc_ready
.Lhc_plain:
    TPAR_BEGIN
    lea rsi, [rbp+O_R]              # the four streams, each with its own norm
    lea rdx, [rbp+O_xn]
    mov r8, [rip+gam_p]
    mov ecx, D
    vmovss xmm0, [rip+f_eps]
    call rms_norm4
    DUMPW d_hc_norm, xn, HCD
    TPAR_END
    mov rdi, r13
    mov esi, O_xn
    mov edx, O_li
    xor ecx, ecx
    call prod_dense
.Lhc_ready:
    TPAR_BEGIN
    mov rbx, [rip+tp_b]             # the down tensor
    lea rsi, [rbp+O_li]
    mov rcx, [rbx+T_DIMS+8]
    vmovss xmm0, [rip+f_quarter]
    call vec_scale
    cmp qword ptr [rbx+T_DIMS+8], 260
    jne 2f
    vmovups xmm0, [rbp+O_li+256*4]
    vmovups [rbp+O_inj], xmm0
2:  lea rsi, [rbp+O_li]
    mov ecx, 256
    call vec_silu
    TPAR_END
    mov rdi, r14
    mov esi, O_li
    mov edx, O_sgt
    lea rcx, [rip+post_sigmoid]
    MWARM O_xn, HCD*4               # the mix of the streams reads xn again
    call prod_dense
    TPAR_BEGIN
    vbroadcastss ymm2, dword ptr [rip+f_quarter]
    xor ebx, ebx
3:  vmovups ymm0, [rbp+O_xn+rbx*4]
    vmulps ymm0, ymm0, [rbp+O_sgt+rbx*4]
    vmovups ymm1, [rbp+O_xn+rbx*4+D*4]
    vmulps ymm1, ymm1, [rbp+O_sgt+rbx*4+D*4]
    vaddps ymm0, ymm0, ymm1
    vmovups ymm1, [rbp+O_xn+rbx*4+2*D*4]
    vmulps ymm1, ymm1, [rbp+O_sgt+rbx*4+2*D*4]
    vaddps ymm0, ymm0, ymm1
    vmovups ymm1, [rbp+O_xn+rbx*4+3*D*4]
    vmulps ymm1, ymm1, [rbp+O_sgt+rbx*4+3*D*4]
    vaddps ymm0, ymm0, ymm1
    vmulps ymm0, ymm0, ymm2
    vmovups [rbp+O_xm+rbx*4], ymm0
    add rbx, 8
    cmp rbx, D
    jb 3b
    DUMPW d_hc_mixed, xm, D
    TPAR_END
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# Hyper-connection combine (SPEC.md 3.2) for every token: R[d, s] += bo[d] * 2 sigmoid(inj[s]).
# Clobbers all caller-saved registers.
hc_combine:
    push rbp
    push r12
    push r13
    TPAR_BEGIN
    DUMPW d_hc_inj, inj, 4
    xor r13d, r13d
1:  vmovss xmm0, [rbp+O_inj+r13*4]
    call sigmoidf
    vaddss xmm0, xmm0, xmm0
    vshufps xmm0, xmm0, xmm0, 0
    vinsertf128 ymm0, ymm0, xmm0, 1
    mov rdx, r13
    shl rdx, 13
    lea rax, [rbp+O_R]
    add rax, rdx
    xor ecx, ecx
2:  vmulps ymm1, ymm0, [rbp+O_bo+rcx*4]
    vaddps ymm1, ymm1, [rax+rcx*4]
    vmovups [rax+rcx*4], ymm1
    add rcx, 8
    cmp rcx, D
    jb 2b
    inc r13
    cmp r13, 4
    jb 1b
    DUMPW d_hc_comb, R, HCD
    TPAR_END
    pop r13
    pop r12
    pop rbp
    ret

# Feed-forward half (SPEC.md 6) for every token: xm -> bo.
# Clobbers all caller-saved registers.
ffn:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    sub rsp, 32                     # router logits and the gate of the shared expert
    LT rdi, X_FGI
    mov [rsp], rdi
    mov qword ptr [rsp+8], O_lg
    LT rdi, X_FGIS
    mov [rsp+16], rdi
    mov qword ptr [rsp+24], O_sgate
    mov rdi, rsp
    mov esi, O_xm
    mov ecx, 2
    call prod_multi
    add rsp, 32
    TPAR_BEGIN
    DUMPW d_mlogits, lg, 256
    lea rsi, [rbp+O_lg]
    lea rdx, [rbp+O_pb]
    mov ecx, 256
    call softmax
    DUMPW d_mprobs, pb, 256
    lea rdi, [rbp+O_lg]             # lg becomes the work copy for the selection
    lea rsi, [rbp+O_pb]
    mov ecx, 256
    call vec_copy
    xor r13d, r13d
1:  lea rax, [rbp+O_lg]             # largest remaining probability, lowest index on ties
    vmovss xmm0, [rax]
    xor edx, edx
    mov ecx, 1
2:  vmovss xmm1, [rax+rcx*4]
    vucomiss xmm1, xmm0
    jbe 3f
    vmovaps xmm0, xmm1
    mov edx, ecx
3:  inc ecx
    cmp ecx, 256
    jb 2b
    mov [rbp+O_top_i+r13*4], edx
    vmovss [rbp+O_top_w+r13*4], xmm0
    mov dword ptr [rax+rdx*4], 0xbf800000   # -1: taken
    inc r13
    cmp r13, 8
    jb 1b
    mov r8, [rip+route]             # test hook: forced choice (trunk blocks only)
    test r8, r8
    jz 5f
    cmp qword ptr [rip+cur_il], N_LAYER
    jae 5f
    mov rax, [rip+n_past]
    add rax, r12
    imul rax, rax, N_LAYER
    add rax, [rip+cur_il]
    shl rax, 3
    lea rcx, [rax+8]
    cmp rcx, [rip+route_n]
    ja .Lroute
    lea r8, [r8+rax*4]
    xor ecx, ecx
4:  mov eax, [r8+rcx*4]
    cmp eax, 256
    jae .Lroute
    mov [rbp+O_top_i+rcx*4], eax
    vmovss xmm0, [rbp+O_pb+rax*4]
    vmovss [rbp+O_top_w+rcx*4], xmm0
    inc ecx
    cmp ecx, 8
    jb 4b
5:  DUMPW d_mtopk, top_i, 8
    vxorps xmm0, xmm0, xmm0
    xor ecx, ecx
6:  vaddss xmm0, xmm0, [rbp+O_top_w+rcx*4]
    inc ecx
    cmp ecx, 8
    jb 6b
    vmaxss xmm0, xmm0, [rip+f_clamp]
    xor ecx, ecx
7:  vmovss xmm1, [rbp+O_top_w+rcx*4]
    vdivss xmm1, xmm1, xmm0
    vmovss [rbp+O_top_w+rcx*4], xmm1
    inc ecx
    cmp ecx, 8
    jb 7b
    DUMPW d_mwn, top_w, 8
    TPAR_END

    call warm_begin                 # the idle threads fetch up and gate of the experts the
    xor r13d, r13d                  # first token chose while the product is set up
1:  mov rax, [rip+ws_base]
    mov r14d, [rax+O_top_i+r13*4]
    shl r14, 9
    LT rdi, X_FUE
    mov rsi, r14
    mov edx, 512
    call warm_add
    LT rdi, X_FGE
    mov rsi, r14
    mov edx, 512
    call warm_add
    inc r13
    cmp r13, 8
    jb 1b
    call warm_publish
    LT rdi, X_FUE                   # up and gate of the chosen experts: one product
    LT rax, X_FGE
    mov ecx, [rdi+T_TYPE]
    cmp ecx, [rax+T_TYPE]
    jne .Lexp_type
    lea rdi, [rip+ex_cnt]           # group the choices of the batch by expert, so that
    xor eax, eax                    # an expert several tokens chose is read once
    mov ecx, 256
    rep stosd
    TLOOP
    xor ecx, ecx
1:  mov eax, [rbp+O_top_i+rcx*4]
    lea rdx, [rip+ex_cnt]
    inc dword ptr [rdx+rax*4]
    inc ecx
    cmp ecx, 8
    jb 1b
    TNEXT
    lea rsi, [rip+ex_cnt]
    lea rdi, [rip+ex_start]
    lea r8, [rip+ex_fill]
    xor eax, eax
    xor ecx, ecx
2:  mov [rdi+rcx*4], eax
    mov [r8+rcx*4], eax
    add eax, [rsi+rcx*4]
    inc ecx
    cmp ecx, 256
    jb 2b
    mov [rdi+256*4], eax
    xor r12d, r12d                  # TLOOP, its "mov rbp, [rip+ws_base]" in env_ffn, which
    call env_ffn                    # reads the experts of the pass ahead on a machine the
    .byte 0x66, 0x90                # model does not fit into (zenv.s)
77:
    xor ecx, ecx
3:  mov eax, [rbp+O_top_i+rcx*4]
    lea r8, [rip+ex_fill]
    mov edx, [r8+rax*4]
    inc dword ptr [r8+rax*4]
    mov rax, r12
    shl eax, 8
    or eax, ecx
    lea r8, [rip+ex_items]
    mov [r8+rdx*4], eax
    inc ecx
    cmp ecx, 8
    jb 3b
    TNEXT
    PROF_ON P_MATVEC
    LT rdi, X_FUE
    call mv_begin
    lea rax, [rip+post_gate_silu]   # silu of the gate results on the threads that
    mov [rip+mv_post], rax          # computed them
    TPAR_BEGIN
    lea rsi, [rbp+O_xm]
    mov rdi, r12
    jmp mv_act
    TPAR_END
    xor r13d, r13d                  # expert
4:  lea rax, [rip+ex_cnt]
    cmp dword ptr [rax+r13*4], 0
    je 8f
    xor ebx, ebx                    # 0: up, 1: gate
5:  LT rdi, X_FUE
    test ebx, ebx
    jz 6f
    LT rdi, X_FGE
6:  mov rsi, r13
    shl rsi, 9
    mov edx, 512
    call mv_seg
    lea rax, [rip+ex_start]
    mov r14d, [rax+r13*4]
7:  lea rax, [rip+ex_items]
    mov eax, [rax+r14*4]
    mov edi, eax
    shr edi, 8                      # token: its slot
    movzx eax, al                   # rank
    shl rax, 11
    mov rsi, rdi
    imul rsi, rsi, WS_SIZE
    add rsi, [rip+ws_base]
    lea rsi, [rsi+rax+O_eu]
    test ebx, ebx
    jz 71f
    add rsi, O_eg-O_eu
71: call mv_pair
    inc r14d
    lea rax, [rip+ex_start]
    cmp r14d, [rax+r13*4+4]
    jb 7b
    inc ebx
    cmp ebx, 2
    jb 5b
8:  inc r13
    cmp r13, 256
    jb 4b
    call mv_run
    PROF_OFF P_MATVEC
    call warm_begin                 # their down matrices, while the shared expert's up and
    xor r13d, r13d                  # gate are computed
81: mov rax, [rip+ws_base]
    mov esi, [rax+O_top_i+r13*4]
    shl rsi, 11
    LT rdi, X_FDE
    mov edx, D
    call warm_add
    inc r13
    cmp r13, 8
    jb 81b
    call warm_publish
    lea rdi, [rip+ffn_mul]          # silu(gate) * up of the experts: on the main thread
    call side_set                   # while the shared expert's up and gate are computed
    sub rsp, 32                     # shared expert: up and gate
    LT rdi, X_FUS
    mov [rsp], rdi
    mov qword ptr [rsp+8], O_seu
    LT rdi, X_FGS
    mov [rsp+16], rdi
    mov qword ptr [rsp+24], O_seg
    mov rdi, rsp
    mov esi, O_xm
    mov ecx, 2
    call prod_multi
    add rsp, 32
    call side_done
    PROF_ON P_MATVEC
    LT rdi, X_FDE                   # down of the chosen experts: one product
    call mv_begin
    TPAR_BEGIN
    xor r13d, r13d
9:  mov rax, r13
    shl rax, 11
    lea rsi, [rbp+O_eg+rax]
    lea rdi, [r13+r12*8]            # slot
    call mv_act
    inc r13
    cmp r13, 8
    jb 9b
    TPAR_END
    xor r13d, r13d
10: lea rax, [rip+ex_cnt]
    cmp dword ptr [rax+r13*4], 0
    je 12f
    LT rdi, X_FDE
    mov rsi, r13
    shl rsi, 11
    mov edx, D
    call mv_seg
    lea rax, [rip+ex_start]
    mov r14d, [rax+r13*4]
11: lea rax, [rip+ex_items]
    mov eax, [rax+r14*4]
    mov edx, eax
    shr edx, 8                      # token
    movzx eax, al                   # rank
    lea rdi, [rax+rdx*8]            # slot
    shl rax, 13
    imul rsi, rdx, WS_SIZE
    add rsi, [rip+ws_base]
    lea rsi, [rsi+rax+O_exs]
    call mv_pair
    inc r14d
    lea rax, [rip+ex_start]
    cmp r14d, [rax+r13*4+4]
    jb 11b
12: inc r13
    cmp r13, 256
    jb 10b
    call mv_run
    PROF_OFF P_MATVEC
    TPAR_BEGIN
    lea rsi, [rbp+O_seg]
    lea rdx, [rbp+O_seu]
    mov ecx, 512
    jmp swiglu
    TPAR_END
    lea rdi, [rip+ffn_sum]          # the weighted sum of the experts: on the main thread
    call side_set                   # while the shared expert's down is computed
    LT rdi, X_FDS
    mov esi, O_seg
    mov edx, O_ex
    xor ecx, ecx
    MWARM O_R, 2*HCD*4              # the combine and the next mixer: R and xn
    mov rax, [rip+cur_il]           # and its norm weights: of the next block, or the head's
    inc rax
    cmp rax, N_LAYER
    ja 15f
    jb 14f
    mov rax, [rip+g_tab+16]
    jmp 16f
14: shl rax, LT_SHIFT                # (rcx is the post-op of the product: 0)
    lea r8, [rip+ltab]
    mov rax, [r8+rax+X_HAN*8]
16: NWARM
15: call prod_dense
    call side_done
    TPAR_BEGIN
    vmovss xmm0, [rbp+O_sgate]
    call sigmoidf
    vshufps xmm0, xmm0, xmm0, 0
    vinsertf128 ymm0, ymm0, xmm0, 1
    xor ecx, ecx
1:  vmulps ymm1, ymm0, [rbp+O_ex+rcx]
    vaddps ymm1, ymm1, [rbp+O_moe+rcx]
    vmovups [rbp+O_bo+rcx], ymm1
    add ecx, 32
    cmp ecx, D*4
    jb 1b
    DUMPW d_fout, bo, D
    TPAR_END
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.Lroute:
    lea rsi, [rip+e_route]
    jmp die
.Lexp_type:
    lea rsi, [rip+e_exptype]
    jmp die

# Bodies of ffn, run as TPAR bodies are (rbp = the token's workspace, r12 = the token).
# silu(gate) * up of the eight chosen experts; the silu is done (post_gate_silu).
ffn_mul:
    lea rsi, [rbp+O_eg]
    lea rdx, [rbp+O_eu]
    mov ecx, 8*512
    jmp vec_mul
# The weighted sum of their outputs, in the order of the choice.
ffn_sum:
    lea rdi, [rbp+O_moe]
    xor eax, eax
    mov ecx, D
    rep stosd
    xor r13d, r13d
1:  vbroadcastss ymm0, dword ptr [rbp+O_top_w+r13*4]
    mov rax, r13
    shl rax, 13
    lea rax, [rbp+O_exs+rax]
    xor ecx, ecx
2:  vmulps ymm1, ymm0, [rax+rcx]
    vaddps ymm1, ymm1, [rbp+O_moe+rcx]
    vmovups [rbp+O_moe+rcx], ymm1
    add ecx, 32
    cmp ecx, D*4
    jb 2b
    inc r13
    cmp r13, 8
    jb 1b
    DUMPW d_mout, moe, D
    ret

# Work on every token that the next product does not read (rdi = a TPAR body).  With a batch
# of at most SIDE_MAX tokens the main thread does it once it has handed out that product,
# before its own part of it (side_fn, thread.s; the other threads take over that part if it
# is late); with more tokens side_done does it after the product, through tok_par.
# Clobbers rax.
.equ SIDE_MAX, 1                    # 1 measured better than 3 (D44)
side_set:
    cmp qword ptr [rip+bt], SIDE_MAX
    ja 1f
    mov [rip+side_body], rdi
    lea rax, [rip+side_run]
    mov [rip+side_fn], rax
    ret
1:  mov [rip+side_late], rdi
    ret
# After the product: what side_set left to do.  Clobbers all caller-saved registers.
side_done:
    cmp qword ptr [rip+side_fn], 0  # (no row job ran)
    je 1f
    mov qword ptr [rip+side_fn], 0
    call side_run
1:  mov rdi, [rip+side_late]
    test rdi, rdi
    jz 2f
    mov qword ptr [rip+side_late], 0
    jmp tok_par
2:  ret
side_run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    TLOOP
    push rbp
    push r12
    call [rip+side_body]
    pop r12
    pop rbp
    TNEXT
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# Linear-attention half (SPEC.md 5) for every token, in order: xm -> bo.  Token t reads
# the conv window and the delta-net state of state set t and writes those of set t + 1
# (a batch of one sequence and up to 16 tokens writes its last delta-net state only, and
# fwd_commit makes the one it accepts: delta_fix).
# Clobbers all caller-saved registers.
lin_attn:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    LT rdi, X_CONV                  # conv weights are used by the post-op of the product
    lea rdx, [rip+cvw]
    call tensor_ptr
    mov [rip+cvw_p], rax
    LT rdi, X_QKVG
    mov esi, O_xm
    mov edx, O_pz
    lea rcx, [rip+post_qkvz]
    call prod_dense
    LT rdi, X_BA
    mov esi, O_xm
    mov edx, O_ba
    xor ecx, ecx
    call prod_dense
    LT rdi, X_DTB
    lea rdx, [rip+t32a]
    call tensor_f32
    LT rdi, X_SSA
    lea rdx, [rip+t32b]
    call tensor_f32
    LT rdi, X_SSN
    lea rdx, [rip+gam]
    call tensor_f32
    cmp qword ptr [rip+bt], 2
    jb 70f
    cmp qword ptr [rip+dump_fd], 0
    jl 72f
    cmp qword ptr [rip+dump_logits_only], 0
    jne 72f
70: TLOOP                           # one token, or a pass that is dumped: token by token
    call lin_p1
    mov rax, [rip+cur_lidx]
    imul rax, rax, LSTATE
    lea rcx, [rip+tk_rd]
    mov r13, [rcx+r12*8]
    add r13, rax                    # state read: window, then delta-net state
    lea rcx, [rip+tk_wr]
    mov r14, [rcx+r12*8]
    add r14, rax                    # state written
    lea rax, [r13+CW_SIZE]
    mov [rip+dj_src], rax
    lea rax, [r14+CW_SIZE]
    mov [rip+dj_dst], rax
    mov [rip+dj_ws], rbp
    lea rax, [r12+1]                # the last token of the batch: nobody reads its new
    cmp rax, [rip+bt]               # state in this pass
    sete al
    movzx eax, al
    mov [rip+dj_nt], rax
    lea rdi, [rip+delta_job]        # the 32 value heads on all threads
    mov esi, 16
    mov edx, 16
    mov ecx, 1
    call pool_rows
    call lin_p3
    TNEXT
    jmp 73f
72: lea rdi, [rip+lin_p1]           # a batch: the delta rule for all its tokens in one job
    call tok_par
    mov rax, [rip+cur_lidx]
    imul rax, rax, LSTATE
    add rax, CW_SIZE
    mov [rip+djb_off], rax
    xor eax, eax                    # every version for two sequences; a batch of one
    xor ecx, ecx                    # sequence (up to 16 tokens) writes its last, and
    cmp qword ptr [rip+bt_big], 0   # fwd_commit makes the version it accepts (delta_fix);
    jne 74f                         # the first pass touches every set (tab_local)
    mov rdx, [rip+fb_two]
    or rdx, [rip+djf_off]
    setnz al
    setz cl
74: mov [rip+djb_all], rax
    mov [rip+djf_pend], rcx
    mov rax, [rip+bt]
    mov [rip+djf_bt], rax
    lea rdi, [rip+delta_job_b]
    mov esi, 16*DJB_S
    mov edx, 16*DJB_S
    mov ecx, 1
    call pool_rows
    lea rdi, [rip+lin_p3]
    call tok_par
73:
    LT rdi, X_SSO
    mov esi, O_dout
    mov edx, O_bo
    xor ecx, ecx
    MWARM O_R, 2*HCD*4
    LT rax, X_HFN                   # and the norm weights of the next mixer
    NWARM
    call prod_dense
    TLOOP
    DUMPW d_lout, bo, D
    TNEXT
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# Per-token parts of a linear-attention block around the delta rule.  rbp = workspace of the
# token, r12 = its index.  Clobber rbx and all caller-saved registers; in a batch they run
# through tok_par, so they touch only the token's workspace.
# Before: beta and decay of the 32 value heads, L2 norm of the q and k heads.
.skip PAD_LP1, 0xcc                 # keeps the code after it a multiple of 256 bytes from where it was measured
lin_p1:
    DUMPW d_qkvz, pz, HCD
    DUMPW d_ba, ba, 64
    xor ebx, ebx
1:  vmovss xmm0, [rbp+O_ba+rbx*4]
    call sigmoidf
    vmovss [rbp+O_beta+rbx*4], xmm0
    vmovss xmm0, [rbp+O_ba+rbx*4+32*4]
    lea rax, [rip+t32a]
    vaddss xmm0, xmm0, [rax+rbx*4]
    call softplusf
    lea rax, [rip+t32b]
    vmulss xmm0, xmm0, [rax+rbx*4]
    vmovss [rbp+O_gdec+rbx*4], xmm0
    call expf
    vmovss [rbp+O_dec+rbx*4], xmm0
    inc rbx
    cmp ebx, 32
    jb 1b
    DUMPW d_beta, beta, 32
    DUMPW d_decay, gdec, 32
    DUMPW d_conv_silu, cv, HCD
    xor ebx, ebx                    # L2 norm of the 16 q heads and the 16 k heads
3:  lea rsi, [rbp+O_cv+rbx*4]
    mov rdx, rsi
    mov ecx, 128
    xor r8d, r8d
    vmovss xmm0, [rip+f_eps_l2]
    call rms_norm
    lea rsi, [rbp+O_cv+rbx*4]
    mov ecx, 128
    vmovss xmm0, [rip+f_rs128]
    call vec_scale
    add rbx, 128
    cmp rbx, 4096
    jb 3b
    DUMPW d_qk_l2, cv, 4096
    ret
# After: norm of the 32 output heads and the output gate.
lin_p3:
    DUMPW d_delta, dout, 4096
    xor ebx, ebx
4:  lea rsi, [rbp+O_dout+rbx*4]
    mov rdx, rsi
    mov ecx, 128
    lea r8, [rip+gam]
    vmovss xmm0, [rip+f_eps]
    call rms_norm
    add rbx, 128
    cmp rbx, 4096
    jb 4b
    DUMPW d_lnorm, dout, 4096
    xor ecx, ecx                    # output gate: sigmoid(z), applied by post_qkvz
5:  vmovups ymm0, [rbp+O_pz+HCD*4+rcx]
    vmulps ymm0, ymm0, [rbp+O_dout+rcx]
    vmovups [rbp+O_dout+rcx], ymm0
    add ecx, 32
    cmp ecx, 4096*4
    jb 5b
    DUMPW d_lfinal, dout, 4096
    ret

# Post-op of the hc `up` product: sigmoid of the finished part of the gate vector.
post_sigmoid:
    mov rcx, rdx
    sub rcx, rsi
    mov rax, [rbp+SEG_Y]
    lea rsi, [rax+rsi*4]
    jmp vec_sigmoid

# Post-op of the product of the chosen experts' up and gate matrices: silu in place on the
# rows of a gate result (a result inside eg of a token's workspace); up results are left.
# rbp = view, rsi = first row, rdx = end row.
post_gate_silu:
    mov rcx, rdx
    sub rcx, rsi
    jbe 1f
    mov r8, [rbp+SEG_Y]
    mov rax, r8
    sub rax, [rip+ws_base]
    xor edx, edx
    mov r9, WS_SIZE
    div r9                          # rdx = offset of the result in the workspace
    sub rdx, O_eg
    cmp rdx, 8*512*4
    jae 1f
    lea rsi, [r8+rsi*4]
    jmp vec_silu
1:  ret

# Post-op of the merged qkv / gate product of a linear-attention block (SPEC.md 5, steps
# 3, 4 and the gate of step 9).  Rows below 8192 are conv channels: the causal conv of
# kernel 4 over the window of the token's state set, silu, and the window of the next
# state set; rows from 8192 on are the output gate z: sigmoid in place.
# Tokens of a batch are handled in order for each part of the rows, so the window a token
# reads is already written.  rbp = view, rsi = first row, rdx = end row.
post_qkvz:
    push rsi
    push rdx
    cmp rsi, HCD
    jae 5f
    mov r10, [rbp+SEG_Y]            # pz of the token
    lea r11, [r10-O_pz]             # its workspace
    mov rax, r11
    sub rax, [rip+ws_base]
    xor edx, edx
    mov rcx, WS_SIZE
    div rcx                         # index of the token in the batch
    mov rcx, [rip+cur_lidx]
    imul rcx, rcx, LSTATE
    lea rdx, [rip+tk_rd]
    mov r8, [rdx+rax*8]
    add r8, rcx                     # window read
    lea rdx, [rip+tk_wr]
    mov r9, [rdx+rax*8]
    add r9, rcx                     # window written
    mov rdi, [rip+cvw_p]
    mov rcx, rsi
    mov rdx, [rsp]
    mov eax, HCD
    cmp rdx, rax
    cmova rdx, rax                  # end channel
    lea rdi, [rdi+rcx*8]
    lea rdi, [rdi+rcx*8]            # weights of the channel: 4 floats
1:  vmovss xmm0, [rdi]
    vmulss xmm0, xmm0, [r8+rcx*4]
    vmovss xmm1, [r8+rcx*4+HCD*4]
    vmovss xmm2, [r8+rcx*4+2*HCD*4]
    vmovss xmm3, [r10+rcx*4]
    vmovss [r9+rcx*4], xmm1
    vmovss [r9+rcx*4+HCD*4], xmm2
    vmovss [r9+rcx*4+2*HCD*4], xmm3
    vmulss xmm1, xmm1, [rdi+4]
    vaddss xmm0, xmm0, xmm1
    vmulss xmm2, xmm2, [rdi+8]
    vaddss xmm0, xmm0, xmm2
    vmulss xmm3, xmm3, [rdi+12]
    vaddss xmm0, xmm0, xmm3
    vmovss [r11+O_cv+rcx*4], xmm0
    add rdi, 16
    inc rcx
    cmp rcx, rdx
    jb 1b
    mov rsi, [rsp+8]
    sub rcx, rsi
    lea rsi, [r11+O_cv+rsi*4]
    call vec_silu
5:  pop rdx
    pop rsi
    cmp rdx, HCD
    jbe 6f
    mov eax, HCD
    cmp rsi, rax
    cmovb rsi, rax
    mov rcx, rdx
    sub rcx, rsi
    mov rax, [rbp+SEG_Y]
    lea rsi, [rax+rsi*4]
    jmp vec_sigmoid
6:  ret

# Row job: gated delta rule for value heads (SPEC.md 5, step 7).  Per head hv: state
# M[j*128 + i], key head hk = hv % 16; for every row j
#   delta = (v[j] - decay * dot(M_j, k)) * beta;  M'_j = decay * M_j + delta * k;
#   out[j] = dot(M'_j, q) / sqrt(128).
# Reads the state at dj_src, writes the new state at dj_dst; q, k, v, beta, decay and the
# output are in the workspace dj_ws.  rdi = node (heads 16 node ..), rsi = first, rdx = end.
# For a pass of one token and for passes that are dumped; batches use delta_job_b.
delta_job:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    shl rdi, 4
    lea r12, [rsi+rdi]
    lea rbp, [rdx+rdi]
    mov r8, [rip+dj_ws]
    mov r10, [rip+dj_nt]
    test qword ptr [rip+dj_dst], 31
    jz 1f
    xor r10d, r10d
1:  mov r13, r12
    shl r13, 16
    mov r9, r13
    add r13, [rip+dj_src]           # state of this head
    add r9, [rip+dj_dst]
    mov rax, r12
    and eax, 15
    shl eax, 9
    lea r14, [r8+O_cv+rax]          # q
    lea r15, [r14+D*4]              # k
    vbroadcastss ymm7, dword ptr [r8+O_dec+r12*4]
    xor ebx, ebx
2:  vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    xor ecx, ecx
3:  vmovups ymm2, [r13+rcx]
    vmulps ymm2, ymm2, [r15+rcx]
    vaddps ymm0, ymm0, ymm2
    vmovups ymm3, [r13+rcx+32]
    vmulps ymm3, ymm3, [r15+rcx+32]
    vaddps ymm1, ymm1, ymm3
    add ecx, 64
    cmp ecx, 512
    jb 3b
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmulss xmm0, xmm0, xmm7         # decay * dot(M_j, k)
    mov rax, r12
    shl rax, 7
    add rax, rbx
    vmovss xmm1, [r8+O_cv+rax*4+4096*4]
    vsubss xmm1, xmm1, xmm0
    vmulss xmm1, xmm1, [r8+O_beta+r12*4]
    vshufps xmm1, xmm1, xmm1, 0
    vinsertf128 ymm6, ymm1, xmm1, 1 # delta
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    xor ecx, ecx
    test r10d, r10d
    jnz 40f
4:  vmulps ymm2, ymm7, [r13+rcx]
    vmulps ymm3, ymm6, [r15+rcx]
    vaddps ymm2, ymm2, ymm3
    vmovups [r9+rcx], ymm2
    vmulps ymm2, ymm2, [r14+rcx]
    vaddps ymm0, ymm0, ymm2
    vmulps ymm4, ymm7, [r13+rcx+32]
    vmulps ymm5, ymm6, [r15+rcx+32]
    vaddps ymm4, ymm4, ymm5
    vmovups [r9+rcx+32], ymm4
    vmulps ymm4, ymm4, [r14+rcx+32]
    vaddps ymm1, ymm1, ymm4
    add ecx, 64
    cmp ecx, 512
    jb 4b
    jmp 41f
40: vmulps ymm2, ymm7, [r13+rcx]
    vmulps ymm3, ymm6, [r15+rcx]
    vaddps ymm2, ymm2, ymm3
    vmovntps [r9+rcx], ymm2
    vmulps ymm2, ymm2, [r14+rcx]
    vaddps ymm0, ymm0, ymm2
    vmulps ymm4, ymm7, [r13+rcx+32]
    vmulps ymm5, ymm6, [r15+rcx+32]
    vaddps ymm4, ymm4, ymm5
    vmovntps [r9+rcx+32], ymm4
    vmulps ymm4, ymm4, [r14+rcx+32]
    vaddps ymm1, ymm1, ymm4
    add ecx, 64
    cmp ecx, 512
    jb 40b
41:
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmulss xmm0, xmm0, [rip+f_rs128]
    vmovss [r8+O_dout+rax*4], xmm0
    add r13, 512
    add r9, 512
    inc ebx
    cmp ebx, 128
    jb 2b
    inc r12
    cmp r12, rbp
    jb 1b
    sfence
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# Row job: the gated delta rule (as delta_job) for all tokens of a batch.  For each value
# head and each row of its state, the row goes through the tokens in order while it is in
# the first-level cache: it is read from the set of the first token once, and each version
# that is kept is written past the caches to its set.  Tokens are taken DJB_G at a time
# (their q, k, v and outputs are copied to the stack, so that the same offsets in several
# workspaces do not fight for the same cache lines); between two groups the row goes
# through its set.  When the batch does not keep every version (djb_all = 0), only the
# version at the end of a group is written.
# A head is DJB_S parts of 128 / DJB_S rows, as in delta_job.
# rdi = node (heads 16 node ..), rsi = first part, rdx = end part (parts of a node: 16 DJB_S).
.equ DJB_SL, 2
.equ DJB_S, 1 << DJB_SL
# One batch of eight drafts plus the current token fits in one group.
# Reserve 64 bytes per scalar array and 80 for nine state pointers.
.equ DJB_G, 9
.equ DJB_ROW, 0
.equ DJB_K, 512
.equ DJB_DEC, DJB_K+DJB_G*512
.equ DJB_BETA, DJB_DEC+64
.equ DJB_DST, DJB_BETA+64
.equ DJB_SRC, DJB_DST+80
.equ DJB_G0, DJB_SRC+8
.equ DJB_LNT, DJB_SRC+16
.equ DJB_SP, DJB_SRC+24
.equ DJB_U, DJB_SRC+32
.equ DJB_J0, DJB_SRC+40
.equ DJB_Q, DJB_DEC+512
.equ DJB_V, DJB_Q+DJB_G*512
.equ DJB_OUT, DJB_V+DJB_G*512
.equ DJB_FRAME, DJB_OUT+DJB_G*512
.macro DJB_UPD row, st
    xor ecx, ecx
1:  vmulps ymm2, ymm7, [r13+rcx]
    vmulps ymm3, ymm6, [r15+rcx]
    vaddps ymm2, ymm2, ymm3
.if \row
    vmovaps [rsp+rcx], ymm2
.endif
.if \st == 1
    vmovups [r9+rcx], ymm2
.endif
.if \st == 2
    vmovntps [r9+rcx], ymm2
.endif
    vmulps ymm2, ymm2, [r14+rcx]
    vaddps ymm0, ymm0, ymm2
    vmulps ymm4, ymm7, [r13+rcx+32]
    vmulps ymm5, ymm6, [r15+rcx+32]
    vaddps ymm4, ymm4, ymm5
.if \row
    vmovaps [rsp+rcx+32], ymm4
.endif
.if \st == 1
    vmovups [r9+rcx+32], ymm4
.endif
.if \st == 2
    vmovntps [r9+rcx+32], ymm4
.endif
    vmulps ymm4, ymm4, [r14+rcx+32]
    vaddps ymm1, ymm1, ymm4
    add ecx, 64
    cmp ecx, 512
    jb 1b
.endm
delta_job_b:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rax, rsp
    sub rsp, DJB_FRAME+64
    and rsp, -64
    mov [rsp+DJB_SP], rax
    shl rdi, 4+DJB_SL
    add rsi, rdi
    mov [rsp+DJB_U], rsi
    lea rbp, [rdx+rdi]
10: mov rax, [rsp+DJB_U]            # a part: head r12, rows DJB_J0 .. + 128 / DJB_S
    mov r12, rax
    shr r12, DJB_SL
    and eax, DJB_S-1
    shl eax, 7-DJB_SL
    mov [rsp+DJB_J0], rax
    mov qword ptr [rsp+DJB_G0], 0
11: mov rax, [rsp+DJB_G0]           # a group of tokens of one sequence: r10 = its size
    lea rcx, [rip+tk_e]
    mov r10, [rcx+rax*8]
    sub r10, rax
    cmp r10, DJB_G
    jbe 12f
    mov r10d, DJB_G
12: mov rax, [rsp+DJB_G0]
    lea rcx, [rip+tk_rd]
    mov r13, [rcx+rax*8]
    add r13, [rip+djb_off]
    mov rdx, r12
    shl rdx, 16
    add r13, rdx
    mov rdx, [rsp+DJB_J0]
    shl rdx, 9
    add r13, rdx
    mov [rsp+DJB_SRC], r13
    lea rcx, [rip+tk_e]
    mov rcx, [rcx+rax*8]
    add rax, r10
    cmp rax, rcx                    # the last tokens of the sequence: nobody reads their state
    sete al                         # in this pass
    movzx eax, al
    or rax, [rip+djb_all]
    mov [rsp+DJB_LNT], rax
    xor r11d, r11d
13: mov rax, [rsp+DJB_G0]           # a token of the group: its inputs to the stack
    add rax, r11
    lea rcx, [rip+tk_wr]
    mov r9, [rcx+rax*8]
    add r9, [rip+djb_off]
    mov rdx, r12
    shl rdx, 16
    add r9, rdx
    lea rdx, [r11+1]
    cmp rdx, r10
    je 14f                          # the last of the group is always written
    cmp qword ptr [rip+djb_all], 0
    jne 14f
    xor r9d, r9d
14: mov [rsp+DJB_DST+r11*8], r9
    imul rdi, rax, WS_SIZE
    add rdi, [rip+ws_base]
    vmovss xmm0, [rdi+O_dec+r12*4]
    vmovss [rsp+DJB_DEC+r11*4], xmm0
    vmovss xmm0, [rdi+O_beta+r12*4]
    vmovss [rsp+DJB_BETA+r11*4], xmm0
    mov r8, r11
    shl r8, 9
    mov rax, r12
    and eax, 15
    shl eax, 9
    lea rsi, [rdi+rax+O_cv]         # q
    lea rdx, [rsp+r8+DJB_Q]
    call djb_cp
    lea rsi, [rdi+rax+O_cv+D*4]     # k
    lea rdx, [rsp+r8+DJB_K]
    call djb_cp
    mov rax, r12
    shl rax, 9
    lea rsi, [rdi+rax+O_cv+4096*4]  # v of the head
    lea rdx, [rsp+r8+DJB_V]
    call djb_cp
    cmp qword ptr [rip+djf_pend], 0 # and for delta_fix, once per head: its inputs
    je 15f
    cmp qword ptr [rsp+DJB_J0], 0
    jne 15f
    mov rcx, [rsp+DJB_G0]
    add rcx, r11
    call djf_save
15: inc r11
    cmp r11, r10
    jb 13b
    jmp 19f
    .skip PAD_DJB, 0xcc             # keeps the row loop a multiple of 256 bytes from where it was measured
19: mov rbx, [rsp+DJB_J0]
20: mov r13, [rsp+DJB_SRC]          # a row: first from the set, then from the stack
    xor r11d, r11d
21: mov rax, r11
    shl rax, 9
    lea r15, [rsp+rax+DJB_K]
    lea r14, [rsp+rax+DJB_Q]
    vbroadcastss ymm7, dword ptr [rsp+DJB_DEC+r11*4]
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    xor ecx, ecx
22: vmovups ymm2, [r13+rcx]
    vmulps ymm2, ymm2, [r15+rcx]
    vaddps ymm0, ymm0, ymm2
    vmovups ymm3, [r13+rcx+32]
    vmulps ymm3, ymm3, [r15+rcx+32]
    vaddps ymm1, ymm1, ymm3
    add ecx, 64
    cmp ecx, 512
    jb 22b
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmulss xmm0, xmm0, xmm7         # decay * dot(M_j, k)
    lea rdx, [rsp+rax+DJB_V]
    vmovss xmm1, [rdx+rbx*4]
    vsubss xmm1, xmm1, xmm0
    vmulss xmm1, xmm1, [rsp+DJB_BETA+r11*4]
    vshufps xmm1, xmm1, xmm1, 0
    vinsertf128 ymm6, ymm1, xmm1, 1 # delta
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    mov r9, [rsp+DJB_DST+r11*8]
    mov rdx, rbx
    shl rdx, 9
    lea rcx, [r11+1]
    cmp rcx, r10
    je 26f
    test r9, r9
    jz 25f
    add r9, rdx
    test r9, 31
    jnz 24f
    DJB_UPD 1, 2
    jmp 29f
24: DJB_UPD 1, 1
    jmp 29f
25: DJB_UPD 1, 0
    jmp 29f
26: add r9, rdx                     # the last token of the group: the row is not needed again
    test r9, 31
    jnz 27f
    cmp qword ptr [rsp+DJB_LNT], 0
    je 27f
    DJB_UPD 0, 2
    jmp 29f
27: DJB_UPD 0, 1
29: vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmulss xmm0, xmm0, [rip+f_rs128]
    lea rdx, [rsp+rax+DJB_OUT]
    vmovss [rdx+rbx*4], xmm0
    mov r13, rsp                    # DJB_ROW
    inc r11
    cmp r11, r10
    jb 21b
    add qword ptr [rsp+DJB_SRC], 512
    inc ebx
    test ebx, 128/DJB_S-1
    jnz 20b
    xor r11d, r11d
30: mov rax, [rsp+DJB_G0]           # the outputs of the part to the workspaces
    add rax, r11
    imul rdi, rax, WS_SIZE
    add rdi, [rip+ws_base]
    mov rax, r12
    shl rax, 9
    mov rcx, [rsp+DJB_J0]
    lea rdx, [rdi+rax+O_dout]
    lea rdx, [rdx+rcx*4]
    mov r8, r11
    shl r8, 9
    lea rsi, [rsp+r8+DJB_OUT]
    lea rsi, [rsi+rcx*4]
    call djb_cpr
    inc r11
    cmp r11, r10
    jb 30b
    mov rax, [rsp+DJB_G0]
    add rax, r10
    mov [rsp+DJB_G0], rax
    cmp rax, [rip+bt]
    jb 11b
    mov rax, [rsp+DJB_U]
    inc rax
    mov [rsp+DJB_U], rax
    cmp rax, rbp
    jb 10b
    sfence
    mov rsp, [rsp+DJB_SP]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
# Copy 512 bytes from rsi to rdx.  Clobbers rcx, ymm0.
djb_cp:
    xor ecx, ecx
1:  vmovups ymm0, [rsi+rcx]
    vmovups [rdx+rcx], ymm0
    add ecx, 32
    cmp ecx, 512
    jb 1b
    ret
# Copy the 512 / DJB_S bytes of a part from rsi to rdx.  Clobbers rcx, ymm0.
djb_cpr:
    xor ecx, ecx
1:  vmovups ymm0, [rsi+rcx]
    vmovups [rdx+rcx], ymm0
    add ecx, 32
    cmp ecx, 512/DJB_S
    jb 1b
    ret
    .fill 15, 1, 0x90               # (layout: the code after this keeps its place mod 256)

# Rotate the first 64 dims of a vector with a cos / sin table (SPEC.md 10).
# rsi = vector, rax = table (cos[32], sin[32]).  Clobbers rcx, xmm0-xmm5.
rope:
    xor ecx, ecx
1:  vmovss xmm0, [rsi+rcx*4]        # x0
    vmovss xmm1, [rsi+rcx*4+32*4]   # x1
    vmovss xmm2, [rax+rcx*4]        # cos
    vmovss xmm3, [rax+rcx*4+32*4]   # sin
    vmulss xmm4, xmm0, xmm2
    vmulss xmm5, xmm1, xmm3
    vsubss xmm4, xmm4, xmm5
    vmovss [rsi+rcx*4], xmm4
    vmulss xmm4, xmm0, xmm3
    vmulss xmm5, xmm1, xmm2
    vaddss xmm4, xmm4, xmm5
    vmovss [rsi+rcx*4+32*4], xmm4
    inc ecx
    cmp ecx, 32
    jb 1b
    ret

# Full-attention half (SPEC.md 4, dense causal form of 9.3) for every token: xm -> bo.
# K and V of the tokens go to the caches of the block at positions n_past + t; token t
# attends to every position up to its own.  Clobbers all caller-saved registers.
full_attn:
    push rbx
    push rbp
    push r12
    push r13
    xor eax, eax                    # the highest position of the batch
    xor ecx, ecx
    lea rdx, [rip+tk_pos]
70: cmp rax, [rdx+rcx*8]
    cmovb rax, [rdx+rcx*8]
    inc rcx
    cmp rcx, [rip+bt]
    jb 70b
    inc rax
    mov [rip+at_top], rax
    cmp rax, MAX_CTX
    ja .Lctx
    sub rsp, 48
    cmp qword ptr [rip+at_fill], 0
    je 60f
    LT rdi, X_AK                    # mtp_fill: K, V and the indexer key only
    mov [rsp], rdi
    mov qword ptr [rsp+8], O_kf
    LT rdi, X_AV
    mov [rsp+16], rdi
    mov qword ptr [rsp+24], O_vf
    mov rdi, rsp
    mov esi, O_xm
    mov ecx, 2
    call prod_multi
    LT rdi, X_IKP
    mov [rsp], rdi
    mov qword ptr [rsp+8], O_kr
    mov rdi, rsp
    mov esi, O_xm
    mov ecx, 1
    call prod_multi
    jmp 61f
60: LT rdi, X_AQ                    # q, k and v in one job
    mov [rsp], rdi
    mov qword ptr [rsp+8], O_qf
    LT rdi, X_AK
    mov [rsp+16], rdi
    mov qword ptr [rsp+24], O_kf
    LT rdi, X_AV
    mov [rsp+32], rdi
    mov qword ptr [rsp+40], O_vf
    mov rdi, rsp
    mov esi, O_xm
    mov ecx, 3
    call prod_multi
    LT rdi, X_IKP                   # the indexer key, and with it the indexer query, which
    mov [rsp], rdi                  # matters only past 512 full pools
    mov qword ptr [rsp+8], O_kr
    LT rdi, X_IQP
    mov [rsp+16], rdi
    mov qword ptr [rsp+24], O_iq
    mov ecx, 1
    mov rax, [rip+at_top]
    cmp rax, 2052
    jb 20f
    mov ecx, 2
20: mov rdi, rsp
    mov esi, O_xm
    call prod_multi
61: add rsp, 48
    LT rdi, X_AQN                   # the norm weights of q and of k
    lea rdx, [rip+gam]
    call tensor_f32
    LT rdi, X_AKN
    lea rdx, [rip+ple_gk]
    call tensor_f32
    lea rdi, [rip+attn_tok]         # per token: norms, rope, its K and V into the cache
    call tok_par
    TLOOP                           # the indexer: raw keys and pools, token after token,
    call qsa_pool
    TNEXT
    cmp qword ptr [rip+at_fill], 0  # mtp_fill: the caches are written, nobody reads the
    jne 63f                         # attention's output
    LT rdi, X_IQN                   # then for all tokens: the queries, one job for the scores
    lea rdx, [rip+ple_gq]           # of the pools, and each token's choice of cells
    call tensor_ptr
    mov [rip+qsa_iqn], rax
    lea rdi, [rip+qsa_prep]
    call tok_par
    mov rdi, [rip+q_scores]         # the queries side by side: score_job reads those of
    add rdi, 2*TMAX*(MAX_CTX/4)*4   # SC_G tokens for every pool, and in the workspaces
    TLOOP                           # they lie on the same lines of the caches (a
    lea rsi, [rbp+O_iq]             # workspace is a multiple of 8 KB)
    mov ecx, 256
    rep movsq
    TNEXT
    xor eax, eax
    xor ecx, ecx
    lea rdx, [rip+sc_n]
71: cmp rax, [rdx+rcx*8]
    cmovb rax, [rdx+rcx*8]
    inc rcx
    cmp rcx, [rip+bt]
    jb 71b
    test rax, rax
    jz 72f
    mov rcx, [rip+cur_sp]
    mov [rip+sc_pk], rcx
    mov rsi, rax
    shr rsi, 1
    mov [rip+sc_half], rsi
    mov rdx, rax
    sub rdx, rsi
    lea rdi, [rip+score_job]
    mov ecx, 64
    call pool_rows
    lea rdi, [rip+qsa_sel]
    call tok_par
72:
    vzeroupper
    lea rdi, [rip+attn_score_job]   # three jobs on all threads: q . K of every cell,
    mov rsi, [rip+bt]
    imul rsi, rsi, ATT_NCH
    mov rdx, rsi
    mov ecx, 1
    call pool_rows
    lea rdi, [rip+attn_soft_job]    # the softmax of every head,
    mov rsi, [rip+bt]
    shl rsi, 3
    mov rdx, rsi
    mov ecx, 1
    call pool_rows
    lea rdi, [rip+attn_v_job]       # the weighted sum of V and the output gate
    mov rsi, [rip+bt]
    shl rsi, 3
    mov rdx, rsi
    mov ecx, 1
    call pool_rows
    TLOOP
    DUMPW d_agated, dout, 4096
    TNEXT
    LT rdi, X_AO
    mov esi, O_dout
    mov edx, O_bo
    xor ecx, ecx
    MWARM O_R, 2*HCD*4
    LT rax, X_HFN                   # and the norm weights of the next mixer
    NWARM
    call prod_dense
    TLOOP
    DUMPW d_aout, bo, D
    TNEXT
63: pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.skip PAD_FILL, 0xcc                # keeps the code after it a multiple of 256 bytes from where it was measured
.Lctx:
    lea rsi, [rip+e_ctx]
    jmp die

# Work per token of a full-attention block before the indexer (through tok_par: rbp =
# workspace, r12 = index): q and k normed and rotated, q rounded to half precision, K and V
# of the token's position into the cache.  Touches the token's workspace and its own
# position of the cache.
attn_tok:
    xor ebx, ebx
1:  lea rsi, [rbp+O_qf+rbx*4]       # 16 heads: [q (256) | gate (256)]
    mov rdx, rsi
    mov ecx, 256
    lea r8, [rip+gam]
    vmovss xmm0, [rip+f_eps]
    call rms_norm
    add rbx, 512
    cmp rbx, HCD
    jb 1b
    xor ebx, ebx
2:  lea rsi, [rbp+O_kf+rbx*4]
    mov rdx, rsi
    mov ecx, 256
    lea r8, [rip+ple_gk]
    vmovss xmm0, [rip+f_eps]
    call rms_norm
    add rbx, 256
    cmp rbx, 512
    jb 2b
    TKPOS rax
    vcvtsi2ss xmm6, xmm6, eax       # theta_0 = position
    xor ebx, ebx
3:  vmovaps xmm0, xmm6
    call sincos
    vmovss [rbp+O_rope_cs+rbx*4], xmm1
    vmovss [rbp+O_rope_cs+rbx*4+32*4], xmm0
    vmulss xmm6, xmm6, [rip+f_theta]
    inc ebx
    cmp ebx, 32
    jb 3b
    xor ebx, ebx
4:  lea rsi, [rbp+O_qf+rbx*4]
    lea rax, [rbp+O_rope_cs]
    call rope
    add rbx, 512
    cmp rbx, HCD
    jb 4b
    lea rsi, [rbp+O_kf]
    lea rax, [rbp+O_rope_cs]
    call rope
    lea rsi, [rbp+O_kf+256*4]
    lea rax, [rbp+O_rope_cs]
    call rope
    DUMPW d_aq, qf, HCD
    DUMPW d_ak, kf, 512
    DUMPW d_av, vf, 512
    # llama.cpp keeps K and V in half precision and converts q for the dot product
    xor ebx, ebx
5:  lea rsi, [rbp+O_qf+rbx*4]
    mov ecx, 256
    call f16_round
    add rbx, 512
    cmp rbx, HCD
    jb 5b
    TKPOS rax
    shl rax, 10                     # 512 half floats per token
    TKC rdi, st_a
    lea rcx, [rip+tk_sa]
    mov [rcx+r12*8], rdi
    add rdi, rax
    TKC rdx, st_b
    lea rcx, [rip+tk_sb]
    mov [rcx+r12*8], rdx
    add rdx, rax
    xor ecx, ecx
6:  vmovups ymm0, [rbp+O_kf+rcx*2]
    vcvtps2ph xmmword ptr [rdi+rcx], ymm0, 0
    vmovups ymm0, [rbp+O_vf+rcx*2]
    vcvtps2ph xmmword ptr [rdx+rcx], ymm0, 0
    add ecx, 16
    cmp ecx, 1024
    jb 6b
    ret

# Indexer of a full-attention block (SPEC.md 9).  qsa_pool, token after token: keep the raw
# key of the token and pool the keys of a finished group of 4 tokens.  Then for the batch
# (full_attn): qsa_prep, the score job, qsa_sel list the cache cells each token attends to
# in its workspace (sel, nsel): everything up to itself while at most 512 pools are
# complete, else the 512 best-scoring pools and the unfinished tail.
# qsa_pool uses rbp = workspace, r12 = index in the batch; clobbers all caller-saved registers.
qsa_pool:
    push rbx
    push r13
    push r14
    push r15
    TKPOS r13                       # rank = position of the token
    lea rsi, [rbp+O_kr]             # raw key, as a half-precision cache keeps it
    mov ecx, 128
    call f16_round
    mov rax, r13                    # A ring of 32, not 4: a draft that is verified and then
    and eax, 31                     # rejected has written the slot of its position, which
    shl eax, 9                      # with 4 slots is the slot of a committed key of the
    TKC rdi, st_r                   # pool still open.  With 32 it is that of a position at
    add rdi, rax                    # least 17 back from the last committed one (a batch is
    lea rsi, [rbp+O_kr]             # the token and at most 15 drafts), whose pool is done.
    mov ecx, 128
    rep movsd
    mov rax, r13
    and eax, 3
    cmp eax, 3
    jne 3f
    mov rsi, r13                    # the pool is complete: mean, norm, rotate, keep
    and esi, 28
    shl esi, 9                      # its four slots: 0-3, 4-7, .. 28-31
    TKC rcx, st_r
    add rsi, rcx
    mov r14, r13
    shr r14, 2
    shl r14, 9
    TKC rcx, st_p
    add r14, rcx
    vbroadcastss ymm3, dword ptr [rip+f_quarter]
    xor ecx, ecx
1:  vmovups ymm0, [rsi+rcx]
    vaddps ymm0, ymm0, [rsi+rcx+512]
    vaddps ymm0, ymm0, [rsi+rcx+1024]
    vaddps ymm0, ymm0, [rsi+rcx+1536]
    vmulps ymm0, ymm0, ymm3
    vmovups [r14+rcx], ymm0
    add ecx, 32
    cmp ecx, 512
    jb 1b
    LT rdi, X_IKN
    lea rdx, [rip+gam]
    call tensor_ptr
    mov r8, rax
    mov rsi, r14
    mov rdx, r14
    mov ecx, 128
    vmovss xmm0, [rip+f_eps]
    call rms_norm
    lea rax, [r13-3]                # position of the first member
    vcvtsi2ss xmm6, xmm6, eax
    xor ebx, ebx
2:  vmovaps xmm0, xmm6
    call sincos
    lea rax, [rip+q_cs]
    vmovss [rax+rbx*4], xmm1
    vmovss [rax+rbx*4+32*4], xmm0
    vmulss xmm6, xmm6, [rip+f_theta]
    inc ebx
    cmp ebx, 32
    jb 2b
    mov rsi, r14
    lea rax, [rip+q_cs]
    call rope
    mov rsi, r14
    mov ecx, 128
    call f16_round
3:  pop r15
    pop r14
    pop r13
    pop rbx
    ret

# Per token, through tok_par: with at most 512 complete pools the token attends to every
# cell up to itself (sc_n = 0); else its indexer query is made ready (4 heads, normed,
# rotated at the position, half precision) and sc_n = the pools it sees.
qsa_prep:
    TKPOS r13
    lea r14, [r13+1]
    shr r14, 2                      # complete pools the token sees
    lea rdi, [rbp+O_sel]
    cmp r14, 512
    ja 5f
    xor eax, eax
4:  mov [rdi+rax*4], eax
    inc rax
    cmp rax, r13
    jbe 4b
    mov [rbp+O_nsel], rax
    lea rax, [rip+sc_n]
    mov qword ptr [rax+r12*8], 0
    ret
5:  lea rax, [rip+sc_n]
    mov [rax+r12*8], r14
    mov r15, [rip+qsa_iqn]
    xor ebx, ebx
6:  lea rsi, [rbp+O_iq+rbx*4]
    mov rdx, rsi
    mov ecx, 128
    mov r8, r15
    vmovss xmm0, [rip+f_eps]
    call rms_norm
    lea rsi, [rbp+O_iq+rbx*4]
    lea rax, [rbp+O_rope_cs]
    call rope
    add rbx, 128
    cmp rbx, 512
    jb 6b
    lea rsi, [rbp+O_iq]
    mov ecx, 512
    call f16_round
    ret

# Per token, through tok_par, after the score job: the cells of the 512 best-scoring
# pools and of the unfinished tail into sel, nsel.  The 512th largest score is found on
# the bit patterns (scores are >= 0): one count of all scores by their bits 30..20, then
# the scores of the count's last bucket alone, gathered, by the rest of their bits; the
# pools at or above it are listed in a pass that skips four scores at a time (D56).  With
# 16,000 pools (a context of 64,000 tokens) this ran five times over all scores, on one
# thread for a single token.
.equ QS_BUF, 8192                   # frame: 2048 counters, then the pointer of the gathered scores
qsa_sel:
    lea rax, [rip+sc_n]
    mov r14, [rax+r12*8]
    test r14, r14
    jz 19f
    TKPOS r13
    sub rsp, 8200
    mov rsi, r12
    imul rsi, rsi, (MAX_CTX/4)*4
    mov rax, [rip+q_scores]
    add rsi, rax
    lea rax, [rsi+TMAX*(MAX_CTX/4)*4]
    mov [rsp+QS_BUF], rax           # this token's place for the gathered scores
    mov rdi, rsp
    xor eax, eax
    mov ecx, 2048
    rep stosd
    xor r8d, r8d
1:  mov eax, [rsi+r8*4]
    shr eax, 20
    and eax, 2047
    inc dword ptr [rsp+rax*4]
    inc r8
    cmp r8, r14
    jb 1b
    mov ebx, 512                    # still to take
    mov eax, 2047
2:  mov edx, [rsp+rax*4]
    cmp edx, ebx
    jae 3f
    sub ebx, edx
    dec eax
    jns 2b
    xor eax, eax
3:  mov r15d, eax                   # r15d = the bits fixed so far, r9d = their mask
    shl r15d, 20
    mov r9d, 0x7ff00000
    mov rdi, [rsp+QS_BUF]           # the scores of that bucket
    xor r8d, r8d
    xor r11d, r11d                  # their number
4:  mov edx, [rsi+r8*4]
    mov ecx, edx
    shr ecx, 20
    and ecx, 2047
    cmp ecx, eax
    jne 5f
    mov [rdi+r11*4], edx
    inc r11
5:  inc r8
    cmp r8, r14
    jb 4b
    mov r10d, 12                    # the rest of the bits, a byte a pass: 19..12, 11..4, 7..0
7:  mov rdi, rsp
    xor eax, eax
    mov ecx, 256
    rep stosd
    mov rdi, [rsp+QS_BUF]
    xor r8d, r8d
8:  mov eax, [rdi+r8*4]
    mov edx, eax
    and edx, r9d
    cmp edx, r15d
    jne 9f
    mov ecx, r10d
    shr eax, cl
    movzx eax, al
    inc dword ptr [rsp+rax*4]
9:  inc r8
    cmp r8, r11
    jb 8b
    mov eax, 255
10: mov edx, [rsp+rax*4]
    cmp edx, ebx
    jae 11f
    sub ebx, edx
    dec eax
    jns 10b
    xor eax, eax
11: mov ecx, r10d                   # this byte of the threshold; ebx of its bucket are taken
    shl eax, cl
    or r15d, eax
    mov eax, 255
    shl eax, cl
    or r9d, eax
    test r10d, r10d
    jz 12f
    sub r10d, 8
    jns 7b
    xor r10d, r10d
    jmp 7b
12: lea rdi, [rbp+O_sel]            # r15d = threshold pattern; ebx pools equal to it are taken
    xor ecx, ecx
    xor r8d, r8d                    # cells listed
    lea eax, [r15-1]                # pattern > threshold - 1 (as signed: both are >= -1)
    vmovd xmm1, eax
    vpshufd xmm1, xmm1, 0
13: lea r10, [rcx+4]                # four scores at a time: none at or above the threshold?
    cmp r10, r14
    ja 131f
    vmovdqu xmm0, [rsi+rcx*4]
    vpcmpgtd xmm0, xmm0, xmm1
    vmovmskps eax, xmm0
    test eax, eax
    jnz 14f
    mov rcx, r10
    jmp 13b
131:mov r10, r14                    # the last ones
    cmp rcx, r10
    jae 161f
14: mov eax, [rsi+rcx*4]
    cmp eax, r15d
    jb 16f
    ja 15f
    test ebx, ebx
    jz 16f
    dec ebx
15: lea eax, [rcx*4]
    mov [rdi+r8*4], eax
    inc eax
    mov [rdi+r8*4+4], eax
    inc eax
    mov [rdi+r8*4+8], eax
    inc eax
    mov [rdi+r8*4+12], eax
    add r8, 4
16: inc rcx
    cmp rcx, r10
    jb 14b
    cmp rcx, r14
    jb 13b
161:lea rax, [r14*4]                # the tail: cells of the unfinished pool
17: cmp rax, r13
    ja 18f
    mov [rdi+r8*4], eax
    inc r8
    inc rax
    jmp 17b
18: mov [rbp+O_nsel], r8
    add rsp, 8200
19: ret
.skip PAD_QS, 0xcc                  # keeps the code after it a multiple of 256 bytes from where it was measured

# Row job: score of pools for the indexer queries of the batch (SPEC.md 9.2, step 4):
#   sum over the 4 heads of max(q_head . key, 0), times 1 / sqrt(128),
# for every token whose sc_n is beyond the pool.  The pools of a call (64, 32 KB of keys)
# are gone through once for every SC_G tokens of the batch, whose queries (2 KB each, the
# copies full_attn made) stay in the first-level cache meanwhile; with all tokens for each
# pool, the 256 KB of queries of a prompt batch came from the third-level cache for
# every pool.  The scores of token t are at q_scores + t * (MAX_CTX / 4) * 4.
# rdi = node (pools sc_half node ..), rsi = first, rdx = end.
.equ SC_G, 8
score_job:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov rax, [rip+sc_half]
    imul rdi, rax
    lea r12, [rsi+rdi]              # first pool
    lea r13, [rdx+rdi]              # end
    xor r14d, r14d                  # first token of the group
0:  lea r15, [r14+SC_G]             # its end
    cmp r15, [rip+bt]
    jbe 6f
    mov r15, [rip+bt]
6:  mov rsi, r12
1:  mov rbx, r14                    # token
4:  lea rax, [rip+sc_n]
    cmp rsi, [rax+rbx*8]
    jae 5f
    lea r9, [rip+tk_cx]             # the pool in the pooled keys of the token's sequence
    mov r9, [r9+rbx*8]
    add r9, [rip+cur_co]
    mov r9, [r9+st_p-mcx]
    mov rax, rsi
    shl rax, 9
    add r9, rax
    mov r8, rbx
    shl r8, 11
    mov rax, [rip+q_scores]
    lea r8, [r8+rax+2*TMAX*(MAX_CTX/4)*4]
    mov r10, rbx
    imul r10, r10, (MAX_CTX/4)*4
    add r10, rax
    vxorps ymm0, ymm0, ymm0         # the four heads together, two sums each as before
    vxorps ymm1, ymm1, ymm1         # (one head after the other, the adds of a head waited
    vxorps ymm2, ymm2, ymm2         # for each other: 3 cycles a step, where the multiplier
    vxorps ymm3, ymm3, ymm3         # takes one a product)
    vxorps ymm4, ymm4, ymm4
    vxorps ymm5, ymm5, ymm5
    vxorps ymm6, ymm6, ymm6
    vxorps ymm7, ymm7, ymm7
    xor r11d, r11d
3:  vmovups ymm8, [r9+r11]
    vmovups ymm9, [r9+r11+32]
    vmulps ymm10, ymm8, [r8+r11]
    vaddps ymm0, ymm0, ymm10
    vmulps ymm11, ymm9, [r8+r11+32]
    vaddps ymm1, ymm1, ymm11
    vmulps ymm10, ymm8, [r8+r11+512]
    vaddps ymm2, ymm2, ymm10
    vmulps ymm11, ymm9, [r8+r11+512+32]
    vaddps ymm3, ymm3, ymm11
    vmulps ymm10, ymm8, [r8+r11+1024]
    vaddps ymm4, ymm4, ymm10
    vmulps ymm11, ymm9, [r8+r11+1024+32]
    vaddps ymm5, ymm5, ymm11
    vmulps ymm10, ymm8, [r8+r11+1536]
    vaddps ymm6, ymm6, ymm10
    vmulps ymm11, ymm9, [r8+r11+1536+32]
    vaddps ymm7, ymm7, ymm11
    add r11d, 64
    cmp r11d, 512
    jb 3b
    vaddps ymm0, ymm0, ymm1         # per head: the two sums, the halves, then the pairs
    vaddps ymm2, ymm2, ymm3         # (x0 + x1) + (x2 + x3), which two vhaddps of one head
    vaddps ymm4, ymm4, ymm5         # gave: here the heads share them
    vaddps ymm6, ymm6, ymm7
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vextractf128 xmm3, ymm2, 1
    vaddps xmm2, xmm2, xmm3
    vextractf128 xmm5, ymm4, 1
    vaddps xmm4, xmm4, xmm5
    vextractf128 xmm7, ymm6, 1
    vaddps xmm6, xmm6, xmm7
    vhaddps xmm0, xmm0, xmm2
    vhaddps xmm4, xmm4, xmm6
    vhaddps xmm0, xmm0, xmm4        # the sums of the four heads
    vxorps xmm1, xmm1, xmm1
    vmaxps xmm0, xmm0, xmm1
    vshufps xmm1, xmm0, xmm0, 1     # and their sum in the order of the heads
    vaddss xmm1, xmm0, xmm1
    vshufps xmm2, xmm0, xmm0, 2
    vaddss xmm1, xmm1, xmm2
    vshufps xmm2, xmm0, xmm0, 3
    vaddss xmm1, xmm1, xmm2
    vmulss xmm1, xmm1, [rip+f_rs128]
    vmovss [r10+rsi*4], xmm1
5:  inc rbx
    cmp rbx, r15
    jb 4b
    inc rsi
    cmp rsi, r13
    jb 1b
    mov r14, r15
    cmp r14, [rip+bt]
    jb 0b
    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.skip PAD_SC, 0xcc                  # keeps the code after it a multiple of 256 bytes from where it was measured

# Attention of the tokens of a batch over the cache cells each attends to (sel, nsel), in
# three row jobs (SPEC.md 4, steps 8 and 9).  The 16 heads are two groups of 8 that share
# one K and one V head; the node of a row is that group.  Every value is computed with the
# operations, and in the order, of one head after the other (a score with two sums over
# alternate groups of 8 dimensions, an output as a sum over the cells in order), so the
# split changes no bit.  Reads qf (q and gate per head) and the half-precision K / V
# caches, writes dout; asc holds the scores, then the weights.
#
# Job 1: q . K.  Row = token * ATT_NCH + chunk of ATT_CH cells.  The K of a cell is
# converted to f32 once and multiplied with the q of the 8 heads, four at a time.
# rdi = group, rsi = first row, rdx = end row.
attn_score_job:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 1024+24                # K of a cell as f32, then: row, end, group
    mov [rsp+1024], rsi
    mov [rsp+1032], rdx
    mov [rsp+1040], rdi
1:  mov rax, [rsp+1024]
    xor edx, edx
    mov ecx, ATT_NCH
    div rcx                         # rax = token, rdx = chunk
    mov r14, rax
    imul rax, [rip+ws_size]
    add rax, [rip+ws_base]
    mov r8, rax                     # workspace of the token
    mov rbp, [r8+O_nsel]
    imul rbx, rdx, ATT_CH           # first cell
    cmp rbx, rbp
    jae 8f
    lea r12, [rbx+ATT_CH]
    cmp r12, rbp
    cmova r12, rbp                  # end cell
    lea r10, [r8+O_sel]
    mov r13, [rsp+1040]
    mov r9, r13
    shl r9, 9
    lea r15, [rip+tk_sa]
    add r9, [r15+r14*8]             # K of this group inside cell 0, in the token's sequence
    mov r14, r13
    shl r14, 14
    lea r14, [r8+O_qf+r14]          # q of the first head of the group
    imul r15, r13, 8*SEL_MAX*4
    lea r15, [r8+O_asc+r15]         # scores of that head
    mov rdx, rbx                    # the caches are read from memory, not from a cache of the
9:  mov eax, [r10+rdx*4]            # processor: ask for the whole chunk first, so that the
    shl rax, 10                     # reads overlap instead of following one another
    prefetcht0 [rax+r9]
    prefetcht0 [rax+r9+64]
    prefetcht0 [rax+r9+128]
    prefetcht0 [rax+r9+192]
    prefetcht0 [rax+r9+256]
    prefetcht0 [rax+r9+320]
    prefetcht0 [rax+r9+384]
    prefetcht0 [rax+r9+448]
    inc rdx
    cmp rdx, r12
    jb 9b
2:  mov eax, [r10+rbx*4]
    shl rax, 10
    add rax, r9
    xor ecx, ecx
3:  vcvtph2ps ymm0, xmmword ptr [rax+rcx]
    vmovups [rsp+rcx*2], ymm0
    vcvtph2ps ymm1, xmmword ptr [rax+rcx+16]
    vmovups [rsp+rcx*2+32], ymm1
    add ecx, 32
    cmp ecx, 512
    jb 3b
    mov rdi, r14
    mov rsi, r15
    mov edx, 2
4:
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    vxorps ymm2, ymm2, ymm2
    vxorps ymm3, ymm3, ymm3
    vxorps ymm4, ymm4, ymm4
    vxorps ymm5, ymm5, ymm5
    vxorps ymm6, ymm6, ymm6
    vxorps ymm7, ymm7, ymm7
    xor ecx, ecx
5:  vmovups ymm8, [rsp+rcx]
    vmovups ymm9, [rsp+rcx+32]
    vmulps ymm10, ymm8, [rdi+rcx+0]
    vaddps ymm0, ymm0, ymm10
    vmulps ymm10, ymm9, [rdi+rcx+0+32]
    vaddps ymm1, ymm1, ymm10
    vmulps ymm10, ymm8, [rdi+rcx+2048]
    vaddps ymm2, ymm2, ymm10
    vmulps ymm10, ymm9, [rdi+rcx+2048+32]
    vaddps ymm3, ymm3, ymm10
    vmulps ymm10, ymm8, [rdi+rcx+4096]
    vaddps ymm4, ymm4, ymm10
    vmulps ymm10, ymm9, [rdi+rcx+4096+32]
    vaddps ymm5, ymm5, ymm10
    vmulps ymm10, ymm8, [rdi+rcx+6144]
    vaddps ymm6, ymm6, ymm10
    vmulps ymm10, ymm9, [rdi+rcx+6144+32]
    vaddps ymm7, ymm7, ymm10
    add ecx, 64
    cmp ecx, 1024
    jb 5b
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm8, ymm0, 1
    vaddps xmm0, xmm0, xmm8
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmulss xmm0, xmm0, [rip+f_kq]
    vmovss [rsi+rbx*4+0*SEL_MAX*4], xmm0
    vaddps ymm2, ymm2, ymm3
    vextractf128 xmm8, ymm2, 1
    vaddps xmm2, xmm2, xmm8
    vhaddps xmm2, xmm2, xmm2
    vhaddps xmm2, xmm2, xmm2
    vmulss xmm2, xmm2, [rip+f_kq]
    vmovss [rsi+rbx*4+1*SEL_MAX*4], xmm2
    vaddps ymm4, ymm4, ymm5
    vextractf128 xmm8, ymm4, 1
    vaddps xmm4, xmm4, xmm8
    vhaddps xmm4, xmm4, xmm4
    vhaddps xmm4, xmm4, xmm4
    vmulss xmm4, xmm4, [rip+f_kq]
    vmovss [rsi+rbx*4+2*SEL_MAX*4], xmm4
    vaddps ymm6, ymm6, ymm7
    vextractf128 xmm8, ymm6, 1
    vaddps xmm6, xmm6, xmm8
    vhaddps xmm6, xmm6, xmm6
    vhaddps xmm6, xmm6, xmm6
    vmulss xmm6, xmm6, [rip+f_kq]
    vmovss [rsi+rbx*4+3*SEL_MAX*4], xmm6
    add rdi, 4*2048
    add rsi, 4*SEL_MAX*4
    dec edx
    jnz 4b
    inc rbx
    cmp rbx, r12
    jb 2b
8:  mov rax, [rsp+1024]
    inc rax
    mov [rsp+1024], rax
    cmp rax, [rsp+1032]
    jb 1b
    vzeroupper
    add rsp, 1024+24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# Job 2: the scores of a head become its weights.  Row = token * 8 + head inside the group.
# rdi = group, rsi = first row, rdx = end row.
attn_soft_job:
    push rbx
    push r12
    push r13
    mov rbx, rsi
    mov r12, rdx
    mov r13, rdi
1:  mov rax, rbx
    shr rax, 3
    imul rax, [rip+ws_size]
    add rax, [rip+ws_base]
    mov rcx, [rax+O_nsel]
    mov edx, ebx
    and edx, 7
    lea rdx, [rdx+r13*8]            # head
    imul rdx, rdx, SEL_MAX*4
    lea rsi, [rax+O_asc+rdx]
    mov rdx, rsi
    call softmax
    inc rbx
    cmp rbx, r12
    jb 1b
    vzeroupper
    pop r13
    pop r12
    pop rbx
    ret

# Job 3: weighted sum of V and the output gate.  Row = token * 8 + slice of 32 of the 256
# dimensions; the 8 heads of the group one after the other, each over the cells in order.
# The slices are converted to f32 once, VC cells at a time, and the 8 heads take their
# sums over those cells from there, two heads at a time: what binds such a sum on this
# processor is the 32 bytes a cycle it loads, and the two heads share the loads of the
# values.  (Converted inside the sum, once for each head: 9.2 cycles a cell and head;
# this way 4.5.)
# rdi = group, rsi = first row, rdx = end row.
.equ VC, 64                         # cells converted at a time (8 KB as f32)
.equ VF_CV, SEL_MAX*64              # in the frame: the slice of every cell (f16), the f32
.equ VF_ACC, VF_CV+VC*128           # of VC cells, the 4 sums of each of the 8 heads,
.equ VF_L, VF_ACC+1024              # then: row, end, group, the stack pointer
attn_v_job:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rax, rsp
    sub rsp, VF_L+32
    and rsp, -64
    mov [rsp+VF_L+24], rax
    mov [rsp+VF_L], rsi
    mov [rsp+VF_L+8], rdx
    mov [rsp+VF_L+16], rdi
1:  mov rax, [rsp+VF_L]
    mov r12, rax
    and r12d, 7
    shl r12, 7                      # byte offset of the slice in the 256 f32 of a head
    shr rax, 3
    mov r11, rax                    # the token
    imul rax, [rip+ws_size]
    add rax, [rip+ws_base]
    mov r8, rax                     # workspace of the token
    mov rbp, [r8+O_nsel]
    lea r10, [r8+O_sel]
    mov r13, [rsp+VF_L+16]
    mov r9, r13
    shl r9, 9
    lea rax, [rip+tk_sb]
    add r9, [rax+r11*8]
    mov rax, r12
    shr rax, 1
    add r9, rax                     # the slice of V of this group inside cell 0 (f16)
    imul r11, r13, 8*SEL_MAX*4
    lea r11, [r8+O_asc+r11]         # weights of the first head of the group
    mov r14, r13
    shl r14, 14
    lea r14, [r8+O_qf+r14+1024]
    add r14, r12                    # its gate, this slice
    mov r15, r13
    shl r15, 13
    lea r15, [r8+O_dout+r15]
    add r15, r12                    # its output, this slice
    xor ebx, ebx                    # Gather the slice of every cell first.  In the cache
    mov rdx, rsp                    # the slices lie 1024 bytes apart, which is 32 of the 512
9:  mov eax, [r10+rbx*4]            # sets of the second-level cache: read in place, the 8
    shl rax, 10                     # passes below would fetch every cell 8 times.
    vmovups ymm0, [rax+r9]
    vmovups ymm1, [rax+r9+32]
    vmovaps [rdx], ymm0
    vmovaps [rdx+32], ymm1
    add rdx, 64
    inc rbx
    cmp rbx, rbp
    jb 9b
    vxorps ymm0, ymm0, ymm0
    xor eax, eax
7:  vmovaps [rsp+VF_ACC+rax], ymm0
    add eax, 32
    cmp eax, 1024
    jb 7b
    xor r9d, r9d                    # first cell of the chunk
6:  lea r10, [r9+VC]
    cmp r10, rbp
    cmova r10, rbp                  # its end
    mov rax, r9
    shl rax, 6
    add rax, rsp
    lea rdx, [rsp+VF_CV]
    mov rcx, r9
5:  vcvtph2ps ymm0, xmmword ptr [rax]
    vcvtph2ps ymm1, xmmword ptr [rax+16]
    vcvtph2ps ymm2, xmmword ptr [rax+32]
    vcvtph2ps ymm3, xmmword ptr [rax+48]
    vmovaps [rdx], ymm0
    vmovaps [rdx+32], ymm1
    vmovaps [rdx+64], ymm2
    vmovaps [rdx+96], ymm3
    add rax, 64
    add rdx, 128
    inc rcx
    cmp rcx, r10
    jb 5b
    mov rsi, r11                    # weights of the first head of a pair
    lea rdi, [rsp+VF_ACC]           # its sums
    mov r8d, 4
4:  vmovaps ymm8, [rdi]
    vmovaps ymm9, [rdi+32]
    vmovaps ymm10, [rdi+64]
    vmovaps ymm11, [rdi+96]
    vmovaps ymm12, [rdi+128]
    vmovaps ymm13, [rdi+160]
    vmovaps ymm14, [rdi+192]
    vmovaps ymm15, [rdi+224]
    lea rax, [rsp+VF_CV]
    mov rbx, r9
3:  vbroadcastss ymm4, dword ptr [rsi+rbx*4]
    vbroadcastss ymm5, dword ptr [rsi+rbx*4+SEL_MAX*4]
    vmovaps ymm0, [rax]
    vmovaps ymm1, [rax+32]
    vmovaps ymm2, [rax+64]
    vmovaps ymm3, [rax+96]
    vmulps ymm6, ymm0, ymm4
    vaddps ymm8, ymm8, ymm6
    vmulps ymm7, ymm1, ymm4
    vaddps ymm9, ymm9, ymm7
    vmulps ymm6, ymm2, ymm4
    vaddps ymm10, ymm10, ymm6
    vmulps ymm7, ymm3, ymm4
    vaddps ymm11, ymm11, ymm7
    vmulps ymm6, ymm0, ymm5
    vaddps ymm12, ymm12, ymm6
    vmulps ymm7, ymm1, ymm5
    vaddps ymm13, ymm13, ymm7
    vmulps ymm6, ymm2, ymm5
    vaddps ymm14, ymm14, ymm6
    vmulps ymm7, ymm3, ymm5
    vaddps ymm15, ymm15, ymm7
    add rax, 128
    inc rbx
    cmp rbx, r10
    jb 3b
    vmovaps [rdi], ymm8
    vmovaps [rdi+32], ymm9
    vmovaps [rdi+64], ymm10
    vmovaps [rdi+96], ymm11
    vmovaps [rdi+128], ymm12
    vmovaps [rdi+160], ymm13
    vmovaps [rdi+192], ymm14
    vmovaps [rdi+224], ymm15
    add rsi, 2*SEL_MAX*4
    add rdi, 256
    dec r8d
    jnz 4b
    mov r9, r10
    cmp r9, rbp
    jb 6b
    lea r12, [rsp+VF_ACC]
    mov r13d, 8
2:  vmovups ymm0, [r14+0]
    vxorps ymm0, ymm0, [rip+v_sign]
    call vexp8
    vaddps ymm0, ymm0, [rip+v_one]
    vmovaps ymm4, [r12]
    vdivps ymm0, ymm4, ymm0
    vmovups [r15+0], ymm0
    vmovups ymm0, [r14+32]
    vxorps ymm0, ymm0, [rip+v_sign]
    call vexp8
    vaddps ymm0, ymm0, [rip+v_one]
    vmovaps ymm4, [r12+32]
    vdivps ymm0, ymm4, ymm0
    vmovups [r15+32], ymm0
    vmovups ymm0, [r14+64]
    vxorps ymm0, ymm0, [rip+v_sign]
    call vexp8
    vaddps ymm0, ymm0, [rip+v_one]
    vmovaps ymm4, [r12+64]
    vdivps ymm0, ymm4, ymm0
    vmovups [r15+64], ymm0
    vmovups ymm0, [r14+96]
    vxorps ymm0, ymm0, [rip+v_sign]
    call vexp8
    vaddps ymm0, ymm0, [rip+v_one]
    vmovaps ymm4, [r12+96]
    vdivps ymm0, ymm4, ymm0
    vmovups [r15+96], ymm0
    add r12, 128
    add r14, 2048
    add r15, 1024
    dec r13d
    jnz 2b
    mov rax, [rsp+VF_L]
    inc rax
    mov [rsp+VF_L], rax
    cmp rax, [rsp+VF_L+8]
    jb 1b
    vzeroupper
    mov rsp, [rsp+VF_L+24]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.skip PAD_V, 0xcc                   # keeps the code after it a multiple of 256 bytes from where it was measured

# PLE table lookup (SPEC.md 7.1, 7.2) for the token of the current TLOOP step: the n-gram
# hash of the token and its two predecessors selects 16 rows of per_layer_token_embd
# -> ple_emb.  Uses rbp = workspace, r12 = index in the batch.
# Clobbers all caller-saved registers.
ple_gather:
    push rbx
    push r13
    push r14
    push r15
    mov rax, [rip+bt_tok]
    mov edi, [rax+r12*4]            # this token
    lea rcx, [rip+tk_cx]            # predecessors: from the sequence's tokens in the batch,
    mov rcx, [rcx+r12*8]            # else its committed ones
    mov r8, [rcx+prev1-mcx]
    mov r9, [rcx+prev2-mcx]
    lea rcx, [rip+tk_s0]
    mov rdx, r12
    sub rdx, [rcx+r12*8]
    jz 1f
    mov r9, r8
    mov r8d, [rax+r12*4-4]
    cmp rdx, 2
    jb 1f
    mov r9d, [rax+r12*4-8]
1:  cmp r8, 0                       # the EOS / sequence-start cut
    jl 2f
    cmp r8, PLE_EOS
    jne 3f
2:  mov r8, PLE_EOS
    mov r9, PLE_EOS
3:  cmp r9, 0
    jge 4f
    mov r9, PLE_EOS
4:  imul rdi, [rip+ple_mul]
    imul r8, [rip+ple_mul+8]
    imul r9, [rip+ple_mul+16]
    xor rdi, r8
    mov r13, rdi                    # bigram hash
    xor rdi, r9
    mov r15, rdi                    # trigram hash
    mov r14, [rip+g_tab+40]
    xor ebx, ebx
    cmp qword ptr [rip+tab_mem], 0  # (a private copy of the table, -P, needs none of this)
    jne 5f                          # the table is 10 GB of the mapped file and mostly not
50: mov rax, r13                    # in the page cache: ask for the pages of all 16 rows
    cmp ebx, 8                      # first (madvise WILLNEED), so that they are read side
    cmovae rax, r15                 # by side and not one after the other (D54)
    xor edx, edx
    lea rcx, [rip+ple_voc]
    div qword ptr [rcx+rbx*8]
    lea rcx, [rip+ple_off]
    add rdx, [rcx+rbx*8]
    push rdx
    mov edi, [r14+T_TYPE]
    mov rsi, [r14+T_DIMS]
    call type_row_bytes
    pop rdx
    imul rdx, rax
    mov rdi, [r14+T_DATA]
    add rdi, rdx
    lea rsi, [rdi+rax+4095]
    and rdi, -4096
    and rsi, -4096
    sub rsi, rdi
    mov edx, 3                      # MADV_WILLNEED
    mov eax, 28                     # madvise
    syscall
    inc ebx
    cmp ebx, 16
    jb 50b
    xor ebx, ebx
5:  mov rax, r13
    cmp ebx, 8
    cmovae rax, r15
    xor edx, edx
    lea rcx, [rip+ple_voc]
    div qword ptr [rcx+rbx*8]
    lea rcx, [rip+ple_off]
    add rdx, [rcx+rbx*8]            # row
    push rdx
    mov edi, [r14+T_TYPE]
    mov rsi, [r14+T_DIMS]
    call type_row_bytes
    pop rdx
    push rdx
    imul rdx, rax
    mov rsi, [r14+T_DATA]
    add rsi, rdx
    mov edi, [r14+T_TYPE]
    mov rdx, rbx
    shl rdx, 9
    lea rdx, [rbp+O_ple_emb+rdx]
    mov ecx, 128
    call dequant
    pop rsi
    mov rdi, r14
    mov rdx, rbx
    shl rdx, 9
    lea rdx, [rbp+O_ple_emb+rdx]
    call lora_lookup
    inc ebx
    cmp ebx, 16
    jb 5b
    DUMPW d_ple_embd, ple_emb, D
    pop r15
    pop r14
    pop r13
    pop rbx
    ret

# Through tok_par (rbp = workspace, r12 = index): the embedding row of the token into the
# four streams and its 16 rows of the n-gram table.  May clobber every register.
embed_tok:
    mov rax, [rip+bt_tok]
    mov r13d, [rax+r12*4]
    cmp r13, [rip+n_vocab]
    jae .Ltok
    mov rbx, [rip+g_tab]            # embedding row -> stream 0, then copied to the others
    mov edi, [rbx+T_TYPE]
    mov rsi, [rbx+T_DIMS]
    call type_row_bytes
    imul rax, r13
    mov rsi, [rbx+T_DATA]
    add rsi, rax
    mov edi, [rbx+T_TYPE]
    lea rdx, [rbp+O_R]
    mov ecx, D
    call dequant
    mov rdi, rbx
    mov rsi, r13
    lea rdx, [rbp+O_R]
    call lora_lookup
    DUMPW d_embd, R, D
    lea rsi, [rbp+O_R]
    lea rdi, [rbp+O_R+D*4]
    mov ecx, 3*D
    rep movsd
    call ple_gather
    ret
.skip PAD_PLE, 0xcc                 # keeps the code after it a multiple of 128 bytes from where it was measured

# PLE injection into the residual, block 1 only (SPEC.md 7.3).  The history of a state set
# is 9 columns of HCD values, the oldest first: the normed gated values of the 9 positions
# before it.  The work per token runs through tok_par in two parts: ple_a needs nothing of
# other tokens; ple_b reads the columns of the positions 9, 6 and 3 before its own, from
# the committed history or from the workspace of an earlier token of the batch (all of
# ple_a is done by then), and writes the history of its own state set.
# Clobbers all caller-saved registers.
ple_inject:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    LT rdi, X_PK
    mov esi, O_ple_emb
    mov edx, O_pkey
    xor ecx, ecx
    call prod_dense
    LT rdi, X_PV
    mov esi, O_ple_emb
    mov edx, O_pval
    xor ecx, ecx
    call prod_dense
    LT rdi, X_PCONV                 # dilated causal conv: taps at t-9, t-6, t-3, t
    lea rdx, [rip+cvw]
    call tensor_f32
    LT rdi, X_PNK                   # the three norm weight vectors
    lea rdx, [rip+ple_gk]
    call tensor_f32
    LT rdi, X_PNQ
    lea rdx, [rip+ple_gq]
    call tensor_f32
    LT rdi, X_PNC
    lea rdx, [rip+gam]
    call tensor_f32
    lea rdi, [rip+ple_a]
    call tok_par
    lea rdi, [rip+ple_b]
    call tok_par
    mov rax, [rip+bt]               # a batch that keeps only its last version: its history
    cmp qword ptr [rip+bt_big], 0   # is the last 9 tokens' columns (ple_b wrote none)
    je 2f
    lea rcx, [rip+tk_wr]
    mov rdi, [rcx+rax*8-8]
    add rdi, O_RING
    sub rax, 9
    imul rax, rax, WS_SIZE
    add rax, [rip+ws_base]
    mov edx, 9
1:  lea rsi, [rax+O_nv]
    mov ecx, HCD
    rep movsd
    add rax, WS_SIZE
    dec edx
    jnz 1b
2:  pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# First part for one token (rbp = workspace, r12 = index): normed key and query, the gate
# per stream, the gated value and its norm.  Touches only the token's workspace.
ple_a:
    xor ebx, ebx
1:  lea rsi, [rbp+O_pkey+rbx*4]
    mov rdx, rsi
    lea rax, [rip+ple_gk]
    lea r8, [rax+rbx*4]
    mov ecx, D
    vmovss xmm0, [rip+f_eps]
    call rms_norm
    add rbx, D
    cmp rbx, HCD
    jb 1b
    xor ebx, ebx
2:  lea rsi, [rbp+O_R+rbx*4]
    lea rdx, [rbp+O_pq+rbx*4]
    lea rax, [rip+ple_gq]
    lea r8, [rax+rbx*4]
    mov ecx, D
    vmovss xmm0, [rip+f_eps]
    call rms_norm
    add rbx, D
    cmp rbx, HCD
    jb 2b
    xor ebx, ebx                    # per stream: scalar gate, gated value
3:  lea rsi, [rbp+O_pkey+rbx*4]
    lea rdx, [rbp+O_pq+rbx*4]
    mov ecx, D
    call dot_f32
    vmulss xmm0, xmm0, [rip+f_rs2048]
    vxorps xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    je 5f                           # sgn(0) = 0
    vandps xmm2, xmm0, [rip+f_abs]
    vmaxss xmm2, xmm2, [rip+f_eps]
    vsqrtss xmm2, xmm2, xmm2
    vucomiss xmm0, xmm1
    vmovaps xmm0, xmm2
    ja 5f
    vsubss xmm0, xmm1, xmm2
5:  call sigmoidf
    lea rdx, [rbp+O_gv+rbx*4]
    xor ecx, ecx
6:  vmulss xmm1, xmm0, [rbp+O_pval+rcx*4]
    vmovss [rdx+rcx*4], xmm1
    inc ecx
    cmp ecx, D
    jb 6b
    add rbx, D
    cmp rbx, HCD
    jb 3b
    DUMPW d_ple_gv, gv, HCD
    xor ebx, ebx
7:  lea rsi, [rbp+O_gv+rbx*4]
    lea rdx, [rbp+O_nv+rbx*4]
    lea rax, [rip+gam]
    lea r8, [rax+rbx*4]
    mov ecx, D
    vmovss xmm0, [rip+f_eps]
    call rms_norm
    add rbx, D
    cmp rbx, HCD
    jb 7b
    ret

# The column of the position rax before the token r12 (rax = 1 .. 9) -> rax.  Clobbers rcx.
ple_col:
    push rdx
    lea rdx, [rip+tk_s0]
    mov rdx, [rdx+r12*8]            # the first token of the sequence in the batch
    mov rcx, r12
    sub rcx, rax
    cmp rcx, rdx
    jl 1f
    imul rcx, rcx, WS_SIZE          # a token of the batch: its normed gated value
    add rcx, [rip+ws_base]
    lea rax, [rcx+O_nv]
    pop rdx
    ret
1:  sub rcx, rdx                    # before them: column 9 - rax + (r12 - first) of the
    add rcx, 9                      # committed history of the sequence
    imul rcx, rcx, HCD*4
    lea rax, [rip+tk_rd]
    mov rax, [rax+rdx*8]
    lea rax, [rax+rcx+O_RING]
    pop rdx
    ret

# Second part for one token: the conv over the history, the history of the token's state
# set (a batch of more than N_SETS - 1 tokens keeps none but the last, ple_inject), silu,
# and the sum into the residual.
ple_b:
    mov eax, 9
    call ple_col
    mov r9, rax
    mov eax, 6
    call ple_col
    mov r10, rax
    mov eax, 3
    call ple_col
    mov r11, rax
    lea r8, [rip+cvw]
    xor ecx, ecx
8:  vmovss xmm0, [r8]
    vmulss xmm0, xmm0, [r9+rcx*4]
    vmovss xmm1, [r8+4]
    vmulss xmm1, xmm1, [r10+rcx*4]
    vaddss xmm0, xmm0, xmm1
    vmovss xmm1, [r8+8]
    vmulss xmm1, xmm1, [r11+rcx*4]
    vaddss xmm0, xmm0, xmm1
    vmovss xmm1, [r8+12]
    vmulss xmm1, xmm1, [rbp+O_nv+rcx*4]
    vaddss xmm0, xmm0, xmm1
    vmovss [rbp+O_cv+rcx*4], xmm0
    add r8, 16
    inc rcx
    cmp rcx, HCD
    jb 8b
    cmp qword ptr [rip+bt_big], 0
    jne 2f
    lea rcx, [rip+tk_wr]            # the history of the set this token writes: the columns
    mov rdi, [rcx+r12*8]            # of the 8 positions before it, then its own
    add rdi, O_RING
    mov ebx, 9
1:  mov rax, rbx
    dec rax
    jz 11f
    call ple_col
    mov rsi, rax
    jmp 12f
11: lea rsi, [rbp+O_nv]
12: mov ecx, HCD
    rep movsd
    dec ebx
    jnz 1b
2:  lea rsi, [rbp+O_cv]
    mov ecx, HCD
    call vec_silu
    DUMPW d_ple_conv, cv, HCD
    xor ecx, ecx
9:  vmovups ymm0, [rbp+O_gv+rcx]
    vaddps ymm0, ymm0, [rbp+O_cv+rcx]
    vaddps ymm0, ymm0, [rbp+O_R+rcx]
    vmovups [rbp+O_R+rcx], ymm0
    add ecx, 32
    cmp ecx, HCD*4
    jb 9b
    ret

# Make block r13 (0 .. 40) the current one: its tensors and its state.
# Clobbers rax, rcx.
set_block:
    mov [rip+cur_il], r13
    mov qword ptr [rip+cur_sub], 0
    mov rax, r13
    shl rax, LT_SHIFT
    lea rcx, [rip+ltab]
    add rax, rcx
    mov [rip+cur_lt], rax
    lea rax, [r13*8]
    mov [rip+cur_co], rax
    lea rcx, [rip+st_a]
    mov rax, [rcx+r13*8]
    mov [rip+cur_sa], rax
    lea rcx, [rip+st_b]
    mov rax, [rcx+r13*8]
    mov [rip+cur_sb], rax
    lea rcx, [rip+st_r]
    mov rax, [rcx+r13*8]
    mov [rip+cur_sr], rax
    lea rcx, [rip+st_p]
    mov rax, [rcx+r13*8]
    mov [rip+cur_sp], rax
    mov rax, r13
    shr rax, 2
    neg rax
    add rax, r13
    mov [rip+cur_lidx], rax
    ret

# ---- MTP draft block (SPEC.md 12): block 40 predicts the token after the next one from
# the hidden state of a position and the token that follows it.  Its attention cache holds
# the pair (h of position p - 1, token p) at every position p; mtp_h[0] is the hidden
# state of the last committed position, mtp_h[t + 1] that of token t of the last batch.

# Work per token of mtp_input (through tok_par: rbp = workspace, r12 = index).
# The embedding of the token, normed; the hidden state, one norm over all 8192 values;
# per stream [e ; h_s] in exs.
mtp_in_a:
    mov rax, [rip+bt_tok]
    mov r13d, [rax+r12*4]
    mov rbx, [rip+g_tab]
    mov edi, [rbx+T_TYPE]
    mov rsi, [rbx+T_DIMS]
    call type_row_bytes
    imul rax, r13
    mov rsi, [rbx+T_DATA]
    add rsi, rax
    mov edi, [rbx+T_TYPE]
    lea rdx, [rbp+O_ex]
    mov ecx, D
    call dequant
    mov rdi, rbx
    mov rsi, r13
    lea rdx, [rbp+O_ex]
    call lora_lookup
    mov r8, [rip+mtp_ge]
    lea rsi, [rbp+O_ex]
    mov rdx, rsi
    mov ecx, D
    vmovss xmm0, [rip+f_eps]
    call rms_norm
    mov r8, [rip+mtp_gh]
    mov rsi, r12
    shl rsi, 15
    mov rax, [rip+mtp_h]
    add rsi, rax
    lea rdx, [rbp+O_xn]
    mov ecx, HCD
    vmovss xmm0, [rip+f_eps]
    call rms_norm
    xor ebx, ebx
1:  mov rax, rbx
    shl rax, 14
    lea rdi, [rbp+O_exs+rax]
    lea rsi, [rbp+O_ex]
    mov ecx, D
    rep movsd
    mov rax, rbx
    shl rax, 13
    lea rsi, [rbp+O_xn+rax]
    mov ecx, D
    rep movsd
    inc ebx
    cmp ebx, 4
    jb 1b
    ret
# The four activations of the token for the product of mtp_input.
mtp_in_b:
    xor ebx, ebx
2:  mov rax, rbx
    shl rax, 14
    lea rsi, [rbp+O_exs+rax]
    lea rdi, [rbx+r12*4]
    call mv_act
    inc ebx
    cmp ebx, 4
    jb 2b
    ret
# The hidden state of the token to its place in mtp_h (mtp_fill).
mtp_keep:
    lea rsi, [rbp+O_R]
    lea rdi, [r12+1]
    shl rdi, 15
    mov rax, [rip+mtp_h]
    add rdi, rax
    mov ecx, HCD
    rep movsd
    ret

# Input of the MTP block for every token of the batch: R[:, s] = eh_proj [enorm(e); hnorm(h)_s].
# Token t uses mtp_h[t].  Clobbers all caller-saved registers.
mtp_input:
    push rbx
    push rbp
    push r12
    push r13
    LT rdi, X_NEN                   # the two norm weight vectors
    lea rdx, [rip+gam]
    call tensor_ptr
    mov [rip+mtp_ge], rax
    LT rdi, X_NHN
    lea rdx, [rip+ple_gk]
    call tensor_ptr
    mov [rip+mtp_gh], rax
    lea rdi, [rip+mtp_in_a]
    call tok_par
    PROF_ON P_MATVEC
    LT rdi, X_NEH
    call mv_begin
    lea rdi, [rip+mtp_in_b]
    call tok_par
    LT rdi, X_NEH
    xor esi, esi
    mov rdx, [rdi+T_DIMS+8]
    call mv_seg
    TLOOP
    xor ebx, ebx
3:  mov rax, rbx
    shl rax, 13
    lea rsi, [rbp+O_R+rax]
    lea rdi, [rbx+r12*4]
    call mv_pair
    inc ebx
    cmp ebx, 4
    jb 3b
    TNEXT
    call mv_run
    PROF_OFF P_MATVEC
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# After fwd_batch and before fwd_commit: keep the hidden states of the batch and write the
# entries of its tokens into the attention cache of the MTP block.  The logits of the
# batch stay valid; the other workspace vectors are overwritten.
# Clobbers all caller-saved registers.
mtp_fill:
    push rbx
    push rbp
    push r12
    push r13
    call lay_solo
    PROF_ON P_PLE
    lea rdi, [rip+mtp_keep]
    call tok_par
    mov r13d, 40
    call set_block
    call mtp_input
    LT rdi, X_HAN
    LT rsi, X_HAD
    LT rdx, X_HAU
    call hc_mix
    mov qword ptr [rip+at_fill], 1  # the caches of the block are what this is for: its
    call full_attn                  # attention itself is computed when a draft is made
    mov qword ptr [rip+at_fill], 0
    PROF_OFF P_PLE
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.skip PAD_FILL2, 0xcc               # keeps the code after it a multiple of 256 bytes from where it was measured

# The first rdi tokens of the last batch were committed: their last hidden state is the
# one the next token pairs with.  Clobbers rcx, rsi, rdi.
mtp_commit:
    shl rdi, 15
    mov rsi, [rip+mtp_h]
    add rsi, rdi
    mov rdi, [rip+mtp_h]
    mov ecx, HCD
    rep movsd
    ret

# Draft step rsi (0, 1, ..): the most likely token after the token rdi.  Step 0: rdi is the
# token about to be placed at the next position (n_past), paired with the hidden state of
# the last committed position.  Step k > 0: rdi is the draft of step k - 1, at position
# n_past + k, paired with the MTP block's own output of that step.  Uses workspace 0 (its
# logits are overwritten).  Call mtp_draft_end after the last step.
# Returns eax = the draft, xmm0 = its probability among the tokens the draft head covers.
# Clobbers all caller-saved registers.
mtp_draft:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov r14, rsi
    mov [rip+mtp_tok], edi
    test r14, r14
    jz 3f
    cmp r14, 1
    jne 4f
    mov rsi, [rip+mtp_h]            # keep the true hidden state while the chain runs
    mov rdi, [rip+mtp_hs]
    mov ecx, HCD
    rep movsd
4:  mov rsi, [rip+ws_base]          # the block's output of the previous step
    add rsi, O_R
    mov rdi, [rip+mtp_h]
    mov ecx, HCD
    rep movsd
    add [rip+n_past], r14
    mov edi, [rip+mtp_tok]
3:  mov [rip+mtp_tok], edi
    lea rax, [rip+mtp_tok]
    mov [rip+bt_tok], rax
    mov qword ptr [rip+bt], 1
    call lay_solo
    PROF_ON P_PLE
    mov r13d, 40
    call set_block
    call mtp_input
    LT rdi, X_HAN
    LT rsi, X_HAD
    LT rdx, X_HAU
    call hc_mix
    call full_attn
    call hc_combine
    mov qword ptr [rip+cur_sub], 1
    LT rdi, X_HFN
    LT rsi, X_HFD
    LT rdx, X_HFU
    call hc_mix
    call ffn
    call hc_combine
    LT rdi, X_NHCN
    LT rsi, X_NHCD
    LT rdx, X_NHCU
    call hc_mix
    PROF_ON P_MATVEC                # draft head: mtp_rows tokens of the vocabulary only
    call s1_head                    # (first stage) the product, the best row and its probability
    .byte 0xe9                      # jmp .Ls1_done
    .long .Ls1_done - . - 4
    .byte 0x66, 0x90
    mov rsi, [rip+ws_base]
    add rsi, O_xm
    xor edi, edi
    call mv_act
    mov rdi, [rip+mtp_tens]
    xor esi, esi
    mov rdx, [rip+mtp_rows]
    call mv_seg
    xor edi, edi
    mov rsi, [rip+ws_base]
    add rsi, O_logits
    call mv_pair
    call mv_run
    PROF_OFF P_MATVEC
    mov rsi, [rip+ws_base]
    add rsi, O_logits
    mov rcx, [rip+mtp_rows]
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
    mov rax, [rip+mtp_ids]          # row -> token id
    mov ebx, [rax+rdx*4]
    vshufps xmm6, xmm0, xmm0, 0     # probability: 1 / sum exp(l - max)
    vinsertf128 ymm6, ymm6, xmm6, 1
    vxorps ymm5, ymm5, ymm5
    xor eax, eax
5:  vmovups ymm0, [rsi+rax*4]
    vsubps ymm0, ymm0, ymm6
    call vexp8
    vaddps ymm5, ymm5, ymm0
    add rax, 8
    cmp rax, rcx
    jb 5b
    vextractf128 xmm0, ymm5, 1
    vaddps xmm5, xmm5, xmm0
    vhaddps xmm5, xmm5, xmm5
    vhaddps xmm5, xmm5, xmm5
    vmovss xmm0, [rip+f_one]
    vdivss xmm0, xmm0, xmm5
    vmovss [rip+mtp_p], xmm0
.Ls1_done:
    vzeroupper
    sub [rip+n_past], r14
    PROF_OFF P_PLE
    mov rax, rbx
    vmovss xmm0, [rip+mtp_p]
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# After the last draft step of a round: put back the hidden state a chain replaced.
# rdi = number of steps that ran.  Clobbers rcx, rsi, rdi.
mtp_draft_end:
    cmp rdi, 2
    jb 1f
    mov rsi, [rip+mtp_hs]
    mov rdi, [rip+mtp_h]
    mov ecx, HCD
    rep movsd
1:  ret

# Run a batch of tokens at positions n_past .. n_past + count - 1 through the trunk.
# Leaves logits (head_last 0: all, 1: last, 2: none) in the token's
# workspace (ws_base + t * WS_SIZE + O_logits) and
# the state after token t in state set t + 1; nothing is committed (see fwd_commit).
# rdi = token ids (u32), rsi = count (1 .. TMAX).  Clobbers all caller-saved registers.
fwd_batch:
    push rbx
    push rbp
    push r12
    push r13
    test rsi, rsi
    jz .Lbatch
    cmp rsi, TMAX
    ja .Lbatch
    mov [rip+bt_tok], rdi
    mov [rip+bt], rsi
    mov rax, [rip+ws0]
    mov [rip+ws_base], rax
    call lay_solo
.Lfb_run:
    mov qword ptr [rip+djf_pend], 0 # (delta_fix: set by lin_attn for this pass)
    mov qword ptr [rip+mv_jobno], 0 # the products are numbered from here (blas.s, mv_run)
    PROF_ON P_TOTAL
    SEC 6
    mov qword ptr [rip+cur_il], -1
    mov qword ptr [rip+cur_sub], 0
    lea rdi, [rip+embed_tok]        # per token, on the threads: the rows come from the file
    call tok_par
    jmp 1f
    .skip PAD_EMB, 0xcc             # keeps the code after it where it was measured
1:
    xor r13d, r13d
1:  call set_block
    cmp r13, 1
    jne 2f
    PROF_ON P_PLE
    SEC P_PLE
    call ple_inject
    PROF_OFF P_PLE
    SEC 6
2:  PROF_ON P_HC
    SEC P_HC
    LT rdi, X_HAN
    LT rsi, X_HAD
    LT rdx, X_HAU
    call hc_mix
    PROF_OFF P_HC
    SEC 6
    mov eax, r13d
    and eax, 3
    cmp eax, 3
    je 3f
    PROF_ON P_LIN
    SEC P_LIN
    call lin_attn
    PROF_OFF P_LIN
    SEC 6
    jmp 4f
3:  PROF_ON P_ATT
    SEC P_ATT
    call full_attn
    PROF_OFF P_ATT
    SEC 6
4:  call hc_combine
    mov qword ptr [rip+cur_sub], 1
    PROF_ON P_HC
    SEC P_HC
    LT rdi, X_HFN
    LT rsi, X_HFD
    LT rdx, X_HFU
    call hc_mix
    PROF_OFF P_HC
    SEC 6
    PROF_ON P_FFN
    SEC P_FFN
    call ffn
    PROF_OFF P_FFN
    SEC 6
    call hc_combine
    inc r13
    cmp r13, N_LAYER
    jb 1b
    PROF_ON P_HEAD
    SEC P_HEAD
    mov qword ptr [rip+cur_il], N_LAYER     # head
    mov qword ptr [rip+cur_sub], 0
    cmp qword ptr [rip+head_last], 0
    je 5f
    cmp qword ptr [rip+head_last], 2
    je 6f                           # MTP consumes hidden states, not the main logits
    mov rax, [rip+bt]               # logits only for the last token: a batch of one
    mov [rip+bt_save], rax
    dec rax
    imul rax, rax, WS_SIZE
    add [rip+ws_base], rax
    mov [rip+ws_shift], rax
    mov qword ptr [rip+bt], 1
5:
    mov rdi, [rip+g_tab+16]
    mov rsi, [rip+g_tab+24]
    mov rdx, [rip+g_tab+32]
    call hc_mix
    mov rdi, [rip+g_tab+8]
    mov esi, O_xm
    mov edx, O_logits
    xor ecx, ecx
    call prod_dense
    TLOOP
    lea rdi, [rip+d_logits]
    lea rsi, [rbp+O_logits]
    mov rdx, [rip+n_vocab]
    mov rcx, r12
    call dump_vec
    TNEXT
    cmp qword ptr [rip+head_last], 0
    je 6f
    mov rax, [rip+ws_shift]
    sub [rip+ws_base], rax
    mov rax, [rip+bt_save]
    mov [rip+bt], rax
6:  PROF_OFF P_HEAD
    SEC 6
    PROF_OFF P_TOTAL
    cmp qword ptr [rip+fb_two], 0
    je 61f
    mov qword ptr [rip+fb_two], 0   # two sequences: each gets its part of the batch
    mov rax, [rip+fb_na]
    mov [rip+bt], rax
    mov rcx, [rip+fb_nb]
    mov [rip+mcx1+(bt-mcx)], rcx
    lea rdx, [rip+bt_ids]
    lea rdx, [rdx+rax*4]
    mov [rip+mcx1+(bt_tok-mcx)], rdx
    imul rax, rax, WS_SIZE
    add rax, [rip+ws0]
    mov [rip+mcx1+(ws_base-mcx)], rax
61: pop r13
    pop r12
    pop rbp
    pop rbx
    ret

# A pass for two sequences: rsi tokens (ids at rdi) of the sequence in mcx and rcx tokens
# (ids at rdx) of the one in mcx1, each 1 .. N_SETS - 1.  Every token is computed as
# fwd_batch computes it for its sequence alone.  Afterwards each sequence has its part:
# the logits of its tokens from its ws_base on, its states in its sets; commit each with
# fwd_commit while it is the sequence in mcx (model_swap).
# Clobbers all caller-saved registers.
fwd_batch2:
    push rbx
    push rbp
    push r12
    push r13
    test rsi, rsi
    jz .Lbatch
    test rcx, rcx
    jz .Lbatch
    cmp rsi, N_SETS-1
    ja .Lbatch
    cmp rcx, N_SETS-1
    ja .Lbatch
    mov [rip+fb_na], rsi
    mov [rip+fb_nb], rcx
    lea r8, [rip+bt_ids]
    xor eax, eax
1:  mov r9d, [rdi+rax*4]
    mov [r8+rax*4], r9d
    inc rax
    cmp rax, rsi
    jb 1b
    lea r8, [r8+rsi*4]
    xor eax, eax
2:  mov r9d, [rdx+rax*4]
    mov [r8+rax*4], r9d
    inc rax
    cmp rax, rcx
    jb 2b
    lea rax, [rip+bt_ids]
    mov [rip+bt_tok], rax
    lea rax, [rsi+rcx]
    mov [rip+bt], rax
    mov rax, [rip+ws0]
    mov [rip+ws_base], rax
    mov qword ptr [rip+bt_big], 0
    lea r9, [rip+mcx]
    xor r8d, r8d
    mov rdx, [rip+fb_na]
    call lay_seg
    lea r9, [rip+mcx1]
    mov r8, [rip+fb_na]
    mov rdx, [rip+fb_nb]
    call lay_seg
    mov qword ptr [rip+fb_two], 1
    jmp .Lfb_run

# The layout of a batch.  lay_seg: the rdx tokens from index r8 of the batch on are the
# next tokens of the sequence r9 (mcx or mcx1): token j of them reads set j and writes
# set j + 1 of the sequence (two sets in turn when there are more than N_SETS - 1; then
# the whole batch is committed).  lay_solo: the batch is bt tokens of the sequence in mcx.
# Clobber rax, rcx, rdx, r8, r9, r10, r11.
lay_solo:
    lea r9, [rip+mcx]
    xor r8d, r8d
    mov rdx, [rip+bt]
    xor eax, eax
    cmp rdx, N_SETS-1
    seta al
    mov [rip+bt_big], rax
lay_seg:
    xor ecx, ecx
1:  cmp rcx, rdx
    jae 9f
    mov rax, rcx
    lea r11, [rcx+1]
    cmp rdx, N_SETS-1
    jbe 2f
    and eax, 1
    and r11d, 1
2:  mov rax, [r9+rax*8+sets-mcx]
    mov r11, [r9+r11*8+sets-mcx]
    lea r10, [rip+tk_rd]
    lea r10, [r10+r8*8]
    mov [r10+rcx*8], rax
    lea r10, [rip+tk_wr]
    lea r10, [r10+r8*8]
    mov [r10+rcx*8], r11
    mov rax, [r9+n_past-mcx]
    add rax, rcx
    lea r10, [rip+tk_pos]
    lea r10, [r10+r8*8]
    mov [r10+rcx*8], rax
    lea r10, [rip+tk_s0]
    lea r10, [r10+r8*8]
    mov [r10+rcx*8], r8
    lea rax, [r8+rdx]
    lea r10, [rip+tk_e]
    lea r10, [r10+r8*8]
    mov [r10+rcx*8], rax
    lea r10, [rip+tk_cx]
    lea r10, [r10+r8*8]
    mov [r10+rcx*8], r9
    inc rcx
    jmp 1b
9:  ret

# The sequence in mcx1 becomes the one the routines work on, and the other way round.
# Clobbers rax, rsi, rdi.
model_swap:
    lea rsi, [rip+mcx]
    lea rdi, [rip+mcx1]
    lea rax, [rip+mcx_end]
1:  vmovaps ymm0, [rsi]
    vmovaps ymm1, [rdi]
    vmovaps [rdi], ymm0
    vmovaps [rsi], ymm1
    add rsi, 32
    add rdi, 32
    cmp rsi, rax
    jb 1b
    vzeroupper
    ret
.Ltok:
    lea rsi, [rip+e_tok]
    jmp die
.Lbatch:
    lea rsi, [rip+e_batch]
    jmp die

# Copy the committed state that cannot be rebuilt from the caches (conv windows, delta-net
# states, PLE history, pending raw indexer keys, the two last token ids) to rdi
# (state_size bytes).  The K / V caches and pooled keys are indexed by position and stay.
# Clobbers all caller-saved registers (set_copy works on all threads).
state_save:
    mov rsi, [rip+sets]
    call set_copy                   # (zpark.s) SET_SIZE bytes, in the place of mov ecx, SET_SIZE/8
    xor rcx, rcx                    # and rep movsq
    mov edx, 3
1:  lea rax, [rip+st_r]
    mov rsi, [rax+rdx*8]
    mov ecx, 32*128*4/8
    rep movsq
    add edx, 4
    cmp edx, N_LAYER
    jb 1b
    lea rax, [rip+st_r]
    mov rsi, [rax+40*8]
    mov ecx, 32*128*4/8
    rep movsq
    mov rsi, [rip+mtp_h]
    mov ecx, HCD*4/8
    rep movsq
    mov rax, [rip+prev1]
    mov [rdi], rax
    mov rax, [rip+prev2]
    mov [rdi+8], rax
    ret

# The reverse of state_save: rsi = saved state.  The caller sets the position (n_past).
# Clobbers all caller-saved registers.
state_restore:
    mov rdi, [rip+sets]
    call set_copy                   # as in state_save
    xor rcx, rcx
    mov edx, 3
1:  lea rax, [rip+st_r]
    mov rdi, [rax+rdx*8]
    mov ecx, 32*128*4/8
    rep movsq
    add edx, 4
    cmp edx, N_LAYER
    jb 1b
    lea rax, [rip+st_r]
    mov rdi, [rax+40*8]
    mov ecx, 32*128*4/8
    rep movsq
    mov rdi, [rip+mtp_h]
    mov ecx, HCD*4/8
    rep movsq
    mov rax, [rsi]
    mov [rip+prev1], rax
    mov rax, [rsi+8]
    mov [rip+prev2], rax
    ret

# The caches indexed by position (K and V of the ten full-attention blocks and of the MTP
# block, and their pooled indexer keys) of the first rdx positions: ctx_save copies them
# to rdi, ctx_load back from rsi; there they lie packed, block after block.  With
# state_save / state_restore this is all a sequence of rdx tokens has in the model.
# ctx_size: bytes of the copy for MAX_CTX positions.
# Clobber rax, rcx, rdx, rsi, rdi, r8, r9, r10.
.equ CTX_BLK, 2*MAX_CTX*1024 + (MAX_CTX/4)*512
.section .rodata
ctx_size: .quad 11*CTX_BLK
.text
ctx_save:
    xor r10d, r10d
    mov r9, rdi
    jmp 1f
ctx_load:
    mov r10d, 1
    mov r9, rsi
1:  mov r8d, 3
2:  lea rax, [rip+st_a]
    mov rax, [rax+r8*8]
    mov rcx, rdx
    shl rcx, 10
    call 9f
    lea rax, [rip+st_b]
    mov rax, [rax+r8*8]
    mov rcx, rdx
    shl rcx, 10
    call 9f
    lea rax, [rip+st_p]
    mov rax, [rax+r8*8]
    lea rcx, [rdx+3]
    shr rcx, 2
    shl rcx, 9
    call 9f
    cmp r8d, 40
    je 3f
    add r8d, 4
    cmp r8d, N_LAYER
    jb 2b
    mov r8d, 40
    jmp 2b
3:  ret
9:  test r10d, r10d                 # rcx bytes between the cache at rax and the copy at r9
    jnz 8f
    mov rsi, rax
    mov rdi, r9
    jmp 7f
8:  mov rsi, r9
    mov rdi, rax
7:  add r9, rcx
    push r8
    push r9
    push r10
    push rdx
    call par_copy
    pop rdx
    pop r10
    pop r9
    pop r8
    ret

# rcx bytes from rsi to rdi (not overlapping), on all threads in pieces of 128 KiB when
# there are 1 MiB or more: the caches and checkpoints of a conversation that is left or
# comes back are 2 to 5 GB, a second and a half for one thread (D58).
# Clobbers all caller-saved registers.
par_copy:
    cmp rcx, 1 << 20
    jae 1f
    rep movsb
    ret
1:  mov [rip+pc_dst], rdi
    mov [rip+pc_src], rsi
    mov [rip+pc_len], rcx
    lea rax, [rcx+(1 << 17)-1]
    shr rax, 17                     # pieces
    mov rsi, rax
    shr rsi, 1
    mov [rip+pc_half], rsi
    mov rdx, rax
    sub rdx, rsi
    lea rdi, [rip+pc_job]
    mov ecx, 1
    jmp pool_rows
# rdi = node (pieces pc_half node ..), rsi = first, rdx = end.
pc_job:
    imul rdi, [rip+pc_half]
    add rsi, rdi
    add rdx, rdi
    mov r8, rsi
    mov r9, rdx
1:  mov rax, r8
    shl rax, 17
    mov rcx, [rip+pc_len]
    sub rcx, rax
    mov r10d, 1 << 17
    cmp rcx, r10
    cmova rcx, r10
    mov rsi, [rip+pc_src]
    add rsi, rax
    mov rdi, [rip+pc_dst]
    add rdi, rax
    rep movsb
    inc r8
    cmp r8, r9
    jb 1b
    ret
.skip PAD_PC, 0xcc                  # keeps the code after it a multiple of 256 bytes from where it was measured

# For tests: a checksum of the pooled indexer keys of all complete pools of the sequence,
# in the ten attention blocks and the MTP block -> rax.  Clobbers rcx, rdx, rsi, r8, r9.
state_hash:
    xor eax, eax
    mov r8d, 3
1:  lea rcx, [rip+st_p]
    mov rsi, [rcx+r8*8]
    mov rcx, [rip+n_past]
    shr rcx, 2
    shl rcx, 7                      # 128 values per pool
    jz 3f
2:  mov edx, [rsi]
    rol rax, 5
    xor rax, rdx
    add rsi, 4
    dec rcx
    jnz 2b
3:  cmp r8d, 40
    je 4f
    add r8d, 4
    cmp r8d, N_LAYER
    jb 1b
    mov r8d, 40
    jmp 1b
4:  ret

# Back to an empty sequence: position 0, zero state.  Clobbers rax, rcx, rdi.
model_reset:
    mov rdi, [rip+sets]
    xor eax, eax
    mov ecx, SET_SIZE/8
    rep stosq
    mov rdi, [rip+mtp_h]
    mov ecx, HCD*4/8
    rep stosq
    mov qword ptr [rip+n_past], 0
    mov qword ptr [rip+prev1], -1
    mov qword ptr [rip+prev2], -1
    ret

# Accept the first rdi tokens of the last batch (1 .. its count; all of them when the batch
# had more than 16 tokens): their state becomes the committed state, the position advances.
# Clobbers rax, rcx, rdx, r8, and the vector registers when delta_fix runs.
fwd_commit:
    cmp qword ptr [rip+djf_pend], 0
    jne .Ldjf
.Lfc:
    mov rax, rdi                    # the set that holds the accepted state (see lay_seg)
    cmp qword ptr [rip+bt], N_SETS-1
    jbe 1f
    cmp rdi, [rip+bt]
    jne .Lcommit
    and eax, 1
1:  lea rcx, [rip+sets]
    mov rdx, [rcx+rax*8]
    mov r8, [rcx]
    mov [rcx], rdx
    mov [rcx+rax*8], r8
    mov rax, [rip+bt_tok]
    mov edx, [rax+rdi*4-4]
    mov rcx, [rip+prev1]
    cmp rdi, 2
    jb 4f
    mov ecx, [rax+rdi*4-8]
4:  mov [rip+prev2], rcx
    mov [rip+prev1], rdx
    add [rip+n_past], rdi
    ret
.Lcommit:
    lea rsi, [rip+e_commit]
    jmp die

# Deferred commit of the delta-rule state.  A batch of one sequence with up to 16 tokens (a
# token and its drafts) writes only the last version of every row of the delta-net state,
# not one per token: most of them would never be read.  It keeps the inputs of each
# token's update (djf_save); when fewer tokens are accepted, fwd_commit computes the
# accepted version from the first token's set with the same instructions in the same
# order as delta_job_b, so it is the version delta_job_b would have written, bit for bit.
.Ldjf:
    mov qword ptr [rip+djf_pend], 0
    test rdi, rdi
    jz .Lfc
    cmp rdi, [rip+djf_bt]
    jae .Lfc                        # all accepted: the last version is the one
    push rdi
    push rsi
    push r9
    push r10
    push r11
    PROF_ON P_TOTAL
    mov [rip+djf_m], rdi
    lea rcx, [rip+sets]
    mov rax, [rcx]
    mov [rip+djf_src], rax
    mov rax, [rcx+rdi*8]
    mov [rip+djf_dst], rax
    lea rdi, [rip+delta_fix]
    mov esi, 16*DJB_S
    mov edx, 16*DJB_S
    mov ecx, 1
    call pool_rows
    PROF_OFF P_TOTAL
    pop r11
    pop r10
    pop r9
    pop rsi
    pop rdi
    jmp .Lfc

.equ DJF_TOK, 32768                 # djf_buf: per linear block and token: v (32 heads),
.equ DJF_K, 16384                   # k (16 heads), decay and beta (32 each)
.equ DJF_DEC, 24576
.equ DJF_BETA, 24576+128
.equ DJF_BLK, 16*DJF_TOK

# The inputs of token rcx's update for head r12 in the current linear block, from the
# workspace rdi.  Clobbers rax, rcx, rdx, rsi, ymm0.
djf_save:
    shl rcx, 15
    mov rax, [rip+cur_lidx]
    shl rax, 19
    add rcx, rax
    lea rax, [rip+djf_buf]
    add rax, rcx                    # the token's part of the buffer
    vmovss xmm0, [rdi+O_dec+r12*4]
    vmovss [rax+DJF_DEC+r12*4], xmm0
    vmovss xmm0, [rdi+O_beta+r12*4]
    vmovss [rax+DJF_BETA+r12*4], xmm0
    mov rcx, r12
    shl rcx, 9
    lea rsi, [rdi+rcx+O_cv+4096*4]  # v of the head
    lea rdx, [rax+rcx]
    push rcx
    call djb_cp
    pop rcx
    cmp r12, 16
    jae 1f
    lea rsi, [rdi+rcx+O_cv+D*4]     # k: of the heads of node 0, which cover all 16
    lea rdx, [rax+rcx+DJF_K]
    call djb_cp
1:  ret

# Row job: the version of the delta-net state after the first djf_m tokens of the last
# batch, from the state of its first token (djf_src) into djf_dst, for every linear block.
# Parts as in delta_job_b: rdi = node, rsi = first part, rdx = end part.
.equ DJF_ROW, 0
.equ DJF_SP, 512
.equ DJF_U, 520
.equ DJF_FRAME, 576
delta_fix:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rax, rsp
    sub rsp, DJF_FRAME+64
    and rsp, -64
    mov [rsp+DJF_SP], rax
    shl rdi, 4+DJB_SL
    add rsi, rdi
    mov [rsp+DJF_U], rsi
    lea rbp, [rdx+rdi]
10: mov rax, [rsp+DJF_U]            # a part: head r12, rows rbx .. + 128 / DJB_S
    mov r12, rax
    shr r12, DJB_SL
    and eax, DJB_S-1
    shl eax, 7-DJB_SL
    mov rbx, rax
    xor r14d, r14d                  # linear block
11: mov rax, r14
    imul rax, rax, LSTATE
    add rax, CW_SIZE
    mov rdx, r12
    shl rdx, 16
    add rax, rdx
    mov rdx, rbx
    shl rdx, 9
    add rax, rdx
    mov r13, [rip+djf_src]
    add r13, rax
    mov r9, [rip+djf_dst]
    add r9, rax
    mov r8, r14
    shl r8, 19
    lea rax, [rip+djf_buf]
    add r8, rax                     # the block's inputs
    mov r10, rbx                    # rows of the part
20: mov rsi, r13                    # the row in the first token's set, in the accepted one's
    mov rdi, r9
    xor r11d, r11d                  # token
21: mov rax, r11
    shl rax, 15
    add rax, r8                     # its inputs
    mov rcx, r12
    and ecx, 15
    shl ecx, 9
    lea r15, [rax+rcx+DJF_K]
    vbroadcastss ymm7, dword ptr [rax+DJF_DEC+r12*4]
    vxorps ymm0, ymm0, ymm0
    vxorps ymm1, ymm1, ymm1
    xor ecx, ecx
22: vmovups ymm2, [r13+rcx]
    vmulps ymm2, ymm2, [r15+rcx]
    vaddps ymm0, ymm0, ymm2
    vmovups ymm3, [r13+rcx+32]
    vmulps ymm3, ymm3, [r15+rcx+32]
    vaddps ymm1, ymm1, ymm3
    add ecx, 64
    cmp ecx, 512
    jb 22b
    vaddps ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vmulss xmm0, xmm0, xmm7         # decay * dot(M_j, k)
    mov rcx, r12
    shl rcx, 9
    add rcx, rax
    vmovss xmm1, [rcx+r10*4]        # v of the head, row r10
    vsubss xmm1, xmm1, xmm0
    vmulss xmm1, xmm1, [rax+DJF_BETA+r12*4]
    vshufps xmm1, xmm1, xmm1, 0
    vinsertf128 ymm6, ymm1, xmm1, 1 # delta
    lea rax, [r11+1]
    cmp rax, [rip+djf_m]
    je 25f
    xor ecx, ecx                    # a version that is not kept: to the stack
23: vmulps ymm2, ymm7, [r13+rcx]
    vmulps ymm3, ymm6, [r15+rcx]
    vaddps ymm2, ymm2, ymm3
    vmovaps [rsp+rcx], ymm2
    vmulps ymm4, ymm7, [r13+rcx+32]
    vmulps ymm5, ymm6, [r15+rcx+32]
    vaddps ymm4, ymm4, ymm5
    vmovaps [rsp+rcx+32], ymm4
    add ecx, 64
    cmp ecx, 512
    jb 23b
    mov r13, rsp
    inc r11
    jmp 21b
25: xor ecx, ecx                    # the accepted version: past the caches
    test r9, 31
    jnz 27f
26: vmulps ymm2, ymm7, [r13+rcx]
    vmulps ymm3, ymm6, [r15+rcx]
    vaddps ymm2, ymm2, ymm3
    vmovntps [r9+rcx], ymm2
    vmulps ymm4, ymm7, [r13+rcx+32]
    vmulps ymm5, ymm6, [r15+rcx+32]
    vaddps ymm4, ymm4, ymm5
    vmovntps [r9+rcx+32], ymm4
    add ecx, 64
    cmp ecx, 512
    jb 26b
    jmp 28f
27: vmulps ymm2, ymm7, [r13+rcx]
    vmulps ymm3, ymm6, [r15+rcx]
    vaddps ymm2, ymm2, ymm3
    vmovups [r9+rcx], ymm2
    vmulps ymm4, ymm7, [r13+rcx+32]
    vmulps ymm5, ymm6, [r15+rcx+32]
    vaddps ymm4, ymm4, ymm5
    vmovups [r9+rcx+32], ymm4
    add ecx, 64
    cmp ecx, 512
    jb 27b
28: mov r9, rdi
    mov r13, rsi
    add r13, 512                    # the next row
    add r9, 512
    inc r10
    test r10d, 128/DJB_S-1
    jnz 20b
    inc r14
    cmp r14, 30
    jb 11b
    mov rax, [rsp+DJF_U]
    inc rax
    mov [rsp+DJF_U], rax
    cmp rax, rbp
    jb 10b
    sfence
    vzeroupper
    mov rsp, [rsp+DJF_SP]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
.skip 128, 0xcc

# The draft head with 4 bits a weight (D78).  Its rows only choose drafts, and the pass
# that checks a draft computes every position with the output layer as it is in the file,
# so the text does not depend on them.  When the output layer is Q6_K (6.56 bits a
# weight), mtp_head_init calls this on the gathered rows: each row is decoded and stored
# again as GT_N4 (an f16 scale for every 32 weights, then the weights in 4 bits), in place,
# and the head's entry is switched to that type: a draft step reads 76 MB of head instead
# of 110.  rbx = the output layer's entry, r12 = the bytes of one of its rows,
# mtp_tens = the head's entry.  Clobbers rax, rcx, rdx, rsi, rdi, r8-r11, xmm0-xmm15.
mtp_n4conv:
    cmp dword ptr [rbx+T_TYPE], GT_Q6_K
    jne 9f
    test qword ptr [rbx+T_DIMS], 255 # (so that model_localize keeps it as GT_Q6KP)
    jnz 9f
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r15, [rbx+T_DIMS]
    mov rbx, r15
    shr rbx, 5
    imul rbx, rbx, 18               # bytes of a GT_N4 row
    xor r14d, r14d
    mov r13, [rip+mtp_tmp]
1:  mov rsi, r14                    # row r14 is read before anything is written over it:
    imul rsi, r12                   # the rows get shorter
    add rsi, r13
    mov edi, GT_Q6_K
    lea rdx, [rip+n4_f]
    mov rcx, r15
    call dequant
    mov rdi, r14
    imul rdi, rbx
    add rdi, r13
    lea rsi, [rip+n4_f]
    mov rcx, r15
    call n4_quant
    inc r14
    cmp r14, [rip+mtp_rows]
    jb 1b
    mov rax, [rip+mtp_tens]
    mov dword ptr [rax+T_TYPE], GT_N4
    mov qword ptr [rip+mtp_n4], 1
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
9:  ret

# mtp_follow's row for token rax, with 4 bits, from the output layer as model_localize
# keeps it (GT_Q6KP): rdi = where it goes, rbx = the head's entry; r8 is kept.  Back to
# the loop of mtp_follow.
n4_follow:
    push r8
    push rdi
    mov rdx, [rip+g_tab+8]
    push rax
    push rdx
    mov edi, [rdx+T_TYPE]
    mov rsi, [rdx+T_DIMS]
    call type_row_bytes
    pop rdx
    pop rsi
    imul rsi, rax
    add rsi, [rdx+T_DATA]
    mov edi, [rdx+T_TYPE]
    lea rdx, [rip+n4_f]
    mov rcx, [rbx+T_DIMS]
    cmp edi, GT_Q6KP
    jne 1f
    call q6kp_f32
    jmp 2f
1:  call dequant                    # (not localized: as in the file)
2:
    pop rdi
    lea rsi, [rip+n4_f]
    mov rcx, [rbx+T_DIMS]
    call n4_quant
    pop r8
    jmp .Lmf_next

# The values of a GT_Q6KP row (k_perm: the weights of sub-blocks 2g and 2g+1 woven word by
# word, K_WEAVE).  Each block is decoded by dequant with every scale 1 and d 1, which gives
# the woven integers, and the weave is undone with the real scales.  The same products as
# dequant of the file's block, so the same values.
# rsi = row, rdx = values (f32), rcx = their number (a multiple of 256).
# Clobbers rax, rcx, rdx, rsi, rdi, r8-r11, xmm0-xmm7.
q6kp_f32:
    push rbx
    push r12
    push r13
    push r14
    sub rsp, 1288                   # one block's values, then the block
    mov r12, rsi
    mov r13, rdx
    mov r14, rcx
    shr r14, 8
1:  lea rdi, [rsp+1024]
    mov rsi, r12
    mov ecx, 192                    # ql and qh as they are
    rep movsb
    mov rax, 0x0101010101010101
    mov [rdi], rax                  # scales 1
    mov [rdi+8], rax
    mov word ptr [rdi+16], 0x3c00   # d 1.0
    mov edi, GT_Q6_K
    lea rsi, [rsp+1024]
    mov rdx, rsp
    mov ecx, 256
    call dequant
    movzx eax, word ptr [r12+208]
    vmovd xmm6, eax
    vcvtph2ps xmm6, xmm6            # d
    mov r10, rsp
    xor ebx, ebx                    # place in the block
2:  mov eax, ebx
    shr eax, 4                      # sub-block s
    mov ecx, ebx
    and ecx, 15                     # j
    mov edx, eax
    and edx, -2
    shl edx, 4                      # 16 (s & ~1): where the pair begins
    mov r8d, ecx
    and r8d, 3
    test eax, 1
    jnz 4f
    lea r9d, [rdx+rcx]              # s even: j mod 4 < 2 from the first half, at j,
    cmp r8d, 2
    jb 5f
    lea r9d, [rdx+rcx+14]           # else from the second, at j - 2
    jmp 5f
4:  lea r9d, [rdx+rcx+2]            # s odd: from the first half at j + 2,
    cmp r8d, 2
    jb 5f
    lea r9d, [rdx+rcx+16]           # or from the second at j
5:  movsx r11d, byte ptr [r12+192+rax]
    vcvtsi2ss xmm1, xmm1, r11d
    vmulss xmm1, xmm1, xmm6         # d * scale, as dequant computes it
    vmovss xmm0, [r10+r9*4]
    vmulss xmm0, xmm0, xmm1
    vmovss [r13+rbx*4], xmm0
    inc ebx
    cmp ebx, 256
    jb 2b
    add r12, 210
    add r13, 1024
    dec r14
    jnz 1b
    add rsp, 1288
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# rdi = a GT_N4 row, rsi = its values (f32), rcx = their number (a multiple of 32).
# Per block of 32: scale d = max |x| / 7, value round(x / d) + 8 (1 .. 15).
# Clobbers rax, r8-r10, xmm0-xmm15.
n4_quant:
    mov r8, rcx
    shr r8, 5
    lea r9, [rdi+r8*2]              # the values, after the scales
    xor r10d, r10d
    vmovups xmm5, [rip+n4_abs]
1:  vmovups xmm0, [rsi]
    vmovups xmm1, [rsi+16]
    vmovups xmm2, [rsi+32]
    vmovups xmm3, [rsi+48]
    vmovups xmm8, [rsi+64]
    vmovups xmm9, [rsi+80]
    vmovups xmm10, [rsi+96]
    vmovups xmm11, [rsi+112]
    vandps xmm12, xmm0, xmm5
    vandps xmm13, xmm1, xmm5
    vmaxps xmm12, xmm12, xmm13
    vandps xmm13, xmm2, xmm5
    vmaxps xmm12, xmm12, xmm13
    vandps xmm13, xmm3, xmm5
    vmaxps xmm12, xmm12, xmm13
    vandps xmm13, xmm8, xmm5
    vmaxps xmm12, xmm12, xmm13
    vandps xmm13, xmm9, xmm5
    vmaxps xmm12, xmm12, xmm13
    vandps xmm13, xmm10, xmm5
    vmaxps xmm12, xmm12, xmm13
    vandps xmm13, xmm11, xmm5
    vmaxps xmm12, xmm12, xmm13
    vshufps xmm13, xmm12, xmm12, 0x4e
    vmaxps xmm12, xmm12, xmm13
    vshufps xmm13, xmm12, xmm12, 0xb1
    vmaxps xmm12, xmm12, xmm13      # max |x| in every lane
    vdivps xmm13, xmm12, [rip+n4_seven]
    vcvtps2ph xmm14, xmm13, 0
    vpextrw eax, xmm14, 0
    mov [rdi+r10*2], ax
    vxorps xmm14, xmm14, xmm14
    vcmpneqps xmm15, xmm12, xmm14
    vmovups xmm13, [rip+n4_seven]
    vdivps xmm13, xmm13, xmm12
    vandps xmm13, xmm13, xmm15      # 7 / max, or 0 for a block of zeros
    vmovdqu xmm14, [rip+n4_eight]
    vmulps xmm0, xmm0, xmm13
    vmulps xmm1, xmm1, xmm13
    vmulps xmm2, xmm2, xmm13
    vmulps xmm3, xmm3, xmm13
    vmulps xmm8, xmm8, xmm13
    vmulps xmm9, xmm9, xmm13
    vmulps xmm10, xmm10, xmm13
    vmulps xmm11, xmm11, xmm13
    vcvtps2dq xmm0, xmm0
    vcvtps2dq xmm1, xmm1
    vcvtps2dq xmm2, xmm2
    vcvtps2dq xmm3, xmm3
    vcvtps2dq xmm8, xmm8
    vcvtps2dq xmm9, xmm9
    vcvtps2dq xmm10, xmm10
    vcvtps2dq xmm11, xmm11
    vpaddd xmm0, xmm0, xmm14
    vpaddd xmm1, xmm1, xmm14
    vpaddd xmm2, xmm2, xmm14
    vpaddd xmm3, xmm3, xmm14
    vpaddd xmm8, xmm8, xmm14
    vpaddd xmm9, xmm9, xmm14
    vpaddd xmm10, xmm10, xmm14
    vpaddd xmm11, xmm11, xmm14
    vpackssdw xmm0, xmm0, xmm1
    vpackssdw xmm2, xmm2, xmm3
    vpackuswb xmm0, xmm0, xmm2      # values 0 .. 15 of the block
    vpackssdw xmm8, xmm8, xmm9
    vpackssdw xmm10, xmm10, xmm11
    vpackuswb xmm8, xmm8, xmm10     # values 16 .. 31
    vpsllw xmm8, xmm8, 4
    vpor xmm0, xmm0, xmm8           # value j in the low nibble, value j + 16 in the high
    vmovdqu [r9], xmm0
    add r9, 16
    add rsi, 128
    inc r10
    cmp r10, r8
    jb 1b
    ret
n4_abs:   .long 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff
n4_seven: .float 7.0, 7.0, 7.0, 7.0
n4_eight: .long 8, 8, 8, 8
.skip 64, 0xcc                     # keeps the code after it a multiple of 256 bytes from where it was measured

.section tabvars,"aw",@nobits
djf_pend: .space 8                  # the last batch wrote only its last delta-net version
djf_off:  .space 8                  # 1: every version is written (tab_local's pass)
djf_bt:   .space 8                  # its tokens
djf_m:    .space 8                  # delta_fix: tokens accepted
djf_src:  .space 8                  # their first token's set, the accepted one's
djf_dst:  .space 8
djf_buf:  .space 30*DJF_BLK
mtp_n4:   .space 8                  # 1: the draft head is GT_N4
n4_f:     .space 8192               # one row's values as f32
.text

# Stop, naming the tensor r14, unless the tensor rax has the dimensions at rsi (4 quads,
# 0 = any).  Clobbers rcx, rdx.
dims_ok:
    xor ecx, ecx
1:  mov rdx, [rsi+rcx*8]
    test rdx, rdx
    jz 2f
    cmp rdx, [rax+T_DIMS+rcx*8]
    jne .Ldims
2:  inc ecx
    cmp ecx, 4
    jb 1b
    ret
e_dims:     .asciz ": q4asm: the tensor does not have the shape this engine is built for\n"
# dimensions of the tensors this engine is built for (0: checked elsewhere), in the order of
# gn_tab and sfx_tab; read by dims_ok (not aligned: aligning would move the code of this file)
gn_dims:
    .quad 2048, 0, 1, 1                # token_embd.weight
    .quad 2048, 0, 1, 1                # output.weight
    .quad 8192, 1, 1, 1                # output_hc_norm.weight
    .quad 8192, 256, 1, 1              # output_hc_down.weight
    .quad 256, 8192, 1, 1              # output_hc_up.weight
    .quad 128, 160003584, 1, 1         # per_layer_token_embd.weight
sfx_dims:
    .quad 8192, 1, 1, 1                # hc_attn_norm.weight
    .quad 8192, 260, 1, 1              # hc_attn_down_inject.weight
    .quad 256, 8192, 1, 1              # hc_attn_up.weight
    .quad 8192, 1, 1, 1                # hc_ffn_norm.weight
    .quad 8192, 260, 1, 1              # hc_ffn_down_inject.weight
    .quad 256, 8192, 1, 1              # hc_ffn_up.weight
    .quad 2048, 256, 1, 1              # ffn_gate_inp.weight
    .quad 2048, 1, 1, 1                # ffn_gate_inp_shexp.weight
    .quad 2048, 512, 256, 1            # ffn_gate_exps.weight
    .quad 2048, 512, 256, 1            # ffn_up_exps.weight
    .quad 512, 2048, 256, 1            # ffn_down_exps.weight
    .quad 2048, 512, 1, 1              # ffn_gate_shexp.weight
    .quad 2048, 512, 1, 1              # ffn_up_shexp.weight
    .quad 512, 2048, 1, 1              # ffn_down_shexp.weight
    .quad 2048, 12288, 1, 1            # attn_qkv_gate.weight
    .quad 4, 8192, 1, 1                # ssm_conv1d.weight
    .quad 32, 1, 1, 1                  # ssm_dt.bias
    .quad 32, 1, 1, 1                  # ssm_a
    .quad 2048, 64, 1, 1               # ssm_beta_alpha.weight
    .quad 128, 1, 1, 1                 # ssm_norm.weight
    .quad 4096, 2048, 1, 1             # ssm_out.weight
    .quad 2048, 8192, 1, 1             # attn_q.weight
    .quad 2048, 512, 1, 1              # attn_k.weight
    .quad 2048, 512, 1, 1              # attn_v.weight
    .quad 4096, 2048, 1, 1             # attn_output.weight
    .quad 256, 1, 1, 1                 # attn_q_norm.weight
    .quad 256, 1, 1, 1                 # attn_k_norm.weight
    .quad 2048, 8192, 1, 1             # ple_key.weight
    .quad 2048, 2048, 1, 1             # ple_value.weight
    .quad 8192, 1, 1, 1                # ple_norm_key.weight
    .quad 8192, 1, 1, 1                # ple_norm_query.weight
    .quad 8192, 1, 1, 1                # ple_norm_conv.weight
    .quad 4, 8192, 1, 1                # ple_conv1d.weight
    .quad 2048, 512, 1, 1              # indexer.q_proj.weight
    .quad 2048, 128, 1, 1              # indexer.k_proj.weight
    .quad 128, 1, 1, 1                 # indexer.q_norm.weight
    .quad 128, 1, 1, 1                 # indexer.k_norm.weight
    .quad 4096, 2048, 1, 1             # nextn.eh_proj.weight
    .quad 2048, 1, 1, 1                # nextn.enorm.weight
    .quad 8192, 1, 1, 1                # nextn.hnorm.weight
    .quad 8192, 1, 1, 1                # nextn.hc_head_norm.weight
    .quad 8192, 256, 1, 1              # nextn.hc_head_down.weight
    .quad 256, 8192, 1, 1              # nextn.hc_head_up.weight

# ---- A first stage for the draft head ----
.equ S1_ROWS, 16384                # rows of the first stage (a multiple of 8)
.equ S1_DYN, 2048                  # the last of them follow the prompts (a power of two)
.pushsection s1vars,"aw",@nobits
.globl s1_n, s1_x
s1_tens:  .space 8                  # the first stage's entry in the tensor table, or 0
s1_ids:   .space 8                  # -> u32 per row: its token
s1_bits:  .space 8                  # -> one bit per token: the first stage holds it
s1_dynp:  .space 8                  # s1_follow: the next of its rows
s1_n:     .space 8                  # draft steps that computed the first stage
s1_x:     .space 8                  # of them: went on to the whole head
.popsection
s1_name:  .ascii "mtp.head1"
s1_lo:    .float 0.2
s1_hi:    .float 0.9
s1_m20:   .float -20.0

# Behind mtp_n4conv: the first S1_ROWS rows of the head (the first of the -F list) again as a tensor of their own,
# which model_localize places half on each node.  Only for a head with 4 bits and -s gain.  Registers as mtp_n4conv.
s1_init:
    call mtp_n4conv
    cmp qword ptr [rip+mtp_n4], 0
    je 9f
    cmp dword ptr [rip+sp_mode], 2  # only -s gain uses it
    jne 9f
    cmp qword ptr [rip+mtp_rows], 2*S1_ROWS
    jb 9f
    cmp qword ptr [rip+n_tensors], MAX_TENSORS
    jae 9f
    push rbx
    mov rbx, [rip+mtp_tens]
    mov edi, S1_ROWS*4
    call alloc
    mov [rip+s1_ids], rax
    mov rdi, rax
    mov rsi, [rip+mtp_ids]
    mov ecx, S1_ROWS
    rep movsd
    mov rdi, [rip+n_vocab]
    add rdi, 63
    shr rdi, 3
    call alloc
    mov [rip+s1_bits], rax
    mov rsi, [rip+s1_ids]
    xor ecx, ecx
1:  mov edx, [rsi+rcx*4]
    bts qword ptr [rax], rdx
    inc ecx
    cmp ecx, S1_ROWS
    jb 1b
    mov rax, [rip+n_tensors]        # the entry is the head's with fewer rows: model_localize copies the rows
    mov rdi, rax
    shl rdi, T_SHIFT
    lea rcx, [rip+tensors]
    add rdi, rcx
    inc rax
    mov [rip+n_tensors], rax
    mov [rip+s1_tens], rdi
    mov rdx, rdi
    mov rsi, rbx
    mov ecx, 1 << T_SHIFT
    rep movsb
    lea rax, [rip+s1_name]
    mov [rdx+T_NAME], rax
    mov qword ptr [rdx+T_NLEN], 9
    mov qword ptr [rdx+T_DIMS+8], S1_ROWS
    mov rdi, rdx
    mov rsi, rbx
    mov rdx, [rip+s1_ids]
    call lora_alias
    pop rbx
9:  ret

# In mtp_follow's loop: the first stage's last S1_DYN rows go, in turn, to the tokens of a prompt it does not hold.
# rax = the token, r12 = the bytes of a row.  Keeps rax, rbx, r8-r15 (the loop loads the others again); ends with the
# comparison the loop goes on with.
s1_follow:
    cmp rax, [rip+n_vocab]
    jae 9f
    cmp qword ptr [rip+s1_tens], 0
    je 8f
    mov rcx, [rip+s1_bits]
    bts qword ptr [rcx], rax
    jc 8f
    push rax
    push r8
    push r9
    push r10
    push r11
    push rbx
    mov rbx, [rip+s1_tens]
    mov rdx, [rip+s1_dynp]
    lea rsi, [rdx+1]
    and esi, S1_DYN-1
    mov [rip+s1_dynp], rsi
    add rdx, S1_ROWS-S1_DYN
    mov r9, [rip+s1_ids]
    mov esi, [r9+rdx*4]             # the token that leaves
    btr qword ptr [rcx], rsi
    mov [r9+rdx*4], eax
    mov rdi, rdx
    imul rdi, r12
    add rdi, [rbx+T_DATA]
    push rdi                        # the row, with 4 bits, from the output layer as it is kept (n4_follow)
    mov rdx, [rip+g_tab+8]
    push rax
    push rdx
    mov edi, [rdx+T_TYPE]
    mov rsi, [rdx+T_DIMS]
    call type_row_bytes
    pop rdx
    pop rsi
    imul rsi, rax
    add rsi, [rdx+T_DATA]
    mov edi, [rdx+T_TYPE]
    lea rdx, [rip+n4_f]
    mov rcx, [rbx+T_DIMS]
    cmp edi, GT_Q6KP
    jne 1f
    call q6kp_f32
    jmp 2f
1:  call dequant
2:  pop rdi
    lea rsi, [rip+n4_f]
    mov rcx, [rbx+T_DIMS]
    call n4_quant
    vzeroupper
    pop rbx
    pop r11
    pop r10
    pop r9
    pop r8
    pop rax
8:  cmp rax, [rip+n_vocab]
9:  ret

# In mtp_draft, in place of the two instructions that begin the head's product.  With a first stage and greedy
# drafts: the product, the best row and its probability -> ebx = the draft's token, mtp_p = its probability among the
# rows computed, P_MATVEC stopped, and the return leads to the jump over the head's own product and loops.  Else the
# two instructions, and the return goes behind that jump: mtp_draft as it was.
s1_head:
    cmp qword ptr [rip+s1_tens], 0
    je 5f
    mov eax, [rip+smp_temp]         # drawn drafts (gen.s: not 0 >= temperature) read all the head's rows
    lea ecx, [rax+rax]
    test ecx, ecx
    jz 0f                           # +-0
    test eax, eax
    jns 5f                          # above 0, or not a number
    cmp ecx, 0xff000000
    ja 5f                           # not a number
0:  test r14, r14                   # step 0: the token the round starts with is the model's own:
    jnz 1f                          # it gets a row (in the head if it has none, in the first stage)
    lea rdi, [rip+mtp_tok]
    mov esi, 1
    call mtp_follow
1:  mov rdi, [rip+s1_tens]
    call mv_begin
    mov rsi, [rip+ws_base]
    add rsi, O_xm
    xor edi, edi
    call mv_act
    mov rdi, [rip+s1_tens]
    xor esi, esi
    mov edx, S1_ROWS
    call mv_seg
    xor edi, edi
    mov rsi, [rip+ws_base]
    add rsi, O_logits
    call mv_pair
    call mv_run
    mov rsi, [rip+ws_base]
    add rsi, O_logits
    mov ecx, S1_ROWS
    call s1_tail
    mov rax, [rip+s1_ids]
    mov ebx, [rax+rdx*4]
    inc qword ptr [rip+s1_n]
    vmovss xmm0, [rip+mtp_p]
    vucomiss xmm0, [rip+s1_hi]
    jae 6f
    vucomiss xmm0, [rip+s1_lo]
    jb 6f
    inc qword ptr [rip+s1_x]
    call 7f
    sub rsp, 8                      # the whole head's draft gets a row in the first stage
    mov [rsp], ebx
    mov rdi, rsp
    mov esi, 1
    call mtp_follow
    add rsp, 8
6:  PROF_OFF P_MATVEC
    ret
5:  mov rdi, [rip+mtp_tens]         # the two instructions the call stands for
    call mv_begin
    add qword ptr [rsp], 5          # and on behind the jump
    ret
# The rest of the head behind the first stage's result: the head's rows from S1_ROWS - S1_DYN on (the rows before
# them are the first stage's fixed rows, whose results stand in the logits already) -> ebx, mtp_p over all rows.
7:  push qword ptr [rip+mv_jobno]   # this product is not one of the pass's order (mv_run):
    mov qword ptr [rip+mv_jobno], 4096    # (WARM_JOBS of blas.s) nothing noted, nothing announced
    mov rdi, [rip+mtp_tens]
    call mv_begin
    mov rsi, [rip+ws_base]
    add rsi, O_xm
    xor edi, edi
    call mv_act
    mov rdi, [rip+mtp_tens]
    mov esi, S1_ROWS-S1_DYN
    mov rdx, [rip+mtp_rows]
    sub rdx, S1_ROWS-S1_DYN
    call mv_seg
    xor edi, edi
    mov rsi, [rip+ws_base]
    add rsi, O_logits+4*(S1_ROWS-S1_DYN)
    call mv_pair
    call mv_run
    pop qword ptr [rip+mv_jobno]
    mov rsi, [rip+ws_base]
    add rsi, O_logits
    mov rcx, [rip+mtp_rows]
    call s1_tail
    mov rax, [rip+mtp_ids]
    mov ebx, [rax+rdx*4]
    ret

# The largest of rcx logits at rsi (rcx a multiple of 8) -> edx = its first row, mtp_p = 1 / sum exp(l - max); the sum
# leaves out groups of eight that are all more than 20 below the largest (32,768 such rows add less than 7e-5 to a
# sum that is at least 1).  Clobbers rax, ymm0-ymm6 and what vexp8 does.
s1_tail:
    vmovups ymm6, [rsi]
    mov eax, 8
1:  cmp rax, rcx
    jae 2f
    vmaxps ymm6, ymm6, [rsi+rax*4]
    add rax, 8
    jmp 1b
2:  vextractf128 xmm0, ymm6, 1
    vmaxps xmm6, xmm6, xmm0
    vshufps xmm0, xmm6, xmm6, 0x4e
    vmaxps xmm6, xmm6, xmm0
    vshufps xmm0, xmm6, xmm6, 0xb1
    vmaxps xmm6, xmm6, xmm0
    vshufps xmm6, xmm6, xmm6, 0
    vinsertf128 ymm6, ymm6, xmm6, 1
    xor eax, eax
3:  vcmpps ymm0, ymm6, [rsi+rax*4], 0
    vmovmskps edx, ymm0
    test edx, edx
    jnz 4f
    add rax, 8
    cmp rax, rcx
    jb 3b
    xor eax, eax                    # none equals it (a logit that is not a number): row 0
    mov edx, 1
4:  bsf edx, edx
    add edx, eax
    push rdx
    vbroadcastss ymm4, dword ptr [rip+s1_m20]
    vxorps ymm5, ymm5, ymm5
    xor eax, eax
5:  vmovups ymm0, [rsi+rax*4]
    vsubps ymm0, ymm0, ymm6
    vcmpps ymm1, ymm0, ymm4, 0x1e
    vmovmskps edx, ymm1
    test edx, edx
    jz 6f
    call vexp8
    vaddps ymm5, ymm5, ymm0
6:  add rax, 8
    cmp rax, rcx
    jb 5b
    vextractf128 xmm0, ymm5, 1
    vaddps xmm5, xmm5, xmm0
    vhaddps xmm5, xmm5, xmm5
    vhaddps xmm5, xmm5, xmm5
    vmovss xmm0, [rip+f_one]
    vdivss xmm0, xmm0, xmm5
    vmovss [rip+mtp_p], xmm0
    pop rdx
    ret
.skip 216, 0xcc                       # keeps the code of the files after this one a multiple of 256 bytes from where it was measured
