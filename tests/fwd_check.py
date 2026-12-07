#!/usr/bin/env python3
"""T-FWD1 / T-FWD5: compare a q4asm forward dump with llama.cpp node dumps.

usage: fwd_check.py <q4asm dump> <reference dir> [--forced | --argmax-only] [-v]

The reference dir comes from `build/ref <model> dump <dir> <ids>`; the q4asm dump from
`q4asm fwd <dump> <ids> <model files>` with the same ids.  Acceptance (docs/plan.md, M4):
AC1 relative L2 error <= 0.05 per compared node, AC2 same eight experts per block (a swap
between experts whose reference probabilities are within 5% of each other is a near tie: it
is reported, and the MoE outputs of that block are then not compared), AC3 same argmax of
the logits per position.  Exit status 0 when all hold.

--forced       the dump comes from `q4asm fwd-route` (experts taken from the reference):
               bound 0.05 for the residual streams and the logits, 0.10 for other nodes.
--argmax-only  free expert choice over several tokens: only AC3 is asserted, and a
               different argmax is a near tie (reported, not failed) when the two tokens
               are less than 0.1 apart in the reference logits.
"""
import os
import struct
import sys

import numpy as np

TOL = 0.05
TOL_FORCED_OTHER = 0.10     # --forced: nodes other than the residual streams and logits
NEAR_TIE_LOGIT = 0.1        # --argmax-only

# q4asm record name -> (reference node name, index among the nodes of that name, slice)
# {il} is the block; "half" is 0 for the attention half, 1 for the feed-forward half.
def ref_of(name, il, half):
    if il == 40:
        return {"hc_mixed": ("result_norm", 0, None)}.get(name)
    b = f"-{il}"
    table = {
        "ple_embd": ("ple_embd", 0, None),
        "hc_norm": ("hc_norm" + b, half, None),
        "hc_mixed": ("hc_mixed" + b, half, None),
        "hc_inject": ("hc_inject" + b, half, None),
        "hc_combine": (("hc_combine" if half == 0 else "l_last") + b, 0, None),
        "ple_gv": ("ple_gated_value" + b, 0, None),
        "ple_conv": ("ple_conv_out" + b, 0, None),
        "qkvz": ("linear_attn_qkvz" + b, 0, "qkv"),
        "beta_alpha": ("beta_alpha" + b, 0, None),
        "beta": ("beta_sigmoid" + b, 0, None),
        "decay": ("gate" + b, 0, None),
        "conv_silu": ("conv_output_silu" + b, 0, None),
        "delta_out": ("attn_output" + b, 0, None),
        "lin_final": ("final_output" + b, 0, None),
        "lin_out": ("linear_attn_out" + b, 0, None),
        "attn_q": ("Qcur" + b, 0, "qhalf"),
        "attn_k": ("Kcur" + b, 1, None),
        "attn_v": ("Vcur" + b, 0, None),
        "attn_gated": ("attn_gated" + b, 0, None),
        "attn_out": ("attn_output" + b, 0, None),
        "moe_logits": ("ffn_moe_logits" + b, 0, None),
        "moe_probs": ("ffn_moe_probs" + b, 0, None),
        "moe_weights": ("ffn_moe_weights_norm" + b, 0, None),
        "moe_out": ("ffn_moe_out" + b, 0, None),
        "ffn_out": ("ffn_out" + b, 0, None),
    }
    if name == "embd":
        return ("model.input_embed", 0, None)
    return table.get(name)


def records(path):
    with open(path, "rb") as f:
        while True:
            h = f.read(40)
            if len(h) < 40:
                return
            name = h[:24].split(b"\0")[0].decode()
            il, half, pos, n = struct.unpack("<iiii", h[24:])
            raw = f.read(4 * n)
            yield name, il, half, pos, raw


def main():
    dump, ref = sys.argv[1], sys.argv[2]
    verbose = "-v" in sys.argv
    forced = "--forced" in sys.argv
    argmax_only = "--argmax-only" in sys.argv
    cache = {}

    def load(node, k):
        p = os.path.join(ref, node.replace("/", "_").replace(" ", "_") + f"#{k}.bin")
        if p not in cache:
            cache[p] = np.fromfile(p, dtype="<f4") if os.path.exists(p) else None
        return cache[p]

    logits = np.fromfile(os.path.join(ref, "logits.bin"), dtype="<f4")
    worst = {}
    ties = set()        # (block, pos) where the expert choice differs by a near tie
    notes = []
    fails = []
    n_cmp = 0
    n_pos = 0
    n_logits = 0
    unmapped = set()
    for name, il, half, pos, raw in records(dump):
        n_pos = max(n_pos, pos + 1)
        if name == "moe_topk" and argmax_only:
            continue    # after the first near-tie swap the inputs of later blocks differ
        if name == "moe_topk":
            mine = set(np.frombuffer(raw, dtype="<i4").tolist())
            r = load(f"ffn_moe_probs-{il}", 0)
            r = r.reshape(-1, 256)[pos]
            theirs = set(np.argsort(-r, kind="stable")[:8].tolist())
            n_cmp += 1
            if mine != theirs:
                swapped = sorted(mine ^ theirs)
                lo, hi = r[swapped].min(), r[swapped].max()
                msg = f"block {il} pos {pos}: experts differ in {swapped}, reference probabilities {lo:.5f} .. {hi:.5f}"
                if lo >= (1 - TOL) * hi:
                    ties.add((il, pos))
                    notes.append("near tie, " + msg)
                else:
                    fails.append("AC2 " + msg)
            continue
        if name in ("moe_weights", "moe_out", "ffn_out") and (il, pos) in ties:
            continue
        if name == "hc_inject" and pos > 0:
            # the reference node is a strided view of a [260, T] matrix and the dump tool
            # reads it as contiguous bytes: only the first position is valid there
            continue
        a = np.frombuffer(raw, dtype="<f4").astype(np.float64)
        if name == "logits":
            n_logits += 1
            r = logits.reshape(-1, a.size)[pos].astype(np.float64)
            if int(a.argmax()) != int(r.argmax()):
                gap = r.max() - r[a.argmax()]
                msg = f"pos {pos}: argmax {a.argmax()} vs {r.argmax()}, {gap:.3f} apart in the reference"
                if argmax_only and gap < NEAR_TIE_LOGIT:
                    notes.append("near tie, " + msg)
                else:
                    fails.append("AC3 " + msg)
            print(f"pos {pos}: argmax {a.argmax()} ({a.max():.4f}) reference {r.argmax()} ({r.max():.4f})")
        elif name == "qk_l2":
            q, k = load(f"q_conv_predelta-{il}", 0), load(f"k_conv_predelta-{il}", 0)
            r = np.concatenate([q.reshape(-1, 2048)[pos], k.reshape(-1, 2048)[pos]]).astype(np.float64)
        else:
            m = ref_of(name, il, half)
            if m is None:
                unmapped.add("hc_norm" if il == 40 else name)
                continue
            r = load(m[0], m[1])
            if r is None:
                unmapped.add(f"{name} (no node {m[0]}#{m[1]})")
                continue
            if m[2] == "qkv":       # the reference node also holds the 4096 gate values
                r = r.reshape(-1, 12288)[:, :8192].reshape(-1)
            if m[2] == "qhalf":
                a = a.reshape(16, 512)[:, :256].reshape(-1)
            if r.size % a.size != 0 or pos >= r.size // a.size:
                fails.append(f"shape {name} block {il}: {a.size} vs {r.size}")
                continue
            r = r.reshape(-1, a.size)[pos].astype(np.float64)
        e = np.linalg.norm(a - r) / max(np.linalg.norm(r), 1e-30)
        n_cmp += 1
        if verbose:
            print(f"{name:12s} blk {il:2d} half {half} pos {pos}: e = {e:.2e}")
        if e > worst.get(name, (0,))[0]:
            worst[name] = (e, il, half, pos)
        tol = TOL_FORCED_OTHER if forced and name not in ("hc_combine", "logits") else TOL
        if argmax_only:
            continue
        if not e <= tol:
            fails.append(f"AC1 {name} block {il} half {half} pos {pos}: e = {e:.3e}")
    print(f"{n_cmp} comparisons over {n_pos} position(s); worst relative error per node:")
    for name, (e, il, half, pos) in sorted(worst.items(), key=lambda kv: -kv[1][0]):
        print(f"  {name:12s} {e:.2e}  (block {il}, half {half}, pos {pos})")
    if unmapped:
        print("not compared (no reference node):", ", ".join(sorted(unmapped)))
    # the dump must be complete: logits for every reference position, every mapped node
    ref_pos = logits.size // 248320
    if n_logits != ref_pos:
        fails.append(f"dump has logits for {n_logits} positions, the reference has {ref_pos}")
    bad_unmapped = {u for u in unmapped if u not in ("hc_norm", "lin_norm")}
    if bad_unmapped:
        fails.append("records without a reference node: " + ", ".join(sorted(bad_unmapped)))
    if not argmax_only and n_cmp < 800 * ref_pos:
        fails.append(f"only {n_cmp} comparisons for {ref_pos} positions")
    for n in notes:
        print("NOTE", n)
    for f in fails[:40]:
        print("FAIL", f)
    if len(fails) > 40:
        print(f"... and {len(fails) - 40} more failures")
    print("PASS" if not fails and n_cmp else "FAIL")
    return 0 if not fails and n_cmp else 1


if __name__ == "__main__":
    sys.exit(main())
