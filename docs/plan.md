# Plan

Owner of milestones and open items. Mathematics: [SPEC.md](../SPEC.md).

| ID | Milestone | Done when | State (2026-12-07) |
|---|---|---|---|
| M1 | GGUF reader | T-LIST passes | Done |
| M2 | Dequantizers for all eight tensor formats | T-DEQUANT passes | Done |
| M3 | Core kernels: dot product, matrix-vector product, exp | T-LINEAR and T-EXP pass from saved checkers | Kernels written; checkers not saved |
| M4 | Forward pass for one token and for a batch, with state | Named intermediate tensors and logits match the llama.cpp reference dumps within a tolerance fixed before the comparison | Not started |
| M5 | Tokenizer, sampler (greedy first), generation loop | Text in, text out | Not started |
| M6 | Same tokens as llama.cpp | Greedy output equals llama.cpp output on a fixed prompt set; differences are explained by SPEC.md section 14 or fixed | Not started |
| M7 | Speed of llama.cpp on this machine | Measured with the in-program timer against llama.cpp back to back | Not started |

## Open items

- `make check` target running T-LIST, T-DEQUANT, T-LINEAR, T-EXP; save the T-LINEAR and
  T-EXP checkers and the build line of `tests/ref.cpp`.
- Deviations from the rules at adoption:
  - R3: `alloc`, `write_all`, `gguf_load`, `linear`, `linear_at` have no clobber list;
    `exit_ok` has no comment.
  - R4: `linear_at` does not check the row length against its buffer, the tensor type, or
    the block multiple; the GGUF reader does not check the file bounds; buffered output
    ignores write errors.
- The usage text of `main.s` omits `test-linear` and `test-exp`.
- `expf` near its upper clamp (about 88.38) and the alignment of `iq4nl_tab` were flagged by
  reading and are not tested.
- Performance findings PERF-001 to PERF-004: for M7.
