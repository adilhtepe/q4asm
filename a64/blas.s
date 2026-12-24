# Products.  AArch64; follows src/blas.s.  So far only the tables of the element types and
# type_row_bytes; the products themselves are not ported yet (docs/arm64.md).
.include "defs.inc"

.section .rodata
.balign 4
.globl blk_elems, blk_bytes
# Elements and bytes of a block, by ggml type.  As in src/blas.s but for the private types
# 15 .. 17 and 31 .. 34, which model_localize writes there and nothing writes here yet.
blk_elems:  .long 1, 1, 0, 0, 0, 0, 0, 0, 32, 0, 0, 0, 256, 256, 256, 0, 0, 0, 0, 0, 32
            .long 0, 0, 0, 0, 0, 0, 0, 0, 0, 1
blk_bytes:  .long 4, 2, 0, 0, 0, 0, 0, 0, 34, 0, 0, 0, 144, 176, 210, 0, 0, 0, 0, 0, 18
            .long 0, 0, 0, 0, 0, 0, 0, 0, 0, 2

.text
.globl type_row_bytes

# edi = ggml type, rsi = elements in a row -> rax = bytes in a row.  Clobbers rcx, rdx.
type_row_bytes:
    LA rcx, blk_bytes
    ldr eax, [rcx, rdi, lsl #2]
    mul rax, rax, rsi
    LA rcx, blk_elems
    ldr ecx, [rcx, rdi, lsl #2]
    udiv rax, rax, rcx
    ret
