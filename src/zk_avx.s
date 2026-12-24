# The kernels of kfile.inc for AVX (the K kernels only); src/zenv.s chooses.
.equ KF_AVX, 1
.include "kfile.inc"

# The table of this family: Q8_0 rows for one activation and for several, then the K
# kernels for one activation (Q4_K, Q5_K, Q6_K) and for several.
.text
.balign 8
.globl kf_tab_avx
kf_tab_avx:
    .quad 0, 0
    .quad kf_q4k, kf_q5k, kf_q6k
    .quad kf_q4k_m, kf_q5k_m, kf_q6k_m
