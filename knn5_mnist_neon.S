/* AArch64 NEON dot-product kernels for 784-byte MNIST rows (U4a: 1q P2 UDOT). */
.arch armv8.2-a+dotprod
#include "knn5_a64.inc"
.text
.p2align 4

.global knn5_labels_valid
.hidden knn5_labels_valid
.type knn5_labels_valid, %function
knn5_labels_valid:
    movi    v0.16b, #0
    movi    v1.16b, #0
    movi    v2.16b, #0
    movi    v3.16b, #0
    cmp     w1, #64
    b.lo    .Llabel_remainder
.Llabel_block:
    ldp     q4, q5, [x0]
    ldp     q6, q7, [x0, #32]
    add     x0, x0, #64
    umax    v0.16b, v0.16b, v4.16b
    umax    v1.16b, v1.16b, v5.16b
    umax    v2.16b, v2.16b, v6.16b
    umax    v3.16b, v3.16b, v7.16b
    sub     w1, w1, #64
    cmp     w1, #64
    b.hs    .Llabel_block
.Llabel_remainder:
    umax    v0.16b, v0.16b, v1.16b
    umax    v2.16b, v2.16b, v3.16b
    umax    v0.16b, v0.16b, v2.16b
    cmp     w1, #16
    b.lo    .Llabel_reduce
.Llabel_vec:
    ldr     q1, [x0], #16
    umax    v0.16b, v0.16b, v1.16b
    sub     w1, w1, #16
    cmp     w1, #16
    b.hs    .Llabel_vec
.Llabel_reduce:
    umaxv   b0, v0.16b
    umov    w2, v0.b[0]
    cmp     w2, #9
    b.hi    .Llabel_invalid
    cbz     w1, .Llabel_valid
.Llabel_byte:
    ldrb    w2, [x0], #1
    cmp     w2, #9
    b.hi    .Llabel_invalid
    subs    w1, w1, #1
    b.ne    .Llabel_byte
.Llabel_valid:
    mov     w0, #1
    ret
.Llabel_invalid:
    mov     w0, #0
    ret
.size knn5_labels_valid, .-knn5_labels_valid

.macro zero_accumulators
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
.endm

.macro finish_sum result
    add     v0.4s, v0.4s, v1.4s
    add     v2.4s, v2.4s, v3.4s
    add     v0.4s, v0.4s, v2.4s
    addv    s0, v0.4s
    fmov    \result, s0
.endm

.global knn5_norms_u8
.hidden knn5_norms_u8
.type knn5_norms_u8, %function
knn5_norms_u8:
    cbz     w1, .Lnorms_done
.Lnorm_row:
    zero_accumulators
    .rept 12
    ld1     {v4.16b-v7.16b}, [x0], #64
    udot    v0.4s, v4.16b, v4.16b
    udot    v1.4s, v5.16b, v5.16b
    udot    v2.4s, v6.16b, v6.16b
    udot    v3.4s, v7.16b, v7.16b
    .endr
    ld1     {v4.16b}, [x0], #16
    udot    v0.4s, v4.16b, v4.16b
    finish_sum w8
    str     w8, [x2], #4
    subs    w1, w1, #1
    b.ne    .Lnorm_row
.Lnorms_done:
    ret
.size knn5_norms_u8, .-knn5_norms_u8

.macro diff64 base, offset, a, b, c, d
    ldp     q4, q5, [\base, #(\offset)]
    ldp     q6, q7, [\base, #(\offset + 32)]
    uabd    v4.16b, v4.16b, \a\().16b
    uabd    v5.16b, v5.16b, \b\().16b
    uabd    v6.16b, v6.16b, \c\().16b
    uabd    v7.16b, v7.16b, \d\().16b
    udot    v0.4s, v4.16b, v4.16b
    udot    v1.4s, v5.16b, v5.16b
    udot    v2.4s, v6.16b, v6.16b
    udot    v3.4s, v7.16b, v7.16b
.endm

.macro dot64 base, offset, a, b, c, d
    ldp     q4, q5, [\base, #(\offset)]
    ldp     q6, q7, [\base, #(\offset + 32)]
    udot    v0.4s, v4.16b, \a\().16b
    udot    v1.4s, v5.16b, \b\().16b
    udot    v2.4s, v6.16b, \c\().16b
    udot    v3.4s, v7.16b, \d\().16b
.endm

/* void knn5_project_u8_norm(const uint8_t *images, uint32_t rows, uint8_t *proj2, uint32_t *norms2); */
.global knn5_project_u8_norm
.hidden knn5_project_u8_norm
.type knn5_project_u8_norm, %function
knn5_project_u8_norm:
    cbz     w1, .Lpn_done
    movi    v7.16b, #0
.Lpn_row:
    movi    v6.4s, #0
    mov     w4, #14
.Lpn_pair:
    ldr     q0, [x0]
    ldur    q1, [x0, #12]
    ldur    q2, [x0, #28]
    ldur    q3, [x0, #40]
    uaddlp  v0.8h, v0.16b
    uaddlp  v1.8h, v1.16b
    uadalp  v0.8h, v2.16b
    uadalp  v1.8h, v3.16b
    shrn    v0.8b, v0.8h, #2
    shrn    v1.8b, v1.8h, #2
    str     d0, [x2]
    stur    d1, [x2, #6]
    ext     v5.8b, v1.8b, v7.8b, #2
    ins     v0.d[1], v5.d[0]
    udot    v6.4s, v0.16b, v0.16b
    add     x0, x0, #56
    add     x2, x2, #14
    subs    w4, w4, #1
    b.ne    .Lpn_pair
    stp     wzr, wzr, [x2]
    str     wzr, [x2, #8]
    add     x2, x2, #12
    addv    s6, v6.4s
    fmov    w5, s6
    str     w5, [x3], #4
    subs    w1, w1, #1
    b.ne    .Lpn_row
.Lpn_done:
    ret
.size knn5_project_u8_norm, .-knn5_project_u8_norm

.macro candidate_distance prepared, ta=q8, tb=q9, va=v8, vb=v9
    zero_accumulators
    mov     x9, x0
    mov     x10, x2
    mov     w11, #12
.Lcandidate_block\@:
    ldp     q4, q5, [x9], #32
    ldp     \ta, \tb, [x10], #32
    .if \prepared
    udot    v0.4s, v4.16b, \va\().16b
    udot    v1.4s, v5.16b, \vb\().16b
    .else
    uabd    v4.16b, v4.16b, \va\().16b
    uabd    v5.16b, v5.16b, \vb\().16b
    udot    v0.4s, v4.16b, v4.16b
    udot    v1.4s, v5.16b, v5.16b
    .endif
    ldp     q6, q7, [x9], #32
    ldp     \ta, \tb, [x10], #32
    .if \prepared
    udot    v2.4s, v6.16b, \va\().16b
    udot    v3.4s, v7.16b, \vb\().16b
    .else
    uabd    v6.16b, v6.16b, \va\().16b
    uabd    v7.16b, v7.16b, \vb\().16b
    udot    v2.4s, v6.16b, v6.16b
    udot    v3.4s, v7.16b, v7.16b
    .endif
    subs    w11, w11, #1
    b.ne    .Lcandidate_block\@
    ldr     q4, [x9]
    ldr     \ta, [x10]
    .if \prepared
    udot    v0.4s, v4.16b, \va\().16b
    .else
    uabd    v4.16b, v4.16b, \va\().16b
    udot    v0.4s, v4.16b, v4.16b
    .endif
    finish_sum w11
    .if \prepared
    ldr     w10, [x5, w7, uxtw #2]
    add     w10, w10, w6
    sub     w11, w10, w11, lsl #1
    .endif
.endm

/* Helper callable from C: uint32_t knn5_exact_u8(const uint8_t *t, const uint8_t *q, const uint32_t *norms, uint32_t qnorm, uint32_t row); */
.global knn5_exact_u8
.hidden knn5_exact_u8
.type knn5_exact_u8, %function
knn5_exact_u8:
    mov     x9, x0
    mov     x10, x1
    zero_accumulators
    cbnz    x2, .Lex_prep
    mov     w11, #12
.Lex_raw_loop:
    ldp     q4, q5, [x9], #32
    ldp     q16, q17, [x10], #32
    uabd    v4.16b, v4.16b, v16.16b
    uabd    v5.16b, v5.16b, v17.16b
    udot    v0.4s, v4.16b, v4.16b
    udot    v1.4s, v5.16b, v5.16b
    ldp     q6, q7, [x9], #32
    ldp     q16, q17, [x10], #32
    uabd    v6.16b, v6.16b, v16.16b
    uabd    v7.16b, v7.16b, v17.16b
    udot    v2.4s, v6.16b, v6.16b
    udot    v3.4s, v7.16b, v7.16b
    subs    w11, w11, #1
    b.ne    .Lex_raw_loop
    ldr     q4, [x9]
    ldr     q16, [x10]
    uabd    v4.16b, v4.16b, v16.16b
    udot    v0.4s, v4.16b, v4.16b
    finish_sum w0
    ret
.Lex_prep:
    mov     w11, #12
.Lex_prep_loop:
    ldp     q4, q5, [x9], #32
    ldp     q16, q17, [x10], #32
    udot    v0.4s, v4.16b, v16.16b
    udot    v1.4s, v5.16b, v17.16b
    ldp     q6, q7, [x9], #32
    ldp     q16, q17, [x10], #32
    udot    v2.4s, v6.16b, v16.16b
    udot    v3.4s, v7.16b, v17.16b
    subs    w11, w11, #1
    b.ne    .Lex_prep_loop
    ldr     q4, [x9]
    ldr     q16, [x10]
    udot    v0.4s, v4.16b, v16.16b
    finish_sum w0
    ldr     w10, [x2, w4, uxtw #2]
    add     w10, w10, w3
    sub     w0, w10, w0, lsl #1
    ret
.size knn5_exact_u8, .-knn5_exact_u8

.macro add_range_u8 base_a, base_b, len_w
    cmp     \len_w, #64
    b.lo    .Lrng16\@
.Lrng64\@:
    ldp     q4, q5, [\base_a], #32
    ldp     q8, q9, [\base_b], #32
    uabd    v4.16b, v4.16b, v8.16b
    uabd    v5.16b, v5.16b, v9.16b
    udot    v0.4s, v4.16b, v4.16b
    udot    v1.4s, v5.16b, v5.16b
    ldp     q6, q7, [\base_a], #32
    ldp     q8, q9, [\base_b], #32
    uabd    v6.16b, v6.16b, v8.16b
    uabd    v7.16b, v7.16b, v9.16b
    udot    v2.4s, v6.16b, v6.16b
    udot    v3.4s, v7.16b, v7.16b
    sub     \len_w, \len_w, #64
    cmp     \len_w, #64
    b.hs    .Lrng64\@
.Lrng16\@:
    cbz     \len_w, .Lrng_done\@
.Lrng16_loop\@:
    ldr     q4, [\base_a], #16
    ldr     q8, [\base_b], #16
    uabd    v4.16b, v4.16b, v8.16b
    udot    v0.4s, v4.16b, v4.16b
    subs    \len_w, \len_w, #16
    b.ne    .Lrng16_loop\@
.Lrng_done\@:
.endm

.macro scan_band prepared
    ldr     w12, [x4, #16]
.Lband_row\@:
    add     x13, x0, x17
    prfm    pldl2keep, [x13, #(8 * 784)]
    prfm    pldl2keep, [x13, #(8 * 784 + 64)]
    prfm    pldl2keep, [x13, #(8 * 784 + 112)]
    zero_accumulators
    diff64  x13, 0, v16, v17, v18, v19
    diff64  x13, 64, v20, v21, v22, v23
    add     v8.4s, v0.4s, v1.4s
    add     v9.4s, v2.4s, v3.4s
    add     v8.4s, v8.4s, v9.4s
    addv    s8, v8.4s
    fmov    w11, s8
    cmp     w11, w12
    b.hs    .Lband_next\@
    diff64  x13, -64, v24, v25, v26, v27
    diff64  x13, 128, v28, v29, v30, v31
    .if \prepared
    finish_sum w11
    cmp     w11, w12
    b.hs    .Lband_next\@
    candidate_distance 1
    .else
    add     v8.4s, v0.4s, v1.4s
    add     v9.4s, v2.4s, v3.4s
    add     v8.4s, v8.4s, v9.4s
    addv    s8, v8.4s
    fmov    w11, s8
    cmp     w11, w12
    b.hs    .Lband_next\@
    mov     x9, x0
    mov     x10, x2
    sub     w11, w17, #64
    add_range_u8 x9, x10, w11
    add     x9, x13, #192
    add     x10, x2, x17
    add     x10, x10, #192
    mov     w11, #592
    sub     w11, w11, w17
    add_range_u8 x9, x10, w11
    finish_sum w11
    .endif
    cmp     w11, w12
    b.hs    .Lband_next\@
    rank_top5 w11, w7
    ldr     w12, [x4, #16]
.Lband_next\@:
    add     x0, x0, #784
    add     w7, w7, #1
    subs    w1, w1, #1
    b.ne    .Lband_row\@
    ldp     d8, d9, [sp], #16
    ret
.endm

.global knn5_scan_u8
.hidden knn5_scan_u8
.type knn5_scan_u8, %function
knn5_scan_u8:
    .cfi_startproc
    cbz     w1, .Lscan_u8_empty
    stp     d8, d9, [sp, #-16]!
    .cfi_def_cfa_offset 16
    .cfi_offset d8, -16
    .cfi_offset d9, -8
    uxtw    x17, w7
    mov     w7, #0
    add     x9, x2, x17
    ldp     q16, q17, [x9]
    ldp     q18, q19, [x9, #32]
    ldp     q20, q21, [x9, #64]
    ldp     q22, q23, [x9, #96]
    ldp     q24, q25, [x9, #-64]
    ldp     q26, q27, [x9, #-32]
    ldp     q28, q29, [x9, #128]
    ldp     q30, q31, [x9, #160]
    cbnz    x5, .Lband_prepared
    scan_band 0
.Lband_prepared:
    scan_band 1
.Lscan_u8_empty:
    ret
    .cfi_endproc
.size knn5_scan_u8, .-knn5_scan_u8

/* 1-query 2x2 UDOT dot-product filter:
 * uint32_t knn5_filter_p2_1q(const uint8_t *proj2, const uint32_t *norms2, uint32_t rows,
 *                            const uint8_t *qproj2, int32_t bias, uint16_t *hits);
 */
.global knn5_filter_p2_1q
.hidden knn5_filter_p2_1q
.type knn5_filter_p2_1q, %function
knn5_filter_p2_1q:
    mov     x13, x5
    cbz     w2, .Lfp2_1_done
    ldp     q16, q17, [x3]
    ldp     q18, q19, [x3, #32]
    ldp     q20, q21, [x3, #64]
    ldp     q22, q23, [x3, #96]
    ldp     q24, q25, [x3, #128]
    ldp     q26, q27, [x3, #160]
    ldr     q28, [x3, #192]
    mov     w12, #0
.Lfp2_1_row:
    zero_accumulators
    dot64   x0, 0, v16, v17, v18, v19
    dot64   x0, 64, v20, v21, v22, v23
    dot64   x0, 128, v24, v25, v26, v27
    ldr     q4, [x0, #192]
    udot    v0.4s, v4.16b, v28.16b
    ldr     w10, [x1], #4
    finish_sum w11
    sub     w10, w10, w11, lsl #1
    cmp     w10, w4
    b.ge    .Lfp2_1_next
    strh    w12, [x13], #2
.Lfp2_1_next:
    add     x0, x0, #208
    add     w12, w12, #1
    subs    w2, w2, #1
    b.ne    .Lfp2_1_row
.Lfp2_1_done:
    sub     x0, x13, x5
    lsr     x0, x0, #1
    ret
.size knn5_filter_p2_1q, .-knn5_filter_p2_1q

/* 4q x 4t 2x2 UDOT dot-product filter (rows must be multiple of 4):
 * uint32_t knn5_filter_p2_4q4t(const uint8_t *proj2, const uint32_t *norms2, uint32_t rows4,
 *                              const uint8_t *qproj2, const int32_t *biases4, uint16_t *hits);
 */
.global knn5_filter_p2_4q4t
.hidden knn5_filter_p2_4q4t
.type knn5_filter_p2_4q4t, %function
knn5_filter_p2_4q4t:
    .cfi_startproc
    mov     x13, x5
    cbz     w2, .Lfp2_4_empty
    str     d8, [sp, #-16]!
    .cfi_def_cfa_offset 16
    .cfi_offset d8, -16
    ldr     q8, [x4]
    add     x6, x0, #208
    add     x7, x0, #416
    add     x8, x0, #624
    add     x9, x3, #208
    add     x10, x3, #416
    add     x11, x3, #624
    mov     w12, #0
.Lfp2_4_loop:
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0
    .set off, 0
    .rept 13
    ldr     q0, [x3, #off]
    ldr     q1, [x9, #off]
    ldr     q2, [x10, #off]
    ldr     q3, [x11, #off]
    ldr     q4, [x0, #off]
    ldr     q5, [x6, #off]
    udot    v16.4s, v4.16b, v0.16b
    udot    v17.4s, v4.16b, v1.16b
    udot    v18.4s, v4.16b, v2.16b
    udot    v19.4s, v4.16b, v3.16b
    ldr     q6, [x7, #off]
    ldr     q7, [x8, #off]
    udot    v20.4s, v5.16b, v0.16b
    udot    v21.4s, v5.16b, v1.16b
    udot    v22.4s, v5.16b, v2.16b
    udot    v23.4s, v5.16b, v3.16b
    udot    v24.4s, v6.16b, v0.16b
    udot    v25.4s, v6.16b, v1.16b
    udot    v26.4s, v6.16b, v2.16b
    udot    v27.4s, v6.16b, v3.16b
    udot    v28.4s, v7.16b, v0.16b
    udot    v29.4s, v7.16b, v1.16b
    udot    v30.4s, v7.16b, v2.16b
    udot    v31.4s, v7.16b, v3.16b
    .set off, off + 16
    .endr
    ldr     q4, [x1], #16
    addp    v16.4s, v16.4s, v17.4s
    addp    v18.4s, v18.4s, v19.4s
    addp    v16.4s, v16.4s, v18.4s
    dup     v0.4s, v4.s[0]
    shl     v16.4s, v16.4s, #1
    sub     v16.4s, v0.4s, v16.4s
    cmgt    v16.4s, v8.4s, v16.4s

    addp    v20.4s, v20.4s, v21.4s
    addp    v22.4s, v22.4s, v23.4s
    addp    v20.4s, v20.4s, v22.4s
    dup     v1.4s, v4.s[1]
    shl     v20.4s, v20.4s, #1
    sub     v20.4s, v1.4s, v20.4s
    cmgt    v20.4s, v8.4s, v20.4s

    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    dup     v2.4s, v4.s[2]
    shl     v24.4s, v24.4s, #1
    sub     v24.4s, v2.4s, v24.4s
    cmgt    v24.4s, v8.4s, v24.4s

    addp    v28.4s, v28.4s, v29.4s
    addp    v30.4s, v30.4s, v31.4s
    addp    v28.4s, v28.4s, v30.4s
    dup     v3.4s, v4.s[3]
    shl     v28.4s, v28.4s, #1
    sub     v28.4s, v3.4s, v28.4s
    cmgt    v28.4s, v8.4s, v28.4s

    uzp1    v0.8h, v16.8h, v20.8h
    uzp1    v1.8h, v24.8h, v28.8h
    uzp1    v0.16b, v0.16b, v1.16b
    fmov    x14, d0
    mov     x15, v0.d[1]
    orr     x16, x14, x15
    cbz     x16, .Lfp2_4_next
    and     x14, x14, #0x0101010101010101
.Lfp2_4_lo:
    cbz     x14, .Lfp2_4_hi_start
    rbit    x16, x14
    clz     x16, x16
    lsr     w16, w16, #3
    add     w17, w16, w12, lsl #2
    strh    w17, [x13], #2
    sub     x16, x14, #1
    and     x14, x14, x16
    b       .Lfp2_4_lo
.Lfp2_4_hi_start:
    and     x15, x15, #0x0101010101010101
.Lfp2_4_hi:
    cbz     x15, .Lfp2_4_next
    rbit    x16, x15
    clz     x16, x16
    lsr     w16, w16, #3
    add     w16, w16, #8
    add     w17, w16, w12, lsl #2
    strh    w17, [x13], #2
    sub     x16, x15, #1
    and     x15, x15, x16
    b       .Lfp2_4_hi
.Lfp2_4_next:
    add     x0, x0, #832
    add     x6, x6, #832
    add     x7, x7, #832
    add     x8, x8, #832
    add     w12, w12, #4
    subs    w2, w2, #1
    b.ne    .Lfp2_4_loop
    ldr     d8, [sp], #16
.Lfp2_4_empty:
    sub     x0, x13, x5
    lsr     x0, x0, #1
    ret
    .cfi_endproc
.size knn5_filter_p2_4q4t, .-knn5_filter_p2_4q4t

/* Fused 2x2 (208B) + 4x4 (64B) projections and both exact squared norms:
 * void knn5_project_u8_both(const uint8_t *images, uint32_t rows,
 *                           uint8_t *proj2, uint32_t *norms2,
 *                           uint8_t *proj4, uint32_t *norms4);
 */
.global knn5_project_u8_both
.hidden knn5_project_u8_both
.type knn5_project_u8_both, %function
knn5_project_u8_both:
    cbz     w1, .Lpb_done
    movi    v18.16b, #0
.Lpb_row:
    movi    v16.4s, #0
    movi    v17.2s, #0
    mov     w6, #7
.Lpb_quad:
    /* Top pair of image rows (56 bytes) */
    ldr     q0, [x0]
    ldur    q1, [x0, #12]
    ldur    q2, [x0, #28]
    ldur    q3, [x0, #40]
    uaddlp  v0.8h, v0.16b
    uaddlp  v1.8h, v1.16b
    uadalp  v0.8h, v2.16b
    uadalp  v1.8h, v3.16b
    shrn    v6.8b, v0.8h, #2
    shrn    v7.8b, v1.8h, #2
    str     d6, [x2]
    stur    d7, [x2, #6]
    ext     v5.8b, v7.8b, v18.8b, #2
    ins     v6.d[1], v5.d[0]
    udot    v16.4s, v6.16b, v6.16b
    /* Bottom pair of image rows (56 bytes) */
    ldur    q2, [x0, #56]
    ldur    q3, [x0, #68]
    ldur    q4, [x0, #84]
    ldur    q5, [x0, #96]
    uaddlp  v2.8h, v2.16b
    uaddlp  v3.8h, v3.16b
    uadalp  v2.8h, v4.16b
    uadalp  v3.8h, v5.16b
    shrn    v6.8b, v2.8h, #2
    shrn    v7.8b, v3.8h, #2
    stur    d6, [x2, #14]
    stur    d7, [x2, #20]
    ext     v5.8b, v7.8b, v18.8b, #2
    ins     v6.d[1], v5.d[0]
    udot    v16.4s, v6.16b, v6.16b
    /* Exact 4x4 sums -> floor(s4 / 16) -> 7 bytes */
    add     v0.8h, v0.8h, v2.8h
    add     v1.8h, v1.8h, v3.8h
    addp    v0.8h, v0.8h, v1.8h
    shrn    v0.8b, v0.8h, #4
    ext     v1.8b, v0.8b, v18.8b, #5
    ins     v0.s[1], v1.s[0]
    str     d0, [x4]
    udot    v17.2s, v0.8b, v0.8b
    add     x0, x0, #112
    add     x2, x2, #28
    add     x4, x4, #7
    subs    w6, w6, #1
    b.ne    .Lpb_quad
    /* Pad proj2 (12 zero bytes) */
    stp     wzr, wzr, [x2]
    str     wzr, [x2, #8]
    add     x2, x2, #12
    addv    s16, v16.4s
    fmov    w7, s16
    str     w7, [x3], #4
    /* Pad proj4 (15 zero bytes at offsets 49..63) */
    stur    xzr, [x4]
    stur    xzr, [x4, #7]
    add     x4, x4, #15
    addp    v17.2s, v17.2s, v17.2s
    fmov    w7, s17
    str     w7, [x5], #4
    subs    w1, w1, #1
    b.ne    .Lpb_row
.Lpb_done:
    ret
.size knn5_project_u8_both, .-knn5_project_u8_both

/* 4q x 4t 4x4 (64B) UDOT filter (rows must be multiple of 4):
 * uint32_t knn5_filter_p4_4q4t(const uint8_t *proj4, const uint32_t *norms4, uint32_t rows4,
 *                              const uint8_t *qproj4, const int32_t *biases4, uint16_t *hits);
 */
.global knn5_filter_p4_4q4t
.hidden knn5_filter_p4_4q4t
.type knn5_filter_p4_4q4t, %function
knn5_filter_p4_4q4t:
    .cfi_startproc
    mov     x13, x5
    cbz     w2, .Lfp4_4_empty
    str     d8, [sp, #-16]!
    .cfi_def_cfa_offset 16
    .cfi_offset d8, -16
    ldr     q8, [x4]
    add     x6, x0, #64
    add     x7, x0, #128
    add     x8, x0, #192
    add     x9, x3, #64
    add     x10, x3, #128
    add     x11, x3, #192
    mov     w12, #0
.Lfp4_4_loop:
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0
    .set off, 0
    .rept 4
    ldr     q0, [x3, #off]
    ldr     q1, [x9, #off]
    ldr     q2, [x10, #off]
    ldr     q3, [x11, #off]
    ldr     q4, [x0, #off]
    ldr     q5, [x6, #off]
    udot    v16.4s, v4.16b, v0.16b
    udot    v17.4s, v4.16b, v1.16b
    udot    v18.4s, v4.16b, v2.16b
    udot    v19.4s, v4.16b, v3.16b
    ldr     q6, [x7, #off]
    ldr     q7, [x8, #off]
    udot    v20.4s, v5.16b, v0.16b
    udot    v21.4s, v5.16b, v1.16b
    udot    v22.4s, v5.16b, v2.16b
    udot    v23.4s, v5.16b, v3.16b
    udot    v24.4s, v6.16b, v0.16b
    udot    v25.4s, v6.16b, v1.16b
    udot    v26.4s, v6.16b, v2.16b
    udot    v27.4s, v6.16b, v3.16b
    udot    v28.4s, v7.16b, v0.16b
    udot    v29.4s, v7.16b, v1.16b
    udot    v30.4s, v7.16b, v2.16b
    udot    v31.4s, v7.16b, v3.16b
    .set off, off + 16
    .endr
    ldr     q4, [x1], #16
    addp    v16.4s, v16.4s, v17.4s
    addp    v18.4s, v18.4s, v19.4s
    addp    v16.4s, v16.4s, v18.4s
    dup     v0.4s, v4.s[0]
    shl     v16.4s, v16.4s, #1
    sub     v16.4s, v0.4s, v16.4s
    cmgt    v16.4s, v8.4s, v16.4s

    addp    v20.4s, v20.4s, v21.4s
    addp    v22.4s, v22.4s, v23.4s
    addp    v20.4s, v20.4s, v22.4s
    dup     v1.4s, v4.s[1]
    shl     v20.4s, v20.4s, #1
    sub     v20.4s, v1.4s, v20.4s
    cmgt    v20.4s, v8.4s, v20.4s

    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    dup     v2.4s, v4.s[2]
    shl     v24.4s, v24.4s, #1
    sub     v24.4s, v2.4s, v24.4s
    cmgt    v24.4s, v8.4s, v24.4s

    addp    v28.4s, v28.4s, v29.4s
    addp    v30.4s, v30.4s, v31.4s
    addp    v28.4s, v28.4s, v30.4s
    dup     v3.4s, v4.s[3]
    shl     v28.4s, v28.4s, #1
    sub     v28.4s, v3.4s, v28.4s
    cmgt    v28.4s, v8.4s, v28.4s

    uzp1    v0.8h, v16.8h, v20.8h
    uzp1    v1.8h, v24.8h, v28.8h
    uzp1    v0.16b, v0.16b, v1.16b
    fmov    x14, d0
    mov     x15, v0.d[1]
    orr     x16, x14, x15
    cbz     x16, .Lfp4_4_next
    and     x14, x14, #0x0101010101010101
.Lfp4_4_lo:
    cbz     x14, .Lfp4_4_hi_start
    rbit    x16, x14
    clz     x16, x16
    lsr     w16, w16, #3
    add     w17, w16, w12, lsl #2
    strh    w17, [x13], #2
    sub     x16, x14, #1
    and     x14, x14, x16
    b       .Lfp4_4_lo
.Lfp4_4_hi_start:
    and     x15, x15, #0x0101010101010101
.Lfp4_4_hi:
    cbz     x15, .Lfp4_4_next
    rbit    x16, x15
    clz     x16, x16
    lsr     w16, w16, #3
    add     w16, w16, #8
    add     w17, w16, w12, lsl #2
    strh    w17, [x13], #2
    sub     x16, x15, #1
    and     x15, x15, x16
    b       .Lfp4_4_hi
.Lfp4_4_next:
    add     x0, x0, #256
    add     x6, x6, #256
    add     x7, x7, #256
    add     x8, x8, #256
    add     w12, w12, #4
    subs    w2, w2, #1
    b.ne    .Lfp4_4_loop
    ldr     d8, [sp], #16
.Lfp4_4_empty:
    sub     x0, x13, x5
    lsr     x0, x0, #1
    ret
    .cfi_endproc
.size knn5_filter_p4_4q4t, .-knn5_filter_p4_4q4t

/* Single P2 UDOT check on a row list for 1 query:
 * uint32_t knn5_filter_p2_list(const uint8_t *proj2, const uint32_t *norms2,
 *                              const uint16_t *cand, uint32_t n_cand,
 *                              const uint8_t *qproj2, int32_t bias, uint16_t *out);
 */
.global knn5_filter_p2_list
.hidden knn5_filter_p2_list
.type knn5_filter_p2_list, %function
knn5_filter_p2_list:
    mov     x13, x6
    cbz     w3, .Lfp2l_done
    ldp     q16, q17, [x4]
    ldp     q18, q19, [x4, #32]
    ldp     q20, q21, [x4, #64]
    ldp     q22, q23, [x4, #96]
    ldp     q24, q25, [x4, #128]
    ldp     q26, q27, [x4, #160]
    ldr     q28, [x4, #192]
    mov     w14, #208
.Lfp2l_loop:
    ldrh    w12, [x2], #2
    umull   x9, w12, w14
    add     x9, x0, x9
    zero_accumulators
    dot64   x9, 0, v16, v17, v18, v19
    dot64   x9, 64, v20, v21, v22, v23
    dot64   x9, 128, v24, v25, v26, v27
    ldr     q4, [x9, #192]
    udot    v0.4s, v4.16b, v28.16b
    ldr     w10, [x1, w12, uxtw #2]
    finish_sum w11
    sub     w10, w10, w11, lsl #1
    cmp     w10, w5
    b.ge    .Lfp2l_next
    strh    w12, [x13], #2
.Lfp2l_next:
    subs    w3, w3, #1
    b.ne    .Lfp2l_loop
.Lfp2l_done:
    sub     x0, x13, x6
    lsr     x0, x0, #1
    ret
.size knn5_filter_p2_list, .-knn5_filter_p2_list

/* Direct 4q x 1t P4 filter with branchless per-query list append (all 4 queries pinned in v16..v31!):
 * void knn5_filter_p4_4q1t_bl(const uint8_t *proj4, const uint32_t *norms4, uint32_t rows,
 *                             const uint8_t *qproj4, const int32_t *biases4,
 *                             uint16_t *h0, uint16_t *h1, uint16_t *h2, uint16_t *h3,
 *                             uint32_t *counts4);
 */
.global knn5_filter_p4_4q1t_bl
.hidden knn5_filter_p4_4q1t_bl
.type knn5_filter_p4_4q1t_bl, %function
knn5_filter_p4_4q1t_bl:
    .cfi_startproc
    ldp     x8, x9, [sp]
    stp     d8, d9, [sp, #-16]!
    .cfi_def_cfa_offset 16
    .cfi_offset d8, -16
    .cfi_offset d9, -8
    mov     x10, x5
    mov     x11, x6
    mov     x12, x7
    mov     x13, x8
    cbz     w2, .Lp4bl_done
    ldr     q8, [x4]
    ldp     q16, q17, [x3]
    ldp     q18, q19, [x3, #32]
    ldp     q20, q21, [x3, #64]
    ldp     q22, q23, [x3, #96]
    ldp     q24, q25, [x3, #128]
    ldp     q26, q27, [x3, #160]
    ldp     q28, q29, [x3, #192]
    ldp     q30, q31, [x3, #224]
    mov     w14, #0
.Lp4bl_row:
    ldp     q4, q5, [x0]
    ldp     q6, q7, [x0, #32]
    add     x0, x0, #64
    zero_accumulators
    udot    v0.4s, v4.16b, v16.16b
    udot    v1.4s, v4.16b, v20.16b
    udot    v2.4s, v4.16b, v24.16b
    udot    v3.4s, v4.16b, v28.16b
    udot    v0.4s, v5.16b, v17.16b
    udot    v1.4s, v5.16b, v21.16b
    udot    v2.4s, v5.16b, v25.16b
    udot    v3.4s, v5.16b, v29.16b
    udot    v0.4s, v6.16b, v18.16b
    udot    v1.4s, v6.16b, v22.16b
    udot    v2.4s, v6.16b, v26.16b
    udot    v3.4s, v6.16b, v30.16b
    udot    v0.4s, v7.16b, v19.16b
    udot    v1.4s, v7.16b, v23.16b
    udot    v2.4s, v7.16b, v27.16b
    udot    v3.4s, v7.16b, v31.16b
    ld1r    {v4.4s}, [x1], #4
    addp    v0.4s, v0.4s, v1.4s
    addp    v2.4s, v2.4s, v3.4s
    addp    v0.4s, v0.4s, v2.4s
    shl     v0.4s, v0.4s, #1
    sub     v0.4s, v4.4s, v0.4s
    cmgt    v0.4s, v8.4s, v0.4s
    shrn    v0.4h, v0.4s, #16
    fmov    x15, d0
    strh    w14, [x10]
    ubfx    x16, x15, #0, #1
    add     x10, x10, x16, lsl #1
    strh    w14, [x11]
    ubfx    x16, x15, #16, #1
    add     x11, x11, x16, lsl #1
    strh    w14, [x12]
    ubfx    x16, x15, #32, #1
    add     x12, x12, x16, lsl #1
    strh    w14, [x13]
    ubfx    x16, x15, #48, #1
    add     x13, x13, x16, lsl #1
    add     w14, w14, #1
    subs    w2, w2, #1
    b.ne    .Lp4bl_row
.Lp4bl_done:
    sub     x10, x10, x5
    lsr     w10, w10, #1
    sub     x11, x11, x6
    lsr     w11, w11, #1
    sub     x12, x12, x7
    lsr     w12, w12, #1
    sub     x13, x13, x8
    lsr     w13, w13, #1
    stp     w10, w11, [x9]
    stp     w12, w13, [x9, #8]
    ldp     d8, d9, [sp], #16
    ret
    .cfi_endproc
.size knn5_filter_p4_4q1t_bl, .-knn5_filter_p4_4q1t_bl


.text
.p2align 4
.global knn5_project_u8_box
.hidden knn5_project_u8_box
.type knn5_project_u8_box, %function
knn5_project_u8_box:
    cbz     w1, .Lpbox_done
.Lpbox_row:
    add     x4, x0, #56
    movi    v16.4s, #0
    .rept 6
    ldur    q0, [x4, #6]
    ldur    q1, [x4, #34]
    ldur    q2, [x4, #62]
    ldur    q3, [x4, #90]
    uaddlp  v0.8h, v0.16b
    uaddlp  v2.8h, v2.16b
    uadalp  v0.8h, v1.16b
    uadalp  v2.8h, v3.16b
    shrn    v0.8b, v0.8h, #2
    shrn2   v0.16b, v2.8h, #2
    str     q0, [x2], #16
    udot    v16.4s, v0.16b, v0.16b
    add     x4, x4, #112
    .endr
    addv    s16, v16.4s
    fmov    w5, s16
    str     w5, [x3], #4
    add     x0, x0, #784
    subs    w1, w1, #1
    b.ne    .Lpbox_row
.Lpbox_done:
    ret
.size knn5_project_u8_box, .-knn5_project_u8_box

.global knn5_filter_box_1q
.hidden knn5_filter_box_1q
.type knn5_filter_box_1q, %function
knn5_filter_box_1q:
    mov     x13, x5
    cbz     w2, .Lfb1_done
    ldr     q16, [x3, #0]
    ldr     q17, [x3, #16]
    ldr     q18, [x3, #32]
    ldr     q19, [x3, #48]
    ldr     q20, [x3, #64]
    ldr     q21, [x3, #80]
    mov     w12, #0
.Lfb1_row:
    zero_accumulators
    ldr     q4, [x0, #0]
    udot    v0.4s, v4.16b, v16.16b
    ldr     q4, [x0, #16]
    udot    v1.4s, v4.16b, v17.16b
    ldr     q4, [x0, #32]
    udot    v2.4s, v4.16b, v18.16b
    ldr     q4, [x0, #48]
    udot    v3.4s, v4.16b, v19.16b
    ldr     q4, [x0, #64]
    udot    v0.4s, v4.16b, v20.16b
    ldr     q4, [x0, #80]
    udot    v1.4s, v4.16b, v21.16b
    ldr     w10, [x1], #4
    finish_sum w11
    sub     w10, w10, w11, lsl #1
    cmp     w10, w4
    b.ge    .Lfb1_next
    strh    w12, [x13], #2
.Lfb1_next:
    add     x0, x0, #96
    add     w12, w12, #1
    subs    w2, w2, #1
    b.ne    .Lfb1_row
.Lfb1_done:
    sub     x0, x13, x5
    lsr     x0, x0, #1
    ret
.size knn5_filter_box_1q, .-knn5_filter_box_1q

.global knn5_filter_box_4q4t
.hidden knn5_filter_box_4q4t
.type knn5_filter_box_4q4t, %function
knn5_filter_box_4q4t:
    .cfi_startproc
    mov     x13, x5
    cbz     w2, .Lfb4_empty
    str     d8, [sp, #-16]!
    .cfi_def_cfa_offset 16
    .cfi_offset d8, -16
    ldr     q8, [x4]
    add     x6, x0, #96
    add     x7, x0, #192
    add     x8, x0, #288
    add     x9, x3, #96
    add     x10, x3, #192
    add     x11, x3, #288
    mov     w12, #0
.Lfb4_loop:
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0
    .set off, 0
    .rept 6
    ldr     q0, [x3, #off]
    ldr     q1, [x9, #off]
    ldr     q2, [x10, #off]
    ldr     q3, [x11, #off]
    ldr     q4, [x0, #off]
    ldr     q5, [x6, #off]
    udot    v16.4s, v4.16b, v0.16b
    udot    v17.4s, v4.16b, v1.16b
    udot    v18.4s, v4.16b, v2.16b
    udot    v19.4s, v4.16b, v3.16b
    ldr     q6, [x7, #off]
    ldr     q7, [x8, #off]
    udot    v20.4s, v5.16b, v0.16b
    udot    v21.4s, v5.16b, v1.16b
    udot    v22.4s, v5.16b, v2.16b
    udot    v23.4s, v5.16b, v3.16b
    udot    v24.4s, v6.16b, v0.16b
    udot    v25.4s, v6.16b, v1.16b
    udot    v26.4s, v6.16b, v2.16b
    udot    v27.4s, v6.16b, v3.16b
    udot    v28.4s, v7.16b, v0.16b
    udot    v29.4s, v7.16b, v1.16b
    udot    v30.4s, v7.16b, v2.16b
    udot    v31.4s, v7.16b, v3.16b
    .set off, off + 16
    .endr
    ldr     q4, [x1], #16
    addp    v16.4s, v16.4s, v17.4s
    addp    v18.4s, v18.4s, v19.4s
    addp    v16.4s, v16.4s, v18.4s
    dup     v0.4s, v4.s[0]
    shl     v16.4s, v16.4s, #1
    sub     v16.4s, v0.4s, v16.4s
    cmgt    v16.4s, v8.4s, v16.4s

    addp    v20.4s, v20.4s, v21.4s
    addp    v22.4s, v22.4s, v23.4s
    addp    v20.4s, v20.4s, v22.4s
    dup     v1.4s, v4.s[1]
    shl     v20.4s, v20.4s, #1
    sub     v20.4s, v1.4s, v20.4s
    cmgt    v20.4s, v8.4s, v20.4s

    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    dup     v2.4s, v4.s[2]
    shl     v24.4s, v24.4s, #1
    sub     v24.4s, v2.4s, v24.4s
    cmgt    v24.4s, v8.4s, v24.4s

    addp    v28.4s, v28.4s, v29.4s
    addp    v30.4s, v30.4s, v31.4s
    addp    v28.4s, v28.4s, v30.4s
    dup     v3.4s, v4.s[3]
    shl     v28.4s, v28.4s, #1
    sub     v28.4s, v3.4s, v28.4s
    cmgt    v28.4s, v8.4s, v28.4s

    uzp1    v0.8h, v16.8h, v20.8h
    uzp1    v1.8h, v24.8h, v28.8h
    uzp1    v0.16b, v0.16b, v1.16b
    fmov    x14, d0
    mov     x15, v0.d[1]
    orr     x16, x14, x15
    cbz     x16, .Lfb4_next
    and     x14, x14, #0x0101010101010101
.Lfb4_lo:
    cbz     x14, .Lfb4_hi_start
    rbit    x16, x14
    clz     x16, x16
    lsr     w16, w16, #3
    add     w17, w16, w12, lsl #2
    strh    w17, [x13], #2
    sub     x16, x14, #1
    and     x14, x14, x16
    b       .Lfb4_lo
.Lfb4_hi_start:
    and     x15, x15, #0x0101010101010101
.Lfb4_hi:
    cbz     x15, .Lfb4_next
    rbit    x16, x15
    clz     x16, x16
    lsr     w16, w16, #3
    add     w16, w16, #8
    add     w17, w16, w12, lsl #2
    strh    w17, [x13], #2
    sub     x16, x15, #1
    and     x15, x15, x16
    b       .Lfb4_hi
.Lfb4_next:
    add     x0, x0, #384
    add     x6, x6, #384
    add     x7, x7, #384
    add     x8, x8, #384
    add     w12, w12, #4
    subs    w2, w2, #1
    b.ne    .Lfb4_loop
    ldr     d8, [sp], #16
.Lfb4_empty:
    sub     x0, x13, x5
    lsr     x0, x0, #1
    ret
    .cfi_endproc
.size knn5_filter_box_4q4t, .-knn5_filter_box_4q4t
.section .note.GNU-stack,"",%progbits
