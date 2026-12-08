/* AArch64 NEON float32 norms and direct squared Euclidean search. */
.arch armv8-a
#include "knn5_a64.inc"
.text
.p2align 4

.global knn5_mnist_expand_f32
.type knn5_mnist_expand_f32, %function
/* Expand uint8 pixels through a caller-provided normalized float table. */
knn5_mnist_expand_f32:
    cbz     w1, .Lexpand_done
.Lexpand_byte:
    ldrb    w4, [x0], #1
    ldr     w4, [x2, w4, uxtw #2]
    str     w4, [x3], #4
    subs    w1, w1, #1
    b.ne    .Lexpand_byte
.Lexpand_done:
    ret
.size knn5_mnist_expand_f32, .-knn5_mnist_expand_f32

.macro zero_float_accumulators
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
.endm

.macro accumulate_float
    fmla    v0.4s, v4.4s, v4.4s
    fmla    v1.4s, v5.4s, v5.4s
    fmla    v2.4s, v6.4s, v6.4s
    fmla    v3.4s, v7.4s, v7.4s
.endm

.macro finish_float result
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    fmov    \result, s0
.endm

.global knn5_norms_f32
.type knn5_norms_f32, %function
/* Return -1 for a nonfinite squared norm. */
knn5_norms_f32:
    cbz     w1, .Lfloat_norms_ok
    movz    w11, #0x7f80, lsl #16
.Lfloat_norm_row:
    zero_float_accumulators
    mov     w10, #7
.Lfloat_norm_group:
    .rept 7
    ld1     {v4.4s-v7.4s}, [x0], #64
    accumulate_float
    .endr
    subs    w10, w10, #1
    b.ne    .Lfloat_norm_group
    finish_float w8
    cmp     w8, w11
    b.hs    .Lfloat_norms_invalid
    str     w8, [x2], #4
    subs    w1, w1, #1
    b.ne    .Lfloat_norm_row
.Lfloat_norms_ok:
    mov     w0, #0
    ret
.Lfloat_norms_invalid:
    mov     w0, #-1
    ret
.size knn5_norms_f32, .-knn5_norms_f32

.macro float_diff64 base, offset, a, b, c, d
    ldp     q4, q5, [\base, #(\offset)]
    ldp     q6, q7, [\base, #(\offset + 32)]
    fsub    v4.4s, v4.4s, \a\().4s
    fsub    v5.4s, v5.4s, \b\().4s
    fsub    v6.4s, v6.4s, \c\().4s
    fsub    v7.4s, v7.4s, \d\().4s
    accumulate_float
.endm

.macro float_diff64_load offset
    ldp     q16, q17, [x6, #(\offset)]
    ldp     q18, q19, [x6, #(\offset + 32)]
    float_diff64 x11, \offset, v16, v17, v18, v19
.endm

.macro exact_float_distance
    zero_float_accumulators
    mov     x9, x2
    mov     x11, x0
    mov     w10, #7
.Lfloat_scan_group\@:
    .rept 7
    ld1     {v4.4s-v7.4s}, [x11], #64
    ld1     {v16.4s-v19.4s}, [x9], #64
    fsub    v4.4s, v4.4s, v16.4s
    fsub    v5.4s, v5.4s, v17.4s
    fsub    v6.4s, v6.4s, v18.4s
    fsub    v7.4s, v7.4s, v19.4s
    accumulate_float
    .endr
    subs    w10, w10, #1
    b.ne    .Lfloat_scan_group\@
    finish_float w8
.endm

.macro partial_float_distance
    fadd    v16.4s, v0.4s, v1.4s
    fadd    v17.4s, v2.4s, v3.4s
    fadd    v16.4s, v16.4s, v17.4s
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s16, v16.2s
    fmov    w8, s16
.endm

.global knn5_scan_f32
.type knn5_scan_f32, %function
/* Test a lower bound from the middle of each row. The subset uses the
 * same four accumulators and reduction as the full sum, so omitting
 * nonnegative terms can only decrease the computed distance.
 * x0=train, w1=rows, x2=query, x3=indices, x4=squared distances,
 * w5=global row offset. Nonfinite distances cannot enter the top five.
 */
knn5_scan_f32:
    mov     w7, w5
    add     x6, x2, #896
    ldp     q20, q21, [x6, #384]
    ldp     q22, q23, [x6, #416]
    ldp     q24, q25, [x6, #448]
    ldp     q26, q27, [x6, #480]
    ldp     q28, q29, [x6, #512]
    ldp     q30, q31, [x6, #544]
    ldr     w12, [x4, #16]
.Lfloat_scan_row:
    zero_float_accumulators
    add     x11, x0, #896
    .set center, 256
    .rept 2
    float_diff64_load center
    .set center, center + 64
    .endr
    float_diff64 x11, 384, v20, v21, v22, v23
    float_diff64 x11, 448, v24, v25, v26, v27
    float_diff64 x11, 512, v28, v29, v30, v31
    .set center, 576
    .rept 7
    float_diff64_load center
    .set center, center + 64
    .endr
    partial_float_distance
    cmp     w8, w12
    b.hs    .Lfloat_next_row
    /* Extend rightward only, preserving the original FMA order. */
    add     x11, x11, #1024
    add     x6, x6, #1024
    .set edge, 0
    .rept 9
    float_diff64_load edge
    .set edge, edge + 64
    .endr
    sub     x6, x6, #1024
    partial_float_distance
    cmp     w8, w12
    b.hs    .Lfloat_next_row

    /* Recompute survivors in the original summation order so the
     * returned distances and float32 tie handling are unchanged.
     */
    exact_float_distance
    cmp     w8, w12
    b.hs    .Lfloat_next_row
    rank_top5 w8, w7
    ldr     w12, [x4, #16]
.Lfloat_next_row:
    add     x0, x0, #3136
    add     w7, w7, #1
    subs    w1, w1, #1
    b.ne    .Lfloat_scan_row
    ret
.size knn5_scan_f32, .-knn5_scan_f32

/* A single query can choose its first band by pixel energy. Retest
 * only candidates that pass both bounds with the original summation.
 */
.global knn5_scan_f32_single
.type knn5_scan_f32_single, %function
knn5_scan_f32_single:
    uxtw    x17, w5
    add     x6, x2, x17
    mov     w7, #0
    ldp     q20, q21, [x6]
    ldp     q22, q23, [x6, #32]
    ldp     q24, q25, [x6, #64]
    ldp     q26, q27, [x6, #96]
    ldp     q28, q29, [x6, #128]
    ldp     q30, q31, [x6, #160]
    ldr     w12, [x4, #16]
.Lfloat_band_row:
    zero_float_accumulators
    add     x11, x0, x17
    .set ahead, (4 * 3136)
    .rept 5
    prfm    pldl1keep, [x11, #ahead]
    .set ahead, ahead + 112
    .endr
    float_diff64 x11, 0, v20, v21, v22, v23
    float_diff64 x11, 64, v24, v25, v26, v27
    float_diff64 x11, 128, v28, v29, v30, v31
    .set band, 192
    .rept 5
    float_diff64_load band
    .set band, band + 64
    .endr
    partial_float_distance
    cmp     w8, w12
    b.hs    .Lfloat_band_next

    add     x11, x11, #1024
    add     x6, x6, #1024
    .set band, -512
    .rept 8
    float_diff64_load band
    .set band, band + 64
    .endr
    sub     x6, x6, #1024
    partial_float_distance
    cmp     w8, w12
    b.hs    .Lfloat_band_next
    exact_float_distance
    cmp     w8, w12
    b.hs    .Lfloat_band_next
    rank_top5 w8, w7
    ldr     w12, [x4, #16]
.Lfloat_band_next:
    add     x0, x0, #3136
    add     w7, w7, #1
    subs    w1, w1, #1
    b.ne    .Lfloat_band_row
    ret
.size knn5_scan_f32_single, .-knn5_scan_f32_single

.section .note.GNU-stack,"",%progbits
