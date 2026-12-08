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

.global knn5_scan_f32
.type knn5_scan_f32, %function
/* Update a query's top five from a nonempty training block.
 * x0=train, w1=rows, x2=query, x3=indices, x4=squared distances,
 * w5=global row offset. Nonfinite distances cannot enter the top five.
 */
knn5_scan_f32:
    mov     w7, w5
.Lfloat_scan_row:
    zero_float_accumulators
    mov     x9, x2
    mov     w10, #7
.Lfloat_scan_group:
    .rept 7
    ld1     {v4.4s-v7.4s}, [x0], #64
    ld1     {v16.4s-v19.4s}, [x9], #64
    fsub    v4.4s, v4.4s, v16.4s
    fsub    v5.4s, v5.4s, v17.4s
    fsub    v6.4s, v6.4s, v18.4s
    fsub    v7.4s, v7.4s, v19.4s
    accumulate_float
    .endr
    subs    w10, w10, #1
    b.ne    .Lfloat_scan_group
    finish_float w8
    rank_top5 w8, w7
    add     w7, w7, #1
    subs    w1, w1, #1
    b.ne    .Lfloat_scan_row
    ret
.size knn5_scan_f32, .-knn5_scan_f32

.section .note.GNU-stack,"",%progbits
