/* AArch64 NEON dot-product kernels for 784-byte MNIST rows. */
.arch armv8.2-a+dotprod
#include "knn5_a64.inc"
.text
.p2align 4

.global knn5_labels_valid
.type knn5_labels_valid, %function
/* bool knn5_labels_valid(const uint8_t *labels, uint32_t n); */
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
.Llabel_tail:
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
.type knn5_norms_u8, %function
/* void knn5_norms_u8(const uint8_t *train, uint32_t rows, uint32_t *norms); */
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

/* Sum a block across four independent dot-product issue chains. */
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

/* A projected image holds 196 floored 2x2 means and 12 zero bytes. */
.global knn5_project_u8
.type knn5_project_u8, %function
knn5_project_u8:
    cbz     w1, .Lproject_done
.Lproject_row:
    mov     w3, #14
.Lproject_pair:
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
    add     x0, x0, #56
    add     x2, x2, #14
    subs    w3, w3, #1
    b.ne    .Lproject_pair
    stp     wzr, wzr, [x2]
    str     wzr, [x2, #8]
    add     x2, x2, #12
    subs    w1, w1, #1
    b.ne    .Lproject_row
.Lproject_done:
    ret
.size knn5_project_u8, .-knn5_project_u8

/* With integer projected pixels P and real 2x2 means M,
 * ||P(train)-P(query)|| <= ||M(train)-M(query)|| + sqrt(196)
 * and 2 ||M(train)-M(query)|| <= ||train-query|| by Cauchy-Schwarz.
 * The next integer above (sqrt(cutoff)/2 + 14)^2 is conservative,
 * including floating-point rounding in this threshold computation.
 */
.macro project_cutoff
    ldr     w12, [x4, #16]
    mov     w17, #-1
    cmp     w12, w17
    b.eq    .Lproject_cutoff_done\@
    ucvtf   d4, w12
    fsqrt   d4, d4
    fmov    d5, #0.5
    fmov    d6, #14.0
    fmadd   d4, d4, d5, d6
    fmul    d4, d4, d4
    fcvtzu  w17, d4
    add     w17, w17, #1
.Lproject_cutoff_done\@:
.endm

.macro candidate_distance prepared
    zero_accumulators
    mov     x9, x0
    mov     x10, x2
    mov     w11, #12
.Lcandidate_block\@:
    ldp     q4, q5, [x9], #32
    ldp     q8, q9, [x10], #32
    .if \prepared
    udot    v0.4s, v4.16b, v8.16b
    udot    v1.4s, v5.16b, v9.16b
    .else
    uabd    v4.16b, v4.16b, v8.16b
    uabd    v5.16b, v5.16b, v9.16b
    udot    v0.4s, v4.16b, v4.16b
    udot    v1.4s, v5.16b, v5.16b
    .endif
    ldp     q6, q7, [x9], #32
    ldp     q8, q9, [x10], #32
    .if \prepared
    udot    v2.4s, v6.16b, v8.16b
    udot    v3.4s, v7.16b, v9.16b
    .else
    uabd    v6.16b, v6.16b, v8.16b
    uabd    v7.16b, v7.16b, v9.16b
    udot    v2.4s, v6.16b, v6.16b
    udot    v3.4s, v7.16b, v7.16b
    .endif
    subs    w11, w11, #1
    b.ne    .Lcandidate_block\@
    ldr     q4, [x9]
    ldr     q8, [x10]
    .if \prepared
    udot    v0.4s, v4.16b, v8.16b
    .else
    uabd    v4.16b, v4.16b, v8.16b
    udot    v0.4s, v4.16b, v4.16b
    .endif
    finish_sum w11
    .if \prepared
    ldr     w10, [x5]
    add     w10, w10, w6
    sub     w11, w10, w11, lsl #1
    .endif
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
    finish_sum w11
    cmp     w11, w12
    b.hs    .Lband_next\@
    candidate_distance \prepared
    cmp     w11, w12
    b.hs    .Lband_next\@
    rank_top5 w11, w7
    ldr     w12, [x4, #16]
.Lband_next\@:
    add     x0, x0, #784
    .if \prepared
    add     x5, x5, #4
    .endif
    add     w7, w7, #1
    subs    w1, w1, #1
    b.ne    .Lband_row\@
    ldp     d8, d9, [sp], #16
    ret
.endm

.global knn5_scan_u8
.type knn5_scan_u8, %function
/* Scan an entire matrix for a single query. x0=train, w1=rows, x2=query,
 * x3=indices, x4=squared distances, x5=optional training norms, w6=query
 * norm, w7=first byte of the query's selected 128-pixel band.
 */
knn5_scan_u8:
    stp     d8, d9, [sp, #-16]!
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
.size knn5_scan_u8, .-knn5_scan_u8

.macro scan_projection prepared
    project_cutoff
.Lproj_scan_row\@:
    zero_accumulators
    diff64  x8, 0, v16, v17, v18, v19
    diff64  x8, 64, v20, v21, v22, v23
    diff64  x8, 128, v24, v25, v26, v27
    ldr     q4, [x8, #192]
    uabd    v4.16b, v4.16b, v28.16b
    udot    v0.4s, v4.16b, v4.16b
    finish_sum w11
    cmp     w11, w17
    b.hs    .Lproj_next\@
    candidate_distance \prepared
    cmp     w11, w12
    b.hs    .Lproj_next\@
    rank_top5 w11, w7
    project_cutoff
.Lproj_next\@:
    add     x0, x0, #784
    add     x8, x8, #208
    .if \prepared
    add     x5, x5, #4
    .endif
    add     w7, w7, #1
    subs    w1, w1, #1
    b.ne    .Lproj_scan_row\@
    ldp     d8, d9, [sp], #16
    ret
.endm

.global knn5_scan_u8_projected
.type knn5_scan_u8_projected, %function
/* x0=train, w1=rows, x2=query, x3=indices, x4=squared distances,
 * x5=optional training norms, w6=query norm, w7=first training index.
 * The training and query projection pointers are on the stack.
 */
knn5_scan_u8_projected:
    ldp     x8, x9, [sp]
    stp     d8, d9, [sp, #-16]!
    ldp     q16, q17, [x9]
    ldp     q18, q19, [x9, #32]
    ldp     q20, q21, [x9, #64]
    ldp     q22, q23, [x9, #96]
    ldp     q24, q25, [x9, #128]
    ldp     q26, q27, [x9, #160]
    ldr     q28, [x9, #192]
    cbnz    x5, .Lproj_prepared
    scan_projection 0
.Lproj_prepared:
    scan_projection 1
.size knn5_scan_u8_projected, .-knn5_scan_u8_projected

.section .note.GNU-stack,"",%progbits
