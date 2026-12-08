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
    cmp     w1, #16
    b.lo    .Llabel_tail
.Llabel_vec:
    ld1     {v1.16b}, [x0], #16
    umax    v0.16b, v0.16b, v1.16b
    sub     w1, w1, #16
    cmp     w1, #16
    b.hs    .Llabel_vec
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

.macro scan_rows prepared
.Lscan_row\@:
    zero_accumulators
    mov     x9, x2
    .rept 12
    ld1     {v4.16b-v7.16b}, [x0], #64
    ld1     {v16.16b-v19.16b}, [x9], #64
    .if \prepared
    udot    v0.4s, v4.16b, v16.16b
    udot    v1.4s, v5.16b, v17.16b
    udot    v2.4s, v6.16b, v18.16b
    udot    v3.4s, v7.16b, v19.16b
    .else
    uabd    v4.16b, v4.16b, v16.16b
    uabd    v5.16b, v5.16b, v17.16b
    uabd    v6.16b, v6.16b, v18.16b
    uabd    v7.16b, v7.16b, v19.16b
    udot    v0.4s, v4.16b, v4.16b
    udot    v1.4s, v5.16b, v5.16b
    udot    v2.4s, v6.16b, v6.16b
    udot    v3.4s, v7.16b, v7.16b
    .endif
    .endr
    ld1     {v4.16b}, [x0], #16
    ld1     {v16.16b}, [x9]
    .if \prepared
    udot    v0.4s, v4.16b, v16.16b
    .else
    uabd    v4.16b, v4.16b, v16.16b
    udot    v0.4s, v4.16b, v4.16b
    .endif
    finish_sum w8
    .if \prepared
    ldr     w10, [x5], #4
    add     w10, w10, w6
    sub     w8, w10, w8, lsl #1
    .endif
    rank_top5 w8, w7
    add     w7, w7, #1
    subs    w1, w1, #1
    b.ne    .Lscan_row\@
    ret
.endm

.global knn5_scan_u8
.type knn5_scan_u8, %function
/* Update a query's top five from a nonempty training block.
 * x0=train, w1=rows, x2=query, x3=indices, x4=squared distances,
 * x5=training norms or NULL, w6=query norm, w7=global row offset.
 */
knn5_scan_u8:
    cbnz    x5, .Lscan_prepared
    scan_rows 0
.Lscan_prepared:
    scan_rows 1
.size knn5_scan_u8, .-knn5_scan_u8

.section .note.GNU-stack,"",%progbits
