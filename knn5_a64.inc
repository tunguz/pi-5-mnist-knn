/* Update a sorted array of five distances and training indices. Distances
 * are an unsigned integer or the bits of a nonnegative IEEE float.
 * Scanning rows in order makes the lower index win equal distances.
 * x3 and x4 point to indices and distances. x13-x16 are scratch.
 */
.macro rank_top5 distance, row
    ldr     w15, [x4, #16]
    cmp     \distance, w15
    b.hs    .Lrank_done\@
    mov     x14, #16
.Lrank_shift\@:
    cbz     x14, .Lrank_store\@
    sub     x13, x14, #4
    ldr     w15, [x4, x13]
    cmp     \distance, w15
    b.hs    .Lrank_store\@
    ldr     w16, [x3, x13]
    str     w15, [x4, x14]
    str     w16, [x3, x14]
    mov     x14, x13
    b       .Lrank_shift\@
.Lrank_store\@:
    str     \distance, [x4, x14]
    str     \row, [x3, x14]
.Lrank_done\@:
.endm
