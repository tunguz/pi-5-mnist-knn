#include "knn5.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>

extern bool knn5_labels_valid(const uint8_t *, uint32_t);
extern void knn5_norms_u8(const uint8_t *, uint32_t, uint32_t *);
extern int knn5_norms_f32(const float *, uint32_t, float *);
extern void knn5_scan_u8(const uint8_t *, uint32_t, const uint8_t *, uint32_t *, uint32_t *,
                        const uint32_t *, uint32_t, uint32_t);
extern void knn5_project_u8_box(const uint8_t *, uint32_t, uint8_t *, uint32_t *);
extern void knn5_project_u8_both(const uint8_t *, uint32_t, uint8_t *, uint32_t *, uint8_t *, uint32_t *);
extern uint32_t knn5_exact_u8(const uint8_t *, const uint8_t *, const uint32_t *, uint32_t, uint32_t);
extern uint32_t knn5_filter_box_1q(const uint8_t *, const uint32_t *, uint32_t, const uint8_t *, int32_t, uint16_t *);
extern uint32_t knn5_filter_box_4q4t(const uint8_t *, const uint32_t *, uint32_t, const uint8_t *, const int32_t *, uint16_t *);
extern uint32_t knn5_filter_p4_4q4t(const uint8_t *, const uint32_t *, uint32_t, const uint8_t *, const int32_t *, uint16_t *);
extern uint32_t knn5_filter_p2_list(const uint8_t *, const uint32_t *, const uint16_t *, uint32_t, const uint8_t *, int32_t, uint16_t *);
extern void knn5_filter_p4_4q1t_bl(const uint8_t *, const uint32_t *, uint32_t, const uint8_t *, const int32_t *,
                                   uint16_t *, uint16_t *, uint16_t *, uint16_t *, uint32_t *);
extern void knn5_scan_f32(const float *, uint32_t, const float *, uint32_t *, float *, uint32_t);
extern void knn5_scan_f32_single(const float *, uint32_t, const float *, uint32_t *, float *, uint32_t);
extern float knn5_exact_f32(const float *, const float *);
extern void knn5_project_f32_u8(const float *, uint32_t, float, float, uint8_t *, uint32_t *, float *);

enum { batch_size = 64, uint8_tile = 64, float32_tile = 128, projected_pixels = 96 };
enum { band_step = 16, band_groups = 8, first_band = 4, last_band = 32 };

static uint32_t min_rows(uint32_t remaining, uint32_t limit)
{
    return remaining < limit ? remaining : limit;
}

/* Leave space around a query's initial band for the next distance check. */
static uint32_t select_band(const void *query, bool floating)
{
    double energies[last_band + band_groups];
    for (uint32_t group = first_band; group < last_band + band_groups; ++group) {
        double energy = 0;
        for (uint32_t pixel = group * band_step; pixel < (group + 1) * band_step; ++pixel) {
            double value = floating ? ((const float *)query)[pixel] : ((const uint8_t *)query)[pixel];
            energy += value * value;
        }
        energies[group] = energy;
    }
    double energy = 0;
    for (uint32_t group = first_band; group < first_band + band_groups; ++group) {
        energy += energies[group];
    }
    double greatest = energy;
    uint32_t best = first_band;
    for (uint32_t group = first_band + 1; group <= last_band; ++group) {
        energy += energies[group + band_groups - 1] - energies[group - 1];
        if (energy > greatest) {
            greatest = energy;
            best = group;
        }
    }
    return best * band_step;
}

int knn5_mnist_fit(Knn5Uint8 *model, const uint8_t *images, const uint8_t *labels,
                   uint32_t count, uint32_t *norms)
{
    if (!model || !images || !labels || count < KNN5_NEIGHBORS ||
        !knn5_labels_valid(labels, count)) {
        return -1;
    }
    if (norms) {
        knn5_norms_u8(images, count, norms);
    }
    *model = (Knn5Uint8){images, labels, norms, count};
    return 0;
}

int knn5_mnist_prepare(Knn5Uint8 *model, uint32_t *norms)
{
    if (!model || !model->images || !norms || model->n_train < KNN5_NEIGHBORS) {
        return -1;
    }
    knn5_norms_u8(model->images, model->n_train, norms);
    model->norms = norms;
    return 0;
}

int knn5_mnist_fit_f32(Knn5Float32 *model, const float *images, const uint8_t *labels,
                       uint32_t count, float *norms)
{
    if (!model || !images || !labels || !norms || count < KNN5_NEIGHBORS ||
        !knn5_labels_valid(labels, count) || knn5_norms_f32(images, count, norms)) {
        return -1;
    }
    *model = (Knn5Float32){images, labels, norms, count};
    return 0;
}

static inline int32_t bias_u8(uint32_t cutoff, uint32_t qnorm_p, double scale, double slack)
{
    enum { cap = 0x20000000 };
    if (cutoff == UINT32_MAX) {
        return cap - (int32_t)qnorm_p;
    }
    double root; __asm__("fsqrt %d0, %d1" : "=w"(root) : "w"((double)cutoff)); double r = root * scale + slack;
    double sq = r * r;
    int32_t thr = sq >= (double)(cap - 1) ? cap : (int32_t)sq + 1;
    return thr - (int32_t)qnorm_p;
}

static inline void insert_top5_u8(uint32_t *idx, uint32_t *dst, uint32_t d, uint32_t row)
{
    if (d >= dst[4]) return;
    unsigned pos = 4;
    while (pos > 0 && d < dst[pos - 1]) {
        dst[pos] = dst[pos - 1];
        idx[pos] = idx[pos - 1];
        --pos;
    }
    dst[pos] = d;
    idx[pos] = row;
}

static void scan_u8_projected(const Knn5Uint8 *model, const uint8_t *queries,
                              uint32_t count, uint32_t *indices, uint32_t *distances)
{
    enum { p4_pixels = 64, mode = 1 };
    _Alignas(16) uint8_t q_p2[batch_size * projected_pixels];
    _Alignas(16) uint8_t t_p2[uint8_tile * projected_pixels];
    uint32_t q_n2[batch_size], t_n2[uint8_tile];
    uint32_t query_norms[batch_size];
    int32_t b2[batch_size];
    if (model->norms) {
        knn5_norms_u8(queries, count, query_norms);
    }
    /* Seed top-5 from first 5 rows so even tile 0 starts with a tight cutoff! */
    for (uint32_t q = 0; q < count; ++q) {
        const uint8_t *qp = queries + (size_t)q * KNN5_PIXELS;
        size_t slot = (size_t)q * KNN5_NEIGHBORS;
        for (uint32_t r = 0; r < KNN5_NEIGHBORS; ++r) {
            uint32_t d = knn5_exact_u8(model->images + (size_t)r * KNN5_PIXELS, qp,
                                       model->norms, model->norms ? query_norms[q] : 0, r);
            insert_top5_u8(indices + slot, distances + slot, d, r);
        }
    }
    if (mode == 0 || mode == 1) {
        uint16_t hits[uint8_tile * 4];
        knn5_project_u8_box(queries, count, q_p2, q_n2);
        for (uint32_t q = 0; q < count; ++q) {
            b2[q] = bias_u8(distances[(size_t)q * 5 + 4], q_n2[q], 0.5, 7.3484693283);
        }
        for (uint32_t first = KNN5_NEIGHBORS; first < model->n_train;) {
            uint32_t rows = min_rows(model->n_train - first, uint8_tile);
            const uint8_t *train = model->images + (size_t)first * KNN5_PIXELS;
            knn5_project_u8_box(train, rows, t_p2, t_n2);
            uint32_t q = 0;
            if (mode == 1) {
                uint32_t rows4 = rows >> 2;
                uint32_t rem = rows & 3u;
                for (; q + 4 <= count; q += 4) {
                    _Alignas(16) int32_t bv[4] = {b2[q], b2[q+1], b2[q+2], b2[q+3]};
                    uint32_t nh = knn5_filter_box_4q4t(t_p2, t_n2, rows4,
                                                      q_p2 + (size_t)q * projected_pixels, bv, hits);
                    for (uint32_t h = 0; h < nh; ++h) {
                        uint32_t code = hits[h];
                        uint32_t r = code >> 2;
                        uint32_t qq = q + (code & 3u);
                        size_t slot = (size_t)qq * 5;
                        uint32_t d = knn5_exact_u8(train + (size_t)r * KNN5_PIXELS,
                                                   queries + (size_t)qq * KNN5_PIXELS,
                                                   model->norms, model->norms ? query_norms[qq] : 0, first + r);
                        if (d < distances[slot + 4]) {
                            insert_top5_u8(indices + slot, distances + slot, d, first + r);
                            b2[qq] = bias_u8(distances[slot + 4], q_n2[qq], 0.5, 7.3484693283);
                        }
                    }
                    if (rem) {
                        uint32_t base = rows4 << 2;
                        for (uint32_t k = 0; k < 4; ++k) {
                            uint32_t qq = q + k;
                            size_t slot = (size_t)qq * 5;
                            uint32_t nt = knn5_filter_box_1q(t_p2 + (size_t)base * projected_pixels,
                                                            t_n2 + base, rem,
                                                            q_p2 + (size_t)qq * projected_pixels, b2[qq], hits);
                            for (uint32_t h = 0; h < nt; ++h) {
                                uint32_t r = base + hits[h];
                                uint32_t d = knn5_exact_u8(train + (size_t)r * KNN5_PIXELS,
                                                           queries + (size_t)qq * KNN5_PIXELS,
                                                           model->norms, model->norms ? query_norms[qq] : 0, first + r);
                                if (d < distances[slot + 4]) {
                                    insert_top5_u8(indices + slot, distances + slot, d, first + r);
                                    b2[qq] = bias_u8(distances[slot + 4], q_n2[qq], 0.5, 7.3484693283);
                                }
                            }
                        }
                    }
                }
            }
            for (; q < count; ++q) {
                size_t slot = (size_t)q * 5;
                uint32_t nh = knn5_filter_box_1q(t_p2, t_n2, rows,
                                                q_p2 + (size_t)q * projected_pixels, b2[q], hits);
                for (uint32_t h = 0; h < nh; ++h) {
                    uint32_t r = hits[h];
                    uint32_t d = knn5_exact_u8(train + (size_t)r * KNN5_PIXELS,
                                               queries + (size_t)q * KNN5_PIXELS,
                                               model->norms, model->norms ? query_norms[q] : 0, first + r);
                    if (d < distances[slot + 4]) {
                        insert_top5_u8(indices + slot, distances + slot, d, first + r);
                        b2[q] = bias_u8(distances[slot + 4], q_n2[q], 0.5, 7.3484693283);
                    }
                }
            }
            first += rows;
        }
        return;
    }
    /* mode 2: 4q4t p4 -> p2_list -> exact; mode 3: 4q1t_bl p4 -> p2_list -> exact */
    _Alignas(16) uint8_t q_p4[batch_size * p4_pixels];
    _Alignas(16) uint8_t t_p4[uint8_tile * p4_pixels];
    uint32_t q_n4[batch_size], t_n4[uint8_tile];
    int32_t b4[batch_size];
    uint16_t h_p4[4][uint8_tile + 1];
    uint16_t h_packed[uint8_tile * 4];
    uint16_t h_p2[uint8_tile];
    knn5_project_u8_both(queries, count, q_p2, q_n2, q_p4, q_n4);
    for (uint32_t q = 0; q < count; ++q) {
        uint32_t cut = distances[(size_t)q * 5 + 4];
        b2[q] = bias_u8(cut, q_n2[q], 0.5, 7.3484693283);
        b4[q] = bias_u8(cut, q_n4[q], 0.25, 6.5625);
    }
    for (uint32_t first = KNN5_NEIGHBORS; first < model->n_train;) {
        uint32_t rows = min_rows(model->n_train - first, uint8_tile);
        const uint8_t *train = model->images + (size_t)first * KNN5_PIXELS;
        knn5_project_u8_both(train, rows, t_p2, t_n2, t_p4, t_n4);
        uint32_t q = 0;
        for (; q + 4 <= count; q += 4) {
            _Alignas(16) int32_t bv4[4] = {b4[q], b4[q+1], b4[q+2], b4[q+3]};
            uint32_t cnt[4] = {0, 0, 0, 0};
            if (mode == 2) {
                uint32_t rows4 = rows >> 2;
                uint32_t nh = knn5_filter_p4_4q4t(t_p4, t_n4, rows4,
                                                  q_p4 + (size_t)q * p4_pixels, bv4, h_packed);
                for (uint32_t h = 0; h < nh; ++h) {
                    uint32_t code = h_packed[h];
                    uint32_t k = code & 3u;
                    h_p4[k][cnt[k]++] = (uint16_t)(code >> 2);
                }
                for (uint32_t r = rows4 << 2; r < rows; ++r) {
                    for (uint32_t k = 0; k < 4; ++k) h_p4[k][cnt[k]++] = (uint16_t)r;
                }
            } else {
                knn5_filter_p4_4q1t_bl(t_p4, t_n4, rows, q_p4 + (size_t)q * p4_pixels, bv4,
                                       h_p4[0], h_p4[1], h_p4[2], h_p4[3], cnt);
            }
            for (uint32_t k = 0; k < 4; ++k) {
                uint32_t qq = q + k;
                size_t slot = (size_t)qq * 5;
                uint32_t n2 = knn5_filter_p2_list(t_p2, t_n2, h_p4[k], cnt[k],
                                                  q_p2 + (size_t)qq * projected_pixels, b2[qq], h_p2);
                for (uint32_t h = 0; h < n2; ++h) {
                    uint32_t r = h_p2[h];
                    uint32_t d = knn5_exact_u8(train + (size_t)r * KNN5_PIXELS,
                                               queries + (size_t)qq * KNN5_PIXELS,
                                               model->norms, model->norms ? query_norms[qq] : 0, first + r);
                    if (d < distances[slot + 4]) {
                        insert_top5_u8(indices + slot, distances + slot, d, first + r);
                        uint32_t cut = distances[slot + 4];
                        b2[qq] = bias_u8(cut, q_n2[qq], 0.5, 7.3484693283);
                        b4[qq] = bias_u8(cut, q_n4[qq], 0.25, 6.5625);
                    }
                }
            }
        }
        for (; q < count; ++q) {
            size_t slot = (size_t)q * 5;
            uint32_t nh = knn5_filter_box_1q(t_p2, t_n2, rows,
                                            q_p2 + (size_t)q * projected_pixels, b2[q], h_p2);
            for (uint32_t h = 0; h < nh; ++h) {
                uint32_t r = h_p2[h];
                uint32_t d = knn5_exact_u8(train + (size_t)r * KNN5_PIXELS,
                                           queries + (size_t)q * KNN5_PIXELS,
                                           model->norms, model->norms ? query_norms[q] : 0, first + r);
                if (d < distances[slot + 4]) {
                    insert_top5_u8(indices + slot, distances + slot, d, first + r);
                    b2[q] = bias_u8(distances[slot + 4], q_n2[q], 0.5, 7.3484693283);
                }
            }
        }
        first += rows;
    }
}

static void neighbors_u8_batch(const Knn5Uint8 *model, const uint8_t *queries,
                               uint32_t count, uint32_t *indices, uint32_t *distances)
{
    for (size_t i = 0; i < (size_t)count * KNN5_NEIGHBORS; ++i) {
        indices[i] = UINT32_MAX;
        distances[i] = UINT32_MAX;
    }
    if (count >= 8) {
        scan_u8_projected(model, queries, count, indices, distances);
        return;
    }
    for (uint32_t query = 0; query < count; ++query) {
        size_t slot = (size_t)query * KNN5_NEIGHBORS;
        const uint8_t *pixels = queries + (size_t)query * KNN5_PIXELS;
        uint32_t query_norm = 0;
        if (model->norms) {
            knn5_norms_u8(pixels, 1, &query_norm);
        }
        knn5_scan_u8(model->images, model->n_train, pixels, indices + slot,
                     distances + slot, model->norms, query_norm, select_band(pixels, false));
    }
}

int knn5_mnist_neighbors_fitted(const Knn5Uint8 *model, const uint8_t *query,
                                 uint32_t *indices, uint32_t *distances)
{
    if (!model || !model->images || model->n_train < KNN5_NEIGHBORS ||
        !query || !indices || !distances) {
        return -1;
    }
    neighbors_u8_batch(model, query, 1, indices, distances);
    return 0;
}

int knn5_mnist_neighbors(const uint8_t *train, uint32_t count, const uint8_t *query,
                          uint32_t *indices, uint32_t *distances)
{
    Knn5Uint8 model = {train, NULL, NULL, count};
    return knn5_mnist_neighbors_fitted(&model, query, indices, distances);
}

static inline double fsqrt_d_f32(double x)
{
    double r;
    __asm__("fsqrt %d0, %d1" : "=w"(r) : "w"(x));
    return r;
}

static inline int32_t f32_u8_bias(float cutoff, uint32_t qn, double scale_d)
{
    enum { cap = 0x20000000 };
    if (!isfinite(cutoff) || cutoff < 1e-30f) return cap - (int32_t)qn;
    double r = fsqrt_d_f32((double)cutoff) * (scale_d * 0.500005) + 9.8077569301;
    double sq = r * r;
    int32_t thr = sq >= (double)(cap - 1) ? cap : (int32_t)sq + 1;
    return thr - (int32_t)qn;
}

static inline void insert_top5_f32(uint32_t *idx, float *dst, float d, uint32_t row)
{
    union { float f; uint32_t u; } du = {d}, cu = {dst[4]};
    if (du.u >= cu.u) return;
    unsigned pos = 4;
    while (pos > 0) {
        union { float f; uint32_t u; } pu = {dst[pos - 1]};
        if (du.u >= pu.u) break;
        dst[pos] = dst[pos - 1];
        idx[pos] = idx[pos - 1];
        --pos;
    }
    dst[pos] = d;
    idx[pos] = row;
}

static inline bool compute_mul(float lo, float hi, float *mul_out, double *scale_out)
{
    double span = (double)hi - (double)lo;
    if (!(span > 1e-30) || !isfinite(span) || span > 1e30) return false;
    float mul = (float)(254.99 / (4.0 * span));
    if (!(mul > 0.0f) || !isfinite(mul)) return false;
    *mul_out = mul;
    *scale_out = 4.0 * (double)mul;
    return true;
}

static void neighbors_f32_chunk(const Knn5Float32 *model, const float *queries,
                                uint32_t count, uint32_t *indices, float *distances)
{
    enum { f_tile = 64, p_stride = 96 };
    if (count < 8) {
        for (uint32_t first = 0; first < model->n_train;) {
            uint32_t rows = min_rows(model->n_train - first, f_tile);
            const float *train = model->images + (size_t)first * KNN5_PIXELS;
            for (uint32_t q = 0; q < count; ++q) {
                size_t slot = (size_t)q * 5;
                knn5_scan_f32(train, rows, queries + (size_t)q * KNN5_PIXELS,
                              indices + slot, distances + slot, first);
            }
            first += rows;
        }
        return;
    }
    for (uint32_t q = 0; q < count; ++q) {
        const float *qp = queries + (size_t)q * KNN5_PIXELS;
        size_t slot = (size_t)q * 5;
        for (uint32_t r = 0; r < 5; ++r) {
            float d = knn5_exact_f32(model->images + (size_t)r * KNN5_PIXELS, qp);
            insert_top5_f32(indices + slot, distances + slot, d, r);
        }
    }
    _Alignas(16) uint8_t q_p[batch_size * p_stride];
    _Alignas(16) uint8_t t_p[f_tile * p_stride];
    uint32_t q_n[batch_size], t_n[f_tile];
    int32_t bias[batch_size];
    uint16_t hits[f_tile * 4];
    float qmm[2] = {INFINITY, -INFINITY};
    knn5_project_f32_u8(queries, count, 0.0f, 1.0f, q_p, q_n, qmm);
    float lo = qmm[0], hi = qmm[1];
    float mul = 0.0f;
    double scale_d = 0.0;
    bool ok = compute_mul(lo, hi, &mul, &scale_d);
    if (ok) {
        float tmp[2] = {lo, hi};
        knn5_project_f32_u8(queries, count, lo, mul, q_p, q_n, tmp);
        for (uint32_t q = 0; q < count; ++q) {
            bias[q] = f32_u8_bias(distances[(size_t)q * 5 + 4], q_n[q], scale_d);
        }
    }
    for (uint32_t first = 5; first < model->n_train;) {
        uint32_t rows = min_rows(model->n_train - first, f_tile);
        const float *train = model->images + (size_t)first * KNN5_PIXELS;
        if (!ok) {
            for (uint32_t q = 0; q < count; ++q) {
                size_t slot = (size_t)q * 5;
                knn5_scan_f32(train, rows, queries + (size_t)q * KNN5_PIXELS,
                              indices + slot, distances + slot, first);
            }
            first += rows;
            continue;
        }
        float tmm[2] = {lo, hi};
        knn5_project_f32_u8(train, rows, lo, mul, t_p, t_n, tmm);
        if (tmm[0] < lo || tmm[1] > hi) {
            lo = tmm[0] < lo ? tmm[0] : lo;
            hi = tmm[1] > hi ? tmm[1] : hi;
            ok = compute_mul(lo, hi, &mul, &scale_d);
            if (!ok) {
                for (uint32_t q = 0; q < count; ++q) {
                    size_t slot = (size_t)q * 5;
                    knn5_scan_f32(train, rows, queries + (size_t)q * KNN5_PIXELS,
                                  indices + slot, distances + slot, first);
                }
                first += rows;
                continue;
            }
            float tmp[2] = {lo, hi};
            knn5_project_f32_u8(queries, count, lo, mul, q_p, q_n, tmp);
            knn5_project_f32_u8(train, rows, lo, mul, t_p, t_n, tmp);
            for (uint32_t q = 0; q < count; ++q) {
                bias[q] = f32_u8_bias(distances[(size_t)q * 5 + 4], q_n[q], scale_d);
            }
        }
        uint32_t rows4 = rows >> 2;
        uint32_t rem = rows & 3u;
        uint32_t q = 0;
        for (; q + 4 <= count; q += 4) {
            _Alignas(16) int32_t bv[4] = {bias[q], bias[q+1], bias[q+2], bias[q+3]};
            uint32_t nh = knn5_filter_box_4q4t(t_p, t_n, rows4, q_p + (size_t)q * p_stride, bv, hits);
            for (uint32_t h = 0; h < nh; ++h) {
                uint32_t code = hits[h];
                uint32_t r = code >> 2;
                uint32_t qq = q + (code & 3u);
                size_t slot = (size_t)qq * 5;
                float d = knn5_exact_f32(train + (size_t)r * KNN5_PIXELS,
                                         queries + (size_t)qq * KNN5_PIXELS);
                union { float f; uint32_t u; } du = {d}, cu = {distances[slot + 4]};
                if (du.u < cu.u) {
                    insert_top5_f32(indices + slot, distances + slot, d, first + r);
                    bias[qq] = f32_u8_bias(distances[slot + 4], q_n[qq], scale_d);
                }
            }
            if (rem) {
                uint32_t base = rows4 << 2;
                for (uint32_t k = 0; k < 4; ++k) {
                    uint32_t qq = q + k;
                    size_t slot = (size_t)qq * 5;
                    uint32_t nt = knn5_filter_box_1q(t_p + (size_t)base * p_stride, t_n + base, rem,
                                              q_p + (size_t)qq * p_stride, bias[qq], hits);
                    for (uint32_t h = 0; h < nt; ++h) {
                        uint32_t r = base + hits[h];
                        float d = knn5_exact_f32(train + (size_t)r * KNN5_PIXELS,
                                                 queries + (size_t)qq * KNN5_PIXELS);
                        union { float f; uint32_t u; } du = {d}, cu = {distances[slot + 4]};
                        if (du.u < cu.u) {
                            insert_top5_f32(indices + slot, distances + slot, d, first + r);
                            bias[qq] = f32_u8_bias(distances[slot + 4], q_n[qq], scale_d);
                        }
                    }
                }
            }
        }
        for (; q < count; ++q) {
            size_t slot = (size_t)q * 5;
            uint32_t nh = knn5_filter_box_1q(t_p, t_n, rows, q_p + (size_t)q * p_stride, bias[q], hits);
            for (uint32_t h = 0; h < nh; ++h) {
                uint32_t r = hits[h];
                float d = knn5_exact_f32(train + (size_t)r * KNN5_PIXELS,
                                         queries + (size_t)q * KNN5_PIXELS);
                union { float f; uint32_t u; } du = {d}, cu = {distances[slot + 4]};
                if (du.u < cu.u) {
                    insert_top5_f32(indices + slot, distances + slot, d, first + r);
                    bias[q] = f32_u8_bias(distances[slot + 4], q_n[q], scale_d);
                }
            }
        }
        first += rows;
    }
}

int knn5_mnist_neighbors_f32(const Knn5Float32 *model, const float *queries,
                             uint32_t count, uint32_t *indices, float *distances)
{
    if (!model || !model->images || model->n_train < KNN5_NEIGHBORS ||
        (count && (!queries || !indices || !distances))) {
        return -1;
    }
    if (!count) {
        return 0;
    }
    for (uint32_t query = 0; query < count; ++query) {
        float query_norm;
        if (knn5_norms_f32(queries + (size_t)query * KNN5_PIXELS, 1, &query_norm)) {
            return -1;
        }
        size_t slot = (size_t)query * KNN5_NEIGHBORS;
        for (unsigned k = 0; k < KNN5_NEIGHBORS; ++k) {
            indices[slot + k] = UINT32_MAX;
            distances[slot + k] = INFINITY;
        }
    }
    if (count == 1) {
        uint32_t band = select_band(queries, true) * sizeof(float);
        knn5_scan_f32_single(model->images, model->n_train, queries, indices, distances, band);
        return isfinite(distances[KNN5_NEIGHBORS - 1]) ? 0 : -1;
    }
    for (uint32_t first_q = 0; first_q < count;) {
        uint32_t qn = min_rows(count - first_q, batch_size);
        neighbors_f32_chunk(model, queries + (size_t)first_q * KNN5_PIXELS, qn,
                            indices + (size_t)first_q * 5, distances + (size_t)first_q * 5);
        first_q += qn;
    }
    for (uint32_t query = 0; query < count; ++query) {
        if (!isfinite(distances[(size_t)query * KNN5_NEIGHBORS + KNN5_NEIGHBORS - 1])) {
            return -1;
        }
    }
    return 0;
}

static int vote(const uint8_t *labels, const uint32_t *indices,
                uint32_t rows, uint8_t *predictions)
{
    for (uint32_t query = 0; query < rows; ++query) {
        uint8_t counts[KNN5_CLASSES] = {0};
        for (unsigned k = 0; k < KNN5_NEIGHBORS; ++k) {
            uint8_t label = labels[*indices++];
            if (label >= KNN5_CLASSES) {
                return -1;
            }
            ++counts[label];
        }
        uint8_t winner = 0;
        for (uint8_t label = 1; label < KNN5_CLASSES; ++label) {
            if (counts[label] > counts[winner]) {
                winner = label;
            }
        }
        predictions[query] = winner;
    }
    return 0;
}

int knn5_mnist_predict_fitted(const Knn5Uint8 *model, const uint8_t *queries,
                               uint32_t count, uint8_t *predictions)
{
    if (!model || !model->images || !model->labels || model->n_train < KNN5_NEIGHBORS ||
        (count && (!queries || !predictions))) {
        return -1;
    }
    uint32_t indices[batch_size * KNN5_NEIGHBORS], distances[batch_size * KNN5_NEIGHBORS];
    for (uint32_t first = 0; first < count;) {
        uint32_t rows = min_rows(count - first, batch_size);
        neighbors_u8_batch(model, queries + (size_t)first * KNN5_PIXELS, rows, indices, distances);
        if (vote(model->labels, indices, rows, predictions + first)) {
            return -1;
        }
        first += rows;
    }
    return 0;
}

int knn5_mnist_predict(const uint8_t *train, uint32_t n_train, const uint8_t *labels,
                       const uint8_t *queries, uint32_t n_queries, uint8_t *predictions)
{
    Knn5Uint8 model = {train, labels, NULL, n_train};
    return knn5_mnist_predict_fitted(&model, queries, n_queries, predictions);
}

int knn5_mnist_predict_f32(const Knn5Float32 *model, const float *queries,
                           uint32_t count, uint8_t *predictions)
{
    if (!model || !model->images || !model->labels || model->n_train < KNN5_NEIGHBORS ||
        (count && (!queries || !predictions))) {
        return -1;
    }
    uint32_t indices[batch_size * KNN5_NEIGHBORS];
    float distances[batch_size * KNN5_NEIGHBORS];
    for (uint32_t first = 0; first < count;) {
        uint32_t rows = min_rows(count - first, batch_size);
        if (knn5_mnist_neighbors_f32(model, queries + (size_t)first * KNN5_PIXELS,
                                    rows, indices, distances) ||
            vote(model->labels, indices, rows, predictions + first)) {
            return -1;
        }
        first += rows;
    }
    return 0;
}
