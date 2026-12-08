#include "knn5.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>

extern bool knn5_labels_valid(const uint8_t *, uint32_t);
extern void knn5_norms_u8(const uint8_t *, uint32_t, uint32_t *);
extern int knn5_norms_f32(const float *, uint32_t, float *);
extern void knn5_scan_u8(const uint8_t *, uint32_t, const uint8_t *, uint32_t *, uint32_t *,
                        const uint32_t *, uint32_t, uint32_t);
extern void knn5_project_u8(const uint8_t *, uint32_t, uint8_t *);
extern void knn5_scan_u8_projected(const uint8_t *, uint32_t, const uint8_t *,
                                  uint32_t *, uint32_t *, const uint32_t *,
                                  uint32_t, uint32_t, const uint8_t *, const uint8_t *);
extern void knn5_scan_f32(const float *, uint32_t, const float *, uint32_t *, float *, uint32_t);
extern void knn5_scan_f32_single(const float *, uint32_t, const float *, uint32_t *, float *, uint32_t);

enum { batch_size = 64, uint8_tile = 512, float32_tile = 128, projected_pixels = 208 };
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

static void scan_u8_projected(const Knn5Uint8 *model, const uint8_t *queries,
                              uint32_t count, uint32_t *indices, uint32_t *distances)
{
    _Alignas(16) uint8_t query_projections[batch_size * projected_pixels];
    _Alignas(16) uint8_t projections[uint8_tile * projected_pixels];
    uint32_t query_norms[batch_size];
    if (model->norms) {
        knn5_norms_u8(queries, count, query_norms);
    }
    knn5_project_u8(queries, count, query_projections);
    for (uint32_t first = 0; first < model->n_train;) {
        uint32_t rows = min_rows(model->n_train - first, uint8_tile);
        const uint8_t *train = model->images + (size_t)first * KNN5_PIXELS;
        const uint32_t *norms = model->norms ? model->norms + first : NULL;
        knn5_project_u8(train, rows, projections);
        for (uint32_t query = 0; query < count; ++query) {
            size_t slot = (size_t)query * KNN5_NEIGHBORS;
            knn5_scan_u8_projected(train, rows, queries + (size_t)query * KNN5_PIXELS,
                                   indices + slot, distances + slot, norms,
                                   norms ? query_norms[query] : 0, first, projections,
                                   query_projections + (size_t)query * projected_pixels);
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
    for (uint32_t first = 0; first < model->n_train;) {
        uint32_t rows = min_rows(model->n_train - first, float32_tile);
        const float *train = model->images + (size_t)first * KNN5_PIXELS;
        for (uint32_t query = 0; query < count; ++query) {
            size_t slot = (size_t)query * KNN5_NEIGHBORS;
            knn5_scan_f32(train, rows, queries + (size_t)query * KNN5_PIXELS,
                          indices + slot, distances + slot, first);
        }
        first += rows;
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
