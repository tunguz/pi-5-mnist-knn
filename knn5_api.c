#include "knn5.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>

extern bool knn5_labels_valid(const uint8_t *, uint32_t);
extern void knn5_norms_u8(const uint8_t *, uint32_t, uint32_t *);
extern int knn5_norms_f32(const float *, uint32_t, float *);
extern void knn5_scan_u8(const uint8_t *, uint32_t, const uint8_t *, uint32_t *, uint32_t *,
                        const uint32_t *, uint32_t, uint32_t);
extern void knn5_scan_f32(const float *, uint32_t, const float *, uint32_t *, float *, uint32_t);

enum { batch_size = 64, uint8_tile = 512, float32_tile = 128 };

static uint32_t min_rows(uint32_t remaining, uint32_t limit)
{
    return remaining < limit ? remaining : limit;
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

static void neighbors_u8_batch(const Knn5Uint8 *model, const uint8_t *queries,
                               uint32_t count, uint32_t *indices, uint32_t *distances)
{
    uint32_t query_norms[batch_size] = {0};
    if (model->norms) {
        knn5_norms_u8(queries, count, query_norms);
    }
    for (size_t i = 0; i < (size_t)count * KNN5_NEIGHBORS; ++i) {
        indices[i] = UINT32_MAX;
        distances[i] = UINT32_MAX;
    }
    const uint32_t tile = count == 1 ? model->n_train : uint8_tile;
    for (uint32_t first = 0; first < model->n_train;) {
        uint32_t rows = min_rows(model->n_train - first, tile);
        const uint8_t *train = model->images + (size_t)first * KNN5_PIXELS;
        const uint32_t *norms = model->norms ? model->norms + first : NULL;
        for (uint32_t query = 0; query < count; ++query) {
            size_t slot = (size_t)query * KNN5_NEIGHBORS;
            knn5_scan_u8(train, rows, queries + (size_t)query * KNN5_PIXELS,
                         indices + slot, distances + slot, norms, query_norms[query], first);
        }
        first += rows;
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
    const uint32_t tile = count == 1 ? model->n_train : float32_tile;
    for (uint32_t first = 0; first < model->n_train;) {
        uint32_t rows = min_rows(model->n_train - first, tile);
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
