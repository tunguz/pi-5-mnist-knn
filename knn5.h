#ifndef PI5_MNIST_KNN5_H
#define PI5_MNIST_KNN5_H

#include <stdint.h>

enum { KNN5_PIXELS = 784, KNN5_NEIGHBORS = 5, KNN5_CLASSES = 10 };

/* Fitted models borrow the buffers, which must remain alive and immutable. */
typedef struct {
    const uint8_t *images;
    const uint8_t *labels;
    const uint32_t *norms;
    uint32_t n_train;
} Knn5Uint8;

typedef struct {
    const float *images;
    const uint8_t *labels;
    const float *norms;
    uint32_t n_train;
} Knn5Float32;

/* Inputs are contiguous rows of 784 pixels with labels in 0..9.
 * Fit publishes the model after successful validation. Float32 requires
 * a writable norms buffer. Uint8 accepts NULL for zero-copy fit and can
 * attach caller-provided norms separately. Do not prepare during queries.
 */
int knn5_mnist_fit(Knn5Uint8 *, const uint8_t *, const uint8_t *, uint32_t, uint32_t *);
int knn5_mnist_prepare(Knn5Uint8 *, uint32_t *);
int knn5_mnist_fit_f32(Knn5Float32 *, const float *, const uint8_t *, uint32_t, float *);

/* Distances are squared. Equal distances favor lower training indices;
 * uniform-vote ties favor the lower digit. Float32 output arrays have
 * five entries per query. Valid calls return 0, invalid calls return -1.
 */
int knn5_mnist_neighbors(const uint8_t *, uint32_t, const uint8_t *, uint32_t *, uint32_t *);
int knn5_mnist_neighbors_fitted(const Knn5Uint8 *, const uint8_t *, uint32_t *, uint32_t *);
int knn5_mnist_predict(const uint8_t *, uint32_t, const uint8_t *, const uint8_t *, uint32_t, uint8_t *);
int knn5_mnist_predict_fitted(const Knn5Uint8 *, const uint8_t *, uint32_t, uint8_t *);
int knn5_mnist_neighbors_f32(const Knn5Float32 *, const float *, uint32_t, uint32_t *, float *);
int knn5_mnist_predict_f32(const Knn5Float32 *, const float *, uint32_t, uint8_t *);
void knn5_mnist_expand_f32(const uint8_t *, uint32_t, const float *, float *);

#endif
