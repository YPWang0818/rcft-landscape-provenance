/* The sequence s_i = u^T (B D)^(i+1) x modulo p (see ranks.c), shared by the library and the stand-alone program terms_main.c. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

int ranks_terms(int64_t n, const int64_t *ptr, const int32_t *col, const uint32_t *val, const uint32_t *D, const uint32_t *u,
                uint32_t *x, uint64_t p, int64_t m, uint32_t *s, int threads) {
    if (p < 3 || p >= (1ULL << 31)) return 1;
    const uint64_t cap = UINT64_MAX / ((p - 1) * (p - 1)) - 1;
    const int64_t K = cap > (1 << 20) ? 1 << 20 : (int64_t)cap;
    uint32_t *y = malloc(sizeof(uint32_t) * (size_t)n), *z = malloc(sizeof(uint32_t) * (size_t)n);
    if (!y || !z) { free(y); free(z); return 2; }
    for (int64_t t = 0; t < m; t++) {
        uint64_t dot = 0;
        #pragma omp parallel num_threads(threads)
        {
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < n; i++) y[i] = (uint32_t)((uint64_t)D[i] * x[i] % p);
            uint64_t loc = 0;
            #pragma omp for schedule(dynamic, 256) nowait
            for (int64_t i = 0; i < n; i++) {
                uint64_t a = 0;
                for (int64_t k = ptr[i]; k < ptr[i + 1];) {
                    int64_t e = k + K < ptr[i + 1] ? k + K : ptr[i + 1];
                    for (; k < e; k++) a += (uint64_t)val[k] * y[col[k]];
                    a %= p;
                }
                z[i] = (uint32_t)a;
                loc = (loc + a * u[i]) % p;
            }
            #pragma omp critical
            dot = (dot + loc) % p;
        }
        s[t] = (uint32_t)dot;
        memcpy(x, z, sizeof(uint32_t) * (size_t)n);
    }
    free(y); free(z);
    return 0;
}
