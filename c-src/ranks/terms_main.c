/*
 * terms_main IN OUT THREADS: the terms of ranks_terms on another machine (no FLINT needed; voaclass/exotic/ranks.py: export_job, import_job).
 * IN:  int64 n, nnz, p, m; int64 ptr[n + 1]; int32 col[nnz]; uint32 val[nnz], D[n], u[n], x[n]
 * OUT: int64 done; uint32 x[n], s[done]; rewritten every 1000 terms, and a rerun continues from it.
 */
#include <stdio.h>
#include "terms.h"

static void rd(void *a, size_t w, int64_t k, FILE *f) {
    if (fread(a, w, (size_t)k, f) != (size_t)k) { fprintf(stderr, "short read\n"); exit(2); }
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    FILE *f = fopen(argv[1], "rb");
    int64_t h[4], done = 0;
    if (!f) return 1;
    rd(h, 8, 4, f);
    const int64_t n = h[0], nnz = h[1], p = h[2], m = h[3];
    int64_t *ptr = malloc(8 * (size_t)(n + 1));
    int32_t *col = malloc(4 * (size_t)nnz);
    uint32_t *val = malloc(4 * (size_t)nnz), *D = malloc(4 * (size_t)n), *u = malloc(4 * (size_t)n), *x = malloc(4 * (size_t)n);
    uint32_t *s = malloc(4 * (size_t)m);
    if (!ptr || !col || !val || !D || !u || !x || !s) return 1;
    rd(ptr, 8, n + 1, f); rd(col, 4, nnz, f); rd(val, 4, nnz, f); rd(D, 4, n, f); rd(u, 4, n, f); rd(x, 4, n, f);
    fclose(f);
    if ((f = fopen(argv[2], "rb"))) { rd(&done, 8, 1, f); rd(x, 4, n, f); rd(s, 4, done, f); fclose(f); }
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s.tmp", argv[2]);
    while (done < m) {
        int64_t k = m - done < 1000 ? m - done : 1000;
        if (ranks_terms(n, ptr, col, val, D, u, x, (uint64_t)p, k, s + done, atoi(argv[3]))) return 1;
        done += k;
        f = fopen(tmp, "wb");
        if (!f || fwrite(&done, 8, 1, f) != 1 || fwrite(x, 4, (size_t)n, f) != (size_t)n || fwrite(s, 4, (size_t)done, f) != (size_t)done || fclose(f)
            || rename(tmp, argv[2])) return 1;
        printf("%ld of %ld\n", (long)done, (long)m);
        fflush(stdout);
    }
    return 0;
}
