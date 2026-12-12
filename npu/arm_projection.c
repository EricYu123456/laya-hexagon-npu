/* Experimental CPU projection for the first FP32 Laya decision layer.
 * Sum a short FP16 dot product at a time, then accumulate those results in FP32.
 * The caller owns contiguous row-major inputs and output. See arm_head.py.
 */
#include <asm/hwcap.h>
#include <math.h>
#include <stddef.h>
#include <sys/auxv.h>
#include "kai/ukernels/matmul/matmul_clamp_f16_f16_f16p/kai_matmul_clamp_f16_f16_f16p32x1b_6x32_neon_mla.h"

enum { DEPTH = 128, WIDTH = 128, HEIGHT = 24 };

int laya_arm_available(void) {
    const unsigned long required = HWCAP_ASIMDHP | HWCAP_FPHP;
    return (getauxval(AT_HWCAP) & required) == required;
}

int laya_arm_project_128(size_t m, size_t n, size_t k, const __fp16 *lhs, const __fp16 *packed,
                         float *dst, int threads) {
    if (!lhs || !packed || !dst || !m || m > 0x7fffffff || !n || n % 32 || n > 3072 ||
        !k || k % DEPTH || k > 3072 || threads < 1 || threads > 64)
        return -1;
    #pragma omp parallel for collapse(2) schedule(static) num_threads(threads)
    for (size_t j = 0; j < n; j += WIDTH) {
        for (size_t i = 0; i < m; i += HEIGHT) {
            const size_t rows = m - i < HEIGHT ? m - i : HEIGHT;
            const size_t cols = n - j < WIDTH ? n - j : WIDTH;
            __fp16 partial[HEIGHT * WIDTH];
            float sum[HEIGHT * WIDTH] = {0};
            for (size_t a = 0; a < k; a += DEPTH) {
                const size_t panel = (a / DEPTH * n + j) * (DEPTH + 1);
                kai_run_matmul_clamp_f16_f16_f16p32x1b_6x32_neon_mla(
                    rows, cols, DEPTH, lhs + i * k + a, k * sizeof(*lhs), packed + panel,
                    partial, cols * sizeof(*partial), sizeof(*partial), -INFINITY, INFINITY);
                for (size_t s = 0; s < rows * cols; ++s)
                    sum[s] += (float)partial[s];
            }
            for (size_t r = 0; r < rows; ++r)
                for (size_t c = 0; c < cols; ++c)
                    dst[(i + r) * n + j + c] = sum[r * cols + c];
        }
    }
    return 0;
}
