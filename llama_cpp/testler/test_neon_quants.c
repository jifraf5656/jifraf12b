// Runs the NEON branches of quantize_row_q8_h128 and ggml_vec_dot_q3_h128_q8_h128 (code copied unchanged from quants.c)
// on x86 through the scalar intrinsic emulation in neon_emu.h, and checks them against the reference.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "neon_emu.h"
#define GGML_CPU_FP16_TO_FP32(x) _cvtsh_ss(x)
#define UNUSED(x) (void)(x)
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define quantize_row_q8_h128 emu_quantize_row_q8_h128
#define ggml_vec_dot_q3_h128_q8_h128 emu_vec_dot_q3_h128_q8_h128
void ggml_fwht_128(float * x);   // only in the generic branch
#define __ARM_NEON 1
#define __aarch64__ 1
#include "quants_q3h.inc"
#undef __ARM_NEON
#undef __aarch64__

static float randn(void) { float u = (rand() + 1.0f) / (RAND_MAX + 2.0f), v = (rand() + 1.0f) / (RAND_MAX + 2.0f); return sqrtf(-2*logf(u))*cosf(6.2831853f*v); }

int main(void) {
    srand(7);
    int fails = 0, nq = 0, nd = 0; double maxe = 0;
    const int ns[] = {128, 256, 1024, 2048, 5632, 8192};
    for (int in = 0; in < 6; ++in) for (int rep = 0; rep < 10; ++rep) {
        const int n = ns[in];
        float * x = malloc(n*sizeof(float)), * w = malloc(n*sizeof(float));
        for (int i = 0; i < n; ++i) { x[i] = randn()*(rep % 3 ? 1.0f : 0.01f); w[i] = 0.05f*randn(); }
        if (rep == 4) for (int i = 0; i < n; ++i) x[i] = 0;
        const size_t sa = ggml_row_size(GGML_TYPE_Q8_H128, n), sw = ggml_row_size(GGML_TYPE_Q3_H128, n);
        char * a = malloc(sa), * ar = malloc(sa), * wq = malloc(sw);
        emu_quantize_row_q8_h128(x, a, n);
        ggml_get_type_traits(GGML_TYPE_Q8_H128)->from_float_ref(x, ar, n);
        if (memcmp(a, ar, sa)) { printf("FAIL quantize n=%d rep=%d\n", n, rep); ++fails; }
        ++nq;
        ggml_quantize_chunk(GGML_TYPE_Q3_H128, w, wq, 0, 1, n, NULL);
        float s; emu_vec_dot_q3_h128_q8_h128(n, &s, 0, wq, 0, a, 0, 1);
        // exact
        const block_q3_h128 * X = (const block_q3_h128 *) wq; const block_q8_h128 * Y = (const block_q8_h128 *) a;
        double e = 0, sc = 0;
        for (int b = 0; b < n/128; ++b) {
            long long is = 0;
            for (int i = 0; i < 128; ++i) {
                int q = ((X[b].ql[i % 32] >> (2*(i/32))) & 3) | (((X[b].qh[i % 16] >> (i/16)) & 1) << 2);
                is += (long long) (q - X[b].z) * Y[b].qs[i];
            }
            double t = (double) _cvtsh_ss(X[b].d) * Y[b].d * (double) is; e += t; sc += fabs(t);
        }
        double err = fabs(s - e) / (sc + 1e-12); if (err > maxe) maxe = err;
        if (err > 1e-6) { printf("FAIL vec_dot n=%d rep=%d %g vs %g\n", n, rep, s, e); ++fails; }
        ++nd;
        free(x); free(w); free(a); free(ar); free(wq);
    }
    printf("NEON (emulated) quantize_row_q8_h128 bit-identical to ref: %d/%d rows; vec_dot vs exact: %d rows, max err/sum|terms| %.2e\n", nq - fails, nq, nd, maxe);
    printf(fails ? "FAILED\n" : "ALL OK\n");
    return fails != 0;
}
