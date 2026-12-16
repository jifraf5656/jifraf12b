// Runs the NEON (dotprod) repacked Q3_H128 GEMV/GEMM kernels (code copied unchanged from repack.cpp) on x86 through
// the scalar intrinsic emulation in neon_emu.h, and checks them against an exact reference and the generic kernel.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <utility>
#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "neon_emu.h"
#define GGML_CPU_FP16_TO_FP32(x) _cvtsh_ss(x)
#define ggml_q3_h128_repack_kernel_name emu_kernel_name
#define __ARM_NEON 1
#define __aarch64__ 1
#define __ARM_FEATURE_DOTPROD 1
#include "repack_q3h.inc"
#undef __ARM_NEON
#undef __aarch64__
#undef __ARM_FEATURE_DOTPROD

int main() {
    printf("kernel: %s\n", emu_kernel_name());
    std::mt19937 rng(3); std::normal_distribution<float> nd(0, 1);
    int fails = 0, ncase = 0; double maxe = 0, maxg = 0;
    for (int K : {128, 384, 1024}) for (int N : {8, 16, 64}) for (int nr = 1; nr <= 4; ++nr) {
        std::vector<float> w((size_t) K*N), x((size_t) K*nr);
        for (auto & v : w) v = 0.05f*nd(rng);
        for (auto & v : x) v = nd(rng);
        std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_Q3_H128, K)*N), wp(wq.size());
        ggml_quantize_chunk(GGML_TYPE_Q3_H128, w.data(), wq.data(), 0, N, K, nullptr);
        ggml_tensor t; memset(&t, 0, sizeof(t));
        t.type = GGML_TYPE_Q3_H128; t.ne[0] = K; t.ne[1] = N; t.ne[2] = t.ne[3] = 1; t.data = wp.data();
        if (repack_q3_h128_to_q3_h128_8(&t, wq.data(), wq.size()) != 0) { printf("FAIL repack\n"); return 1; }
        const size_t sa = ggml_row_size(GGML_TYPE_Q8_H128, K);
        std::vector<uint8_t> a(sa*nr);
        for (int r = 0; r < nr; ++r) ggml_get_type_traits(GGML_TYPE_Q8_H128)->from_float_ref(x.data() + (size_t) r*K, a.data() + r*sa, K);
        std::vector<float> out((size_t) nr*N), gen((size_t) nr*N);
        const block_q8_h128 * yp[4]; float * sp[4], * gp[4];
        for (int r = 0; r < nr; ++r) { yp[r] = (const block_q8_h128 *) (a.data() + r*sa); sp[r] = out.data() + (size_t) r*N; gp[r] = gen.data() + (size_t) r*N; }
        ggml_gemm_q3_h128_8(K, wp.data(), N/8, yp, sp, nr);
        q3h_gemm_generic(K/128, (const block_q3_h128x8 *) wp.data(), N/8, yp, gp, nr);
        for (int r = 0; r < nr; ++r) for (int n = 0; n < N; ++n) {
            const block_q3_h128 * X = (const block_q3_h128 *) (wq.data() + (size_t) n*ggml_row_size(GGML_TYPE_Q3_H128, K));
            const block_q8_h128 * Y = yp[r];
            double e = 0, sc = 0;
            for (int b = 0; b < K/128; ++b) {
                long long is = 0;
                for (int i = 0; i < 128; ++i) {
                    int q = ((X[b].ql[i % 32] >> (2*(i/32))) & 3) | (((X[b].qh[i % 16] >> (i/16)) & 1) << 2);
                    is += (long long) (q - X[b].z) * Y[b].qs[i];
                }
                double tt = (double) _cvtsh_ss(X[b].d) * Y[b].d * (double) is; e += tt; sc += fabs(tt);
            }
            double err = fabs(out[(size_t) r*N + n] - e) / (sc + 1e-12), errg = fabs(gen[(size_t) r*N + n] - e) / (sc + 1e-12);
            maxe = std::max(maxe, err); maxg = std::max(maxg, errg);
            if (err > 1e-6 || errg > 1e-6) { if (fails < 5) printf("FAIL K=%d N=%d nr=%d row %d col %d: %g generic %g exact %g\n", K, N, nr, r, n, out[(size_t) r*N + n], gen[(size_t) r*N + n], e); ++fails; }
        }
        ++ncase;
    }
    printf("NEON (emulated) repacked GEMV/GEMM, nr=1..4: %d cases, max err/sum|terms| %.2e (generic kernel %.2e)\n", ncase, maxe, maxg);
    printf(fails ? "FAILED\n" : "ALL OK\n");
    return fails != 0;
}
