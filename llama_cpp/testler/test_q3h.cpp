// Q3_H128 / Q8_H128 kernel tests: quantize bit-identity, vec_dot vs exact reference, repacked mul_mat / mul_mat_id
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>

extern "C" const char * ggml_q3_h128_repack_kernel_name(void);

static std::mt19937 rng(1234);
static std::vector<float> randv(size_t n, float sc = 1.0f) {
    std::normal_distribution<float> nd(0.f, sc);
    std::vector<float> v(n);
    for (auto & x : v) x = nd(rng);
    // a few outliers like real activations
    for (size_t i = 0; i < n / 97; ++i) v[rng() % n] *= 8.0f;
    return v;
}

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL: " __VA_ARGS__); printf("\n"); ++fails; } } while (0)

// exact (double) dot of q3 row with q8 row using the integer formula
static double exact_scale;
static double exact_dot(const void * w, const void * a, int n) {
    exact_scale = 0;
    std::vector<float> wf(n), af(n);
    // dequantized weights: (q-z)*d ; activation in rotated domain: qs*d
    ggml_get_type_traits(GGML_TYPE_Q3_H128)->to_float(w, wf.data(), n);
    // dequantize_row_q8_h128 returns the de-rotated activation; compute rotated values directly from blocks
    const uint8_t * ab = (const uint8_t *) a;
    const size_t bs = ggml_type_size(GGML_TYPE_Q8_H128);
    double acc = 0;
    // weights: to_float of q3 also de-rotates? use raw codes instead
    const uint8_t * wb = (const uint8_t *) w;
    const size_t wbs = ggml_type_size(GGML_TYPE_Q3_H128);
    for (int b = 0; b < n / 128; ++b) {
        const uint8_t * W = wb + b*wbs;
        uint16_t dh; memcpy(&dh, W, 2); int16_t z; memcpy(&z, W + 2, 2);
        const uint8_t * ql = W + 4, * qh = W + 36;
        const uint8_t * A = ab + b*bs;
        float da; memcpy(&da, A, 4);
        const int8_t * qs = (const int8_t *) (A + 8);
        long long isum = 0;
        for (int i = 0; i < 128; ++i) {
            int q = ((ql[i % 32] >> (2*(i/32))) & 3) | (((qh[i % 16] >> (i/16)) & 1) << 2);
            isum += (long long) (q - z) * qs[i];
        }
        acc += (double) ggml_fp16_to_fp32(dh) * (double) da * (double) isum;
        exact_scale += fabs((double) ggml_fp16_to_fp32(dh) * (double) da * (double) isum);
    }
    return acc;
}

static void test_quant_and_dot() {
    const auto * cpu8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_H128);
    const auto * ref8 = ggml_get_type_traits(GGML_TYPE_Q8_H128);
    const auto * cpu3 = ggml_get_type_traits_cpu(GGML_TYPE_Q3_H128);
    int nq = 0, nd = 0; double maxrel = 0;
    for (int n : {128, 256, 384, 1024, 2048, 2560, 5632, 8192, 16384}) {
        for (int rep = 0; rep < 20; ++rep) {
            auto x = randv(n, rep % 3 == 0 ? 0.01f : 1.0f);
            if (rep == 5) std::fill(x.begin(), x.end(), 0.0f);
            std::vector<uint8_t> a(ggml_row_size(GGML_TYPE_Q8_H128, n)), b(a.size());
            cpu8->from_float(x.data(), a.data(), n);
            ref8->from_float_ref(x.data(), b.data(), n);
            CHECK(memcmp(a.data(), b.data(), a.size()) == 0, "q8_h128 quantize differs from ref n=%d rep=%d", n, rep);
            ++nq;
            auto wv = randv(n, 0.05f);
            std::vector<uint8_t> w(ggml_row_size(GGML_TYPE_Q3_H128, n));
            ggml_quantize_chunk(GGML_TYPE_Q3_H128, wv.data(), w.data(), 0, 1, n, nullptr);
            float s = 0;
            cpu3->vec_dot(n, &s, 0, w.data(), 0, a.data(), 0, 1);
            double e = exact_dot(w.data(), a.data(), n);
            // float accumulation over blocks: error relative to the sum of |block terms|
            double rel = fabs(s - e) / (exact_scale + 1e-12);
            if (rel > maxrel) maxrel = rel;
            CHECK(rel < 1e-6, "vec_dot n=%d rep=%d got %g want %g", n, rep, s, e);
            ++nd;
        }
    }
    printf("quantize bit-identity: %d rows, vec_dot vs exact: %d rows, max err / sum|block terms| %.2e\n", nq, nd, maxrel);
}

// run mul_mat or mul_mat_id with weights in buft, return dst
static std::vector<float> run(ggml_backend_t be, ggml_backend_buffer_type_t buft, bool moe, int K, int N, int M,
                              int n_exp, int n_used, const std::vector<float> & wf, const std::vector<float> & xf,
                              const std::vector<int32_t> & ids, int nth) {
    ggml_init_params ip = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip);
    ggml_tensor * W = moe ? ggml_new_tensor_3d(cw, GGML_TYPE_Q3_H128, K, N, n_exp) : ggml_new_tensor_2d(cw, GGML_TYPE_Q3_H128, K, N);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, buft);
    std::vector<uint8_t> wq(ggml_nbytes(W));
    ggml_quantize_chunk(GGML_TYPE_Q3_H128, wf.data(), wq.data(), 0, (int64_t) N*(moe ? n_exp : 1), K, nullptr);
    ggml_backend_tensor_set(W, wq.data(), 0, wq.size());

    ggml_context * cx = ggml_init(ip);
    ggml_tensor * X, * I = nullptr, * Y;
    if (moe) {
        X = ggml_new_tensor_3d(cx, GGML_TYPE_F32, K, 1, M);     // one activation row per token, broadcast over used experts
        I = ggml_new_tensor_2d(cx, GGML_TYPE_I32, n_used, M);
        Y = ggml_mul_mat_id(cx, W, X, I);
    } else {
        X = ggml_new_tensor_2d(cx, GGML_TYPE_F32, K, M);
        Y = ggml_mul_mat(cx, W, X);
    }
    ggml_cgraph * g = ggml_new_graph(cx);
    ggml_build_forward_expand(g, Y);
    ggml_backend_buffer_t bx = ggml_backend_alloc_ctx_tensors(cx, be);
    ggml_backend_tensor_set(X, xf.data(), 0, ggml_nbytes(X));
    if (moe) ggml_backend_tensor_set(I, ids.data(), 0, ggml_nbytes(I));
    ggml_backend_cpu_set_n_threads(be, nth);
    GGML_ASSERT(ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS);
    std::vector<float> out(ggml_nelements(Y));
    ggml_backend_tensor_get(Y, out.data(), 0, ggml_nbytes(Y));
    ggml_backend_buffer_free(bx); ggml_backend_buffer_free(bw);
    ggml_free(cx); ggml_free(cw);
    return out;
}

int main(int argc, char ** argv) {
    ggml_cpu_init();
    printf("repack kernel: %s\n", ggml_q3_h128_repack_kernel_name());
    test_quant_and_dot();

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t repack = nullptr;
    for (auto ** p = get_extra(dev); p && *p; ++p) {
        if (strstr(ggml_backend_buft_name(*p), "REPACK")) repack = *p;
    }
    GGML_ASSERT(repack);
    ggml_backend_buffer_type_t plain = ggml_backend_cpu_buffer_type();
    const bool slow = argc > 1;   // under emulation: fewer sizes

    double maxrel = 0; int ncase = 0;
    for (int K : {128, 384, 1024, 2560}) {
        for (int N : {8, 24, 64, 136}) {
            for (int M : {1, 2, 3, 4, 5, 7, 8, 9, 17, 33}) {
                if (slow && (K > 1024 || M > 9)) continue;
                for (int nth : {1, 3, 4}) {
                    auto wf = randv((size_t) K*N, 0.05f);
                    auto xf = randv((size_t) K*M);
                    auto a = run(be, plain, false, K, N, M, 1, 1, wf, xf, {}, nth);
                    auto b = run(be, repack, false, K, N, M, 1, 1, wf, xf, {}, nth);
                    double num = 0, den = 0, mx = 0;
                    for (size_t i = 0; i < a.size(); ++i) { num += (a[i]-b[i])*(a[i]-b[i]); den += a[i]*a[i]; mx = std::max(mx, (double) fabs(a[i]-b[i]) / (fabs(a[i]) + 1e-3)); }
                    double rel = sqrt(num / (den + 1e-30));
                    maxrel = std::max(maxrel, rel); ++ncase;
                    CHECK(rel < 1e-6, "mul_mat K=%d N=%d M=%d nth=%d rel=%g maxel=%g", K, N, M, nth, rel, mx);
                }
            }
        }
    }
    printf("mul_mat repack vs vec_dot: %d cases, max rel rms err %.2e\n", ncase, maxrel);

    maxrel = 0; ncase = 0;
    for (int K : {128, 512}) {
        for (int N : {16, 72}) {
            for (int M : {1, 2, 5, 9, 31}) {
                if (slow && M > 9) continue;
                for (int nth : {1, 4}) {
                    const int n_exp = 6, n_used = 2;
                    auto wf = randv((size_t) K*N*n_exp, 0.05f);
                    auto xf = randv((size_t) K*M);
                    std::vector<int32_t> ids(n_used*M);
                    for (int t = 0; t < M; ++t) { int e0 = rng() % n_exp, e1 = (e0 + 1 + rng() % (n_exp - 1)) % n_exp; ids[2*t] = e0; ids[2*t+1] = e1; }
                    auto a = run(be, plain, true, K, N, M, n_exp, n_used, wf, xf, ids, nth);
                    auto b = run(be, repack, true, K, N, M, n_exp, n_used, wf, xf, ids, nth);
                    double num = 0, den = 0;
                    for (size_t i = 0; i < a.size(); ++i) { num += (a[i]-b[i])*(a[i]-b[i]); den += a[i]*a[i]; }
                    double rel = sqrt(num / (den + 1e-30));
                    maxrel = std::max(maxrel, rel); ++ncase;
                    CHECK(rel < 1e-6, "mul_mat_id K=%d N=%d M=%d nth=%d rel=%g", K, N, M, nth, rel);
                }
            }
        }
    }
    printf("mul_mat_id repack vs vec_dot: %d cases, max rel rms err %.2e\n", ncase, maxrel);
    ggml_backend_free(be);
    printf(fails ? "FAILED (%d)\n" : "ALL OK\n", fails);
    return fails ? 1 : 0;
}
