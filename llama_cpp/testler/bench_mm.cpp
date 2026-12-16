// mikro ölçüm: T türünde K x N ağırlık (L kopya, önbellekte kalmasın diye) x M etkinlik satırı, n iş parçacığı.
// Kullanım: L=300 [BUFT=AMX|REPACK] bench_mm TUR_NO K N M ISP [repack 0/1]   (Q3_H128 = 160, Q4_0 = 2, F32 = 0)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <random>
int main(int argc, char ** argv) {
    ggml_type T = (ggml_type) atoi(argv[1]);
    int K = atoi(argv[2]), N = atoi(argv[3]), M = atoi(argv[4]), nth = atoi(argv[5]);
    bool use_repack = argc > 6 ? atoi(argv[6]) : 1;
    int L = getenv("L") ? atoi(getenv("L")) : 40;
    ggml_cpu_init();
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    auto get_extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    if (use_repack) for (auto ** p = get_extra(dev); p && *p; ++p) if (strstr(ggml_backend_buft_name(*p), getenv("BUFT") ? getenv("BUFT") : "REPACK")) buft = *p;
    ggml_init_params ip = { 4*L*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ip);
    std::vector<ggml_tensor *> W(L);
    for (auto & w : W) w = ggml_new_tensor_2d(cw, T, K, N);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, buft);
    std::mt19937 rng(1); std::normal_distribution<float> nd(0, 0.05f);
    std::vector<float> wf((size_t) K*N); for (auto & x : wf) x = nd(rng);
    std::vector<uint8_t> wq(ggml_row_size(T, K)*N);
    ggml_quantize_chunk(T, wf.data(), wq.data(), 0, N, K, nullptr);
    for (auto & w : W) ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    ggml_context * cx = ggml_init(ip);
    ggml_tensor * X = ggml_new_tensor_2d(cx, GGML_TYPE_F32, K, M);
    ggml_cgraph * g = ggml_new_graph(cx);
    for (auto & w : W) ggml_build_forward_expand(g, ggml_mul_mat(cx, w, X));
    ggml_backend_buffer_t bx = ggml_backend_alloc_ctx_tensors(cx, be);
    std::vector<float> xf((size_t) K*M); for (auto & x : xf) x = nd(rng);
    ggml_backend_tensor_set(X, xf.data(), 0, ggml_nbytes(X));
    ggml_backend_cpu_set_n_threads(be, nth);
    for (int i = 0; i < 3; ++i) ggml_backend_graph_compute(be, g);
    int it = 0; auto t0 = std::chrono::steady_clock::now(); double el = 0;
    do { ggml_backend_graph_compute(be, g); ++it; el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); } while (el < 2.0);
    double per = el / it / L;
    printf("%s K=%d N=%d M=%d t=%d repack=%d: %.1f us/matmul, %.1f GMAC/s, %.1f GB/s weights\n", ggml_type_name(T), K, N, M, nth, use_repack,
           per*1e6, (double) K*N*M/per/1e9, wq.size()/per/1e9);
    return 0;
}
