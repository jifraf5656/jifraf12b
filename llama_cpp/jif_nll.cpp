// jif_nll: kayan pencere değerlendirmesi için llama.cpp ile hedef token log-olasılıkları (bpb ölçümü).
// Kullanım: jif_nll MODEL.gguf GIRDI.bin CIKTI.bin [threads] [kv_f16]
//   GIRDI.bin: int32 n_seq, int32 T, n_seq x int32 sb (sayılmaya başlanan konum), sonra n_seq*T int32 token
//   CIKTI.bin: float32 n_seq*(T-1): konum t için log p(tok[t+1] | tok[0..t]); t < sb olan konumlar NaN.
//   Her dizi kendi bağlamında, konum 0'dan; log-softmax double ile hesaplanır.
//   Logit yalnız sayılan konumlar için istenir (çıktı tamponu küçük kalır: 8 GB makinede de çalışır).
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "kullanım: %s model.gguf girdi.bin cikti.bin [threads] [kv_f16]\n", argv[0]);
        return 1;
    }
    const int nth  = argc > 4 ? atoi(argv[4]) : 4;
    const int kv16 = argc > 5 ? atoi(argv[5]) : 1;
    FILE * f = fopen(argv[2], "rb");
    int32_t hdr[2];
    if (!f || fread(hdr, 4, 2, f) != 2) { fprintf(stderr, "girdi okunamadı\n"); return 1; }
    const int n_seq = hdr[0], T = hdr[1];
    std::vector<int32_t> sb(n_seq), tok((size_t) n_seq * T);
    if (fread(sb.data(), 4, n_seq, f) != (size_t) n_seq || fread(tok.data(), 4, tok.size(), f) != tok.size()) {
        fprintf(stderr, "girdi kısa\n");
        return 1;
    }
    fclose(f);

    llama_backend_init();
    auto mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model yüklenemedi\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    auto cp = llama_context_default_params();
    cp.n_ctx = T;
    cp.n_batch = T;
    cp.n_ubatch = T < 512 ? T : 512;
    cp.n_seq_max = 1;
    cp.n_threads = nth;
    cp.n_threads_batch = nth;
    cp.type_k = kv16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    cp.type_v = kv16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "bağlam kurulamadı\n"); return 1; }

    FILE * o = fopen(argv[3], "wb");
    std::vector<float> lp(T - 1);
    llama_batch b = llama_batch_init(T, 0, 1);
    for (int s = 0; s < n_seq; ++s) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const int32_t * x = tok.data() + (size_t) s * T;
        b.n_tokens = T - 1;                                  // son token yalnız hedef
        for (int i = 0; i < T - 1; ++i) {
            b.token[i] = x[i];
            b.pos[i] = i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = i >= sb[s];
        }
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode hatası (dizi %d)\n", s); return 1; }
        for (int i = 0; i < T - 1; ++i) {
            if (i < sb[s]) { lp[i] = NAN; continue; }
            const float * l = llama_get_logits_ith(ctx, i);
            double m = l[0];
            for (int v = 1; v < n_vocab; ++v) m = l[v] > m ? l[v] : m;
            double z = 0;
            for (int v = 0; v < n_vocab; ++v) z += std::exp((double) l[v] - m);
            lp[i] = (float) ((double) l[x[i + 1]] - m - std::log(z));
        }
        fwrite(lp.data(), 4, T - 1, o);
        if ((s + 1) % 10 == 0 || s + 1 == n_seq) {
            fprintf(stderr, "[jif_nll] %d/%d\n", s + 1, n_seq);
        }
    }
    fclose(o);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
