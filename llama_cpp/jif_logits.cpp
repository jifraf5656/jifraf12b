// jif_logits: token dizilerinin tüm konumlarındaki logitleri llama.cpp ile hesaplar (PyTorch karşılaştırması için).
// Kullanım: jif_logits MODEL.gguf GIRDI.bin CIKTI.bin [threads] [tek_tek] [kv_f16]
//   GIRDI.bin: int32 n_seq, int32 T, sonra n_seq*T int32 token
//   CIKTI.bin: float32 n_seq*T*n_vocab (her dizi kendi bağlamında, konum 0'dan)
//   tek_tek=1: her token ayrı llama_decode (üretim yolu, matmul satır sayısı 1); 0: dizi tek toplu çağrı
//   kv_f16=1: KV önbelleği f16 (llama.cpp varsayılanı); 0 (varsayılan): f32, PyTorch ile karşılaştırma için
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "kullanım: %s model.gguf girdi.bin cikti.bin [threads] [tek_tek]\n", argv[0]);
        return 1;
    }
    const int nth  = argc > 4 ? atoi(argv[4]) : 4;
    const int tek  = argc > 5 ? atoi(argv[5]) : 0;
    const int kv16 = argc > 6 ? atoi(argv[6]) : 0;
    FILE * f = fopen(argv[2], "rb");
    int32_t hdr[2];
    if (!f || fread(hdr, 4, 2, f) != 2) { fprintf(stderr, "girdi okunamadı\n"); return 1; }
    const int n_seq = hdr[0], T = hdr[1];
    std::vector<int32_t> tok((size_t) n_seq * T);
    if (fread(tok.data(), 4, tok.size(), f) != tok.size()) { fprintf(stderr, "girdi kısa\n"); return 1; }
    fclose(f);

    llama_backend_init();
    auto mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model yüklenemedi\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    auto cp = llama_context_default_params();
    cp.n_ctx = T;
    cp.n_batch = T;
    cp.n_ubatch = T;
    cp.n_seq_max = 1;
    cp.n_threads = nth;
    cp.n_threads_batch = nth;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = kv16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    cp.type_v = kv16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "bağlam kurulamadı\n"); return 1; }

    FILE * o = fopen(argv[3], "wb");
    llama_batch b = llama_batch_init(T, 0, 1);
    for (int s = 0; s < n_seq; ++s) {
        llama_memory_clear(llama_get_memory(ctx), true);
        const int adim = tek ? 1 : T;
        for (int p0 = 0; p0 < T; p0 += adim) {
            b.n_tokens = adim;
            for (int i = 0; i < adim; ++i) {
                b.token[i] = tok[(size_t) s * T + p0 + i];
                b.pos[i] = p0 + i;
                b.n_seq_id[i] = 1;
                b.seq_id[i][0] = 0;
                b.logits[i] = 1;
            }
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode hatası\n"); return 1; }
            for (int i = 0; i < adim; ++i) {
                fwrite(llama_get_logits_ith(ctx, i), 4, n_vocab, o);
            }
        }
    }
    fclose(o);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    fprintf(stderr, "tamam: %d dizi x %d token x %d sözlük\n", n_seq, T, n_vocab);
    return 0;
}
