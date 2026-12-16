# JIFRAF-2B SFT: Türkçe talimat verisi lisans tablosu

Lisanslar ve üretici modeller 15-16 Aralık 2026'da kaynakların kendi sayfalarından okundu. Hugging Face bu çalışma ortamından indirmeye kapalı olduğu için sayfalar web üzerinden okundu; satır sayıları kartlardaki rakamlardır, betiğin süzgeçten sonra bırakacağı sayı değildir.

## Varsayılan olarak dahil (doğrulandı)

| Kaynak | Tür | Lisans | Türkçe satır (kart) | Nasıl üretildi | Kısıtlı model çıktısı |
|---|---|---|---|---|---|
| [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereForAI/aya_dataset/blob/main/README.md) | sohbet | Apache-2.0 | 4.046 train (+250 test, alınmıyor) ([Türkçe süzme kopyası](https://huggingface.co/datasets/sayhan/aya_dataset_tur/blob/main/README.md)) | Gönüllüler insan eliyle yazdı | Yok |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2/blob/main/README.md) | sohbet | Apache-2.0 | 803 ağaç (all), 37 ağaç (ready) | Gönüllüler insan eliyle yazdı; `synthetic`/`model_name` dolu mesajlar betikte atılıyor | Yok |
| [akoksal/muri-it-language-split](https://huggingface.co/datasets/akoksal/muri-it-language-split) (`tur/`) | sohbet | Apache-2.0 | 18.010 (tüm bölmeler; betik yalnız train'i alır) | Cevaplar CulturaX ve Wikipedia'dan insan yazımı metin. Talimatlar Mixtral-8x7B ile ters üretildi, çeviri MADLAD-400-3B-MT ([makale, yöntem bölümü](https://arxiv.org/html/2409.12958)) | Yok: [Mixtral-8x7B-Instruct](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1) ve [MADLAD-400-3B-MT](https://huggingface.co/google/madlad400-3b-mt) Apache-2.0 |
| [atasoglu/turkish-tool-calling-10k](https://huggingface.co/datasets/atasoglu/turkish-tool-calling-10k/raw/main/README.md) | JSON ajan | MIT | 10.900 | ToolsGen; problem, çağrı ve yargıç rolünün üçü de `qwen/qwen3-235b-a22b-2507` | Yok: [Qwen3-235B-A22B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507) Apache-2.0 |

Notlar:
- MURI-IT cevapları web metnidir. Veri kümesi Apache-2.0 olsa da özgün metinlerin telifi kaynaklarına bağlıdır (CulturaX = mC4 + OSCAR).
- oasst2 Türkçe kısmı küçüktür. Betik her kök soru için en yüksek sıralı cevap yolunu tek sohbet olarak alır.
- Araç çağrısı verisinde araç sonucu ve son cevap yok. Örnekler tek tur: kullanıcı isteği → `tool_calls`. Bazı argümanlar bozuk JSON; betik bunları atar.

## İsteğe bağlı (üretici doğrulanamadı, varsayılan kapalı)

`--istege-bagli oasst1_tr,fc20k` ile açılır. Çıktıda `"dogrulandi": false` olarak işaretlenir.

| Kaynak | Tür | Lisans | Satır | Neden doğrulanamadı |
|---|---|---|---|---|
| [UnderstandLing/oasst1_tr](https://huggingface.co/datasets/UnderstandLing/oasst1_tr) | sohbet | Apache-2.0 | 84,2 bin | OASST1'in makine çevirisi. Çeviri modeli kartta yazmıyor. Üreten araç ([LLaMa2lang](https://github.com/UnderstandLingBV/LLaMa2lang)) OPUS, M2M, MADLAD, NLLB, mBART, Seamless ya da Tower kullanabiliyor. Bunlardan NLLB, M2M, Seamless ve Tower ticari olmayan lisanslı |
| [atasoglu/turkish-function-calling-20k](https://huggingface.co/datasets/atasoglu/turkish-function-calling-20k/raw/main/README.md) | JSON ajan | MIT | ~20 bin | Araçlar argilla-warehouse/python-seed-tools'tan alınmış; hangi modelle üretildiği yazmıyor |

## Dışarıda bırakılanlar

| Kaynak | Lisans | Neden |
|---|---|---|
| [turkish-nlp-suite/InstrucTurca](https://huggingface.co/datasets/turkish-nlp-suite/InstrucTurca/raw/cc20cf2e098aca7a3037002fe9727d137f3ec7fb/README.md) | CC BY-SA 4.0 (kartın metni "Apache-2.0 sayesinde ticari kullanıma uygun" diyor, çelişkili) | Çeviri Snowflake Arctic ile (Apache-2.0), ama kaynakların arasında OpenOrca (GPT-3.5/GPT-4 çıktısı) gibi kümeler var. Satır başına kaynak sütunu yok ([görüntüleyici](https://huggingface.co/datasets/turkish-nlp-suite/InstrucTurca): yalnız `Input`, `Output`), bu yüzden GPT kısmı ayrılamıyor |
| [metunlp/LlamaTurk-Instruction-Set](https://huggingface.co/datasets/metunlp/LlamaTurk-Instruction-Set/tree/main) | CC BY-NC-SA 4.0 | Ticari olmayan lisans |
| [bilalabic/turkish-tool-calling](https://huggingface.co/datasets/bilalabic/turkish-tool-calling) | CC BY-4.0 etiketli | Kart, xLAM kısmının OpenAI API ile üretildiğini ve ticari kullanıma uygun olmadığını söylüyor |
| [Taklaxbr/turkish-hermes-function-calling](https://huggingface.co/datasets/Taklaxbr/turkish-hermes-function-calling) | Apache-2.0 | Çeviri DeepSeek V4 Flash ile (sorun yok), ama kaynak [hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1)'in hangi modelle üretildiği yazmıyor |
| [WiroAI/dolphin-r1-turkish](https://huggingface.co/datasets/WiroAI/dolphin-r1-turkish) | Apache-2.0 | Cevaplar DeepSeek-R1, ama Türkçeye çeviren araç yazmıyor. Uzun akıl yürütme izleri 2B sohbet ayarına da uygun değil |
| [merve/turkish_instructions](https://huggingface.co/datasets/merve/turkish_instructions/blob/main/README.md?code=true) | Apache-2.0 | Kaynak ve üretim yöntemi hiç yazmıyor |
| [atasoglu/instruction-turkish](https://huggingface.co/datasets/atasoglu/instruction-turkish/blob/main/README.md?code=true) | Apache-2.0 | 327 satır, resmî olmayan googletrans ile çevrilmiş |
| [CohereForAI/aya_collection](https://huggingface.co/datasets/CohereForAI/aya_collection/blob/refs%2Fpr%2F3/README.md) (Türkçe) | Apache-2.0 | Çevrilmiş kısım (4,12 milyon) NLLB-3.3B ile, model CC BY-NC. Şablonlu kısım (59.932) insan kaynaklı ama alt kümelerin lisansları tek tek doğrulanmadı; ileride eklenebilir |
| Alpaca, OpenOrca, ShareGPT türevi Türkçe çeviriler | çeşitli | OpenAI çıktısı |
| Gemma, Gemini ya da Llama ile üretilmiş her küme | çeşitli | İstek gereği dışarıda; yukarıdaki dahil kaynakların hiçbiri bu modelleri kullanmıyor |

Ek koruma: betik, asistanın kendini başka bir model ya da şirketin modeli olarak tanıttığı örnekleri atar ("Ben ... Gemma ...", "... OpenAI tarafından eğitilmiş"). Yalnız bir model adının geçmesi atma nedeni değildir; bunlar `ozet.json`'da sayılır.
