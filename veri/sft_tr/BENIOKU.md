# JIFRAF-2B SFT için Türkçe talimat verisi

Bu klasörde veri yok, veriyi üreten betik var. Hugging Face bu çalışma ortamından indirmeye kapalı (`huggingface.co` ağ ayarında izinli değil), bu yüzden JSONL dosyaları internete açık bir makinede bir komutla üretilir. Betik buradaki sınama verisiyle uçtan uca çalıştırıldı.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `derle_sft_tr.py` | İndirir, dönüştürür, süzer, 8-gram sızıntı denetimini yapar, çıktıları yazar |
| `lisans_tablosu.md` | Kaynakların lisans ve üretici model doğrulaması, dışarıda bırakılanlar ve nedenleri |

## Çalıştırma

Kaggle (internet açık):

```
!pip install -q huggingface_hub pyarrow
!git clone -b tpu-2b --depth 1 https://github.com/jifraf5656/jifraf12b.git
!python derle_sft_tr.py --sinav jifraf12b/degerlendirme/sinav_tr/tum_sorular.jsonl --cikti /kaggle/working/sft_tr
```

Windows (PowerShell):

```
py -m pip install huggingface_hub pyarrow
py derle_sft_tr.py --sinav ..\jifraf12b\degerlendirme\sinav_tr\tum_sorular.jsonl --cikti .\sft_tr
```

İndirme yaklaşık 130 MB (oasst2 tüm mesajlar 75 MB, MURI Türkçe 24 MB, Aya, araç çağrısı 16 MB).

Seçenekler:
- `--hedef-sohbet N`, `--hedef-ajan N`: süzülen havuzdan tohumlu rastgele N örnek al (varsayılan: hepsi).
- `--istege-bagli oasst1_tr,fc20k`: üreticisi doğrulanamayan kaynakları da kat.
- `--kapat muri`: bir varsayılan kaynağı kapat.
- `--esik`, `--n`: sızıntı eşiği (varsayılan 1 ortak 8-gram) ve n.
- `--ek-sinav dosya.jsonl`: denetime başka soru dosyaları ekle.
- `--yerel-dizin D`: indirmeden, `D/<kaynak>.parquet|jsonl|jsonl.gz` dosyalarını oku.

## Çıktılar

- `sohbet_tr.jsonl`: `{"id", "kaynak", "lisans", "uretim", "dogrulandi", "messages": [{"role": "user"|"assistant", "content"}]}`
- `ajan_json_tr.jsonl`: aynı üst alanlar ve `tools` (OpenAI biçimi), `messages` (kullanıcı + `tool_calls` taşıyan asistan; `arguments` nesne), `hedef_json` (`{"tool_calls": [{"name", "arguments"}]}` dizgesi, araç desteği olmayan şablonlar için)
- `lisans_tablosu.csv`: kaynak başına lisans, üretici, doğrulama ve çıktıdaki örnek sayısı
- `sizinti_raporu.json`: atılan her örnek, eşleştiği soru kimlikleri ve soru başına sayım
- `ozet.json`: kaynak başına okunan, tutulan ve gerekçesiyle atılan sayıları

## Süzgeçler (sırayla)

1. Kaynağa özgü: Aya'da `language_code=tur` ve yalnız train; oasst2'de `lang=tr`, silinmemiş, `synthetic=False`, `model_name` boş, incelemeden düşmemiş; MURI'de cevap 200-6000 karakter; araç çağrısında yargıç `accept` ve puan ≥ 0,8, argümanlar geçerli JSON, araç adı tanımlı, zorunlu argümanlar var.
2. Kısa ya da 12.000 karakterden uzun sohbetler atılır.
3. Çevrilmemiş İngilizce ya da Latin dışı yazı atılır.
4. Asistanın kendini başka model olarak tanıtması (Gemma, Gemini, ChatGPT, Claude, Llama, Qwen ...) atılır.
5. Normalleştirilmiş metne göre yinelenenler (kaynaklar arası da) atılır.
6. `sinav_tr` sorularıyla (pasaj ayrı, soru + seçenekler birlikte) en az 1 ortak 8-gram taşıyan örnek atılır. Normalleştirme `sizinti_denetimi.py` ile birebir aynıdır (NFKC, Türkçe küçük harf, `\w+`).

## sinav_tr hakkında

`degerlendirme/sinav_tr` deposunun `tpu-2b`, `aot-12b-v5e8` ve `bellek-12b-bf16-dondur` dallarında var (`main`'de yok). Dosyaları proje klasöründeki `jifraf-eval/` ile birebir aynı (`tum_sorular.jsonl` ve `sizinti_denetimi.py` git özetleri eşleşiyor). Yani denetim zaten o 400 soruyla yapılıyor; ayrıca eklenecek bir set yok.
