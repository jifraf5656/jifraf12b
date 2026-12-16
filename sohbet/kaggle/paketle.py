"""Kaggle defterlerini üretir: kod dosyalarını zip+base64 olarak gövdeye gömer (diğer jifraf2b defterleriyle aynı düzen).

  python sohbet/kaggle/paketle.py      ->  kaggle/jifraf2b_sft.{py,ipynb}, kaggle/jifraf2b_sft_t4.{py,ipynb}
"""
import base64
import io
import json
import zipfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]
DOSYALAR = [
    "scripts/mt2jif.py", "scripts/hf2mt.py",
    "sohbet/sablon.py", "sohbet/sozluk_genislet.py", "sohbet/hazirla_sft.py", "sohbet/maxtext_yama.py",
    "sohbet/degerlendir.py", "sohbet/lora_t4.py", "sohbet/sohbet_50.jsonl",
    "degerlendirme/sinav_tr/tum_sorular.jsonl", "degerlendirme/sinav_tr/sizinti_denetimi.py", "degerlendirme/sinav_tr/yasak_ek.txt",
]

BASLIK = {
    "jifraf2b_sft": """# JIFRAF-2B sohbet SFT (Kaggle TPU v5e-8, Internet On)

Faz 1 yoğun kaydını (MaxText, Qwen3-0.6B gövdesi, 64K sözlük) sohbet modeline çevirir. Kayıp yalnız asistan tokenlarında.

**Girdiler:** `newaff/jifraf2b-sft-tr-veri` (sohbet_tr.jsonl, ajan_json_tr.jsonl), faz 1 kaydı (`run/faz1/checkpoints`),
faz 1 hazırlık çıktısı (`tohum_hf_ozet.json` olan tohum HF klasörü), sinav defterinin çıktısı (`temiz.jsonl`, 358 soru; yoksa yalnız 400'ün tamamı raporlanır).

**Adımlar:** faz 1 -> HF, sözlüğe sohbet tokenları (64 bine eklenir, 128'in katına yuvarlanır), HF -> MaxText, veri (şablon + kayıp maskesi, parquet),
MaxText SFT (Muon, lr 2e-5, 3 epoch, 64 x 2048 paketli dizi/adım), son kayıt -> HF, değerlendirme (CPU).

**Çıktı:** `/kaggle/working/sft_cikti/` -> `sft_hf/` (HF ağırlıkları + logit_bias.npy + tokenizer), `deger/deger.json`, `deger/sohbet_cikti.md` (elle okunacak 50 sohbet).
Oturum biterse çıktıyı girdi olarak ekleyip yeniden çalıştırın; son kayıttan devam eder.
Ayar: `JIFRAF_SFT_EPOCH`, `JIFRAF_SFT_LR`, `JIFRAF_SFT_GLOBAL`, `JIFRAF_SFT_SEQ`, `JIFRAF_FAZ1_ADIM` ortam değişkenleri.""",
    "jifraf2b_sft_t4": """# JIFRAF-2B sohbet SFT, LoRA (Kaggle GPU T4, Internet On)

TPU yolu yerine tek T4'te LoRA. Taban ağırlıklar fp16 ve donuk; LoRA (tüm doğrusal katmanlar, r=64), yeni sohbet tokenlarının
gömme/çıkış satırları ve logit bias eğitilir. Kayıp yalnız asistan tokenlarında. Sonunda LoRA fp32'de tabana birleştirilir.

**Girdiler:** `newaff/jifraf2b-sft-tr-veri`, faz 1 kaydı (`run/faz1/checkpoints`) ve tohum HF klasörü (`tohum_hf_ozet.json`).
TPU defterinin hazırladığı `sohbet_hf` ve `sft_veri` girdi olarak eklenirse dönüştürme adımları atlanır. İsteğe bağlı: `temiz.jsonl`.

**Çıktı:** `/kaggle/working/sft_lora_cikti/` -> `sft_hf/` (birleşik HF ağırlıkları), `deger/deger.json`, `deger/sohbet_cikti.md`.
12 saatte bitmezse kaydeder; çıktıyı girdi yapıp yeniden çalıştırınca devam eder.
Ayar: `JIFRAF_LORA_EPOCH` (2), `JIFRAF_LORA_LR` (2e-4), `JIFRAF_LORA_RANK` (64).""",
}


def kod_b64() -> str:
    tampon = io.BytesIO()
    with zipfile.ZipFile(tampon, "w", zipfile.ZIP_DEFLATED) as z:
        for f in DOSYALAR:
            z.write(KOK / f, f)
    return base64.b64encode(tampon.getvalue()).decode()


def yaz(ad: str, govde: Path, b64: str):
    s = govde.read_text(encoding="utf-8")
    assert s.count("CODE_B64 = '...'") == 1
    s = s.replace("CODE_B64 = '...'", f"CODE_B64 = '{b64}'")
    (KOK / "kaggle" / f"{ad}.py").write_text(s, encoding="utf-8")
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": BASLIK[ad].splitlines(keepends=True)},
                    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": s.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (KOK / "kaggle" / f"{ad}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"kaggle/{ad}.py ve .ipynb yazıldı ({len(s)/1e3:.0f} KB)")


if __name__ == "__main__":
    b = kod_b64()
    burada = Path(__file__).resolve().parent
    yaz("jifraf2b_sft", burada / "tpu_govde.py", b)
    yaz("jifraf2b_sft_t4", burada / "t4_govde.py", b)
