"""Uzun onarım koşucusunun (kaggle/onarim_uzun_tpu.py) CPU uçtan uca denetimi, küçük rastgele Qwen3-MoE ile.

Koşucu, Kaggle'daki gibi gömülü kodla (CODE_B64) iki ayrı "oturum" olarak çalıştırılır; uzak depo yerine yerel bir dizin
(JIFRAF_KAYIT_HEDEF=yerel). Her oturumun /kaggle/working karşılığı ayrı dizindir (Kaggle'da oturumlar arası silinir).
  oturum 1: dönüştürme, veri (paralel işçi + sinav sızıntı yasağı), eğitim; JIFRAF_DUR_ADIM adımından sonra dur dosyası
            (süre dolmuş gibi), MaxText temiz çıkar, son kayıt + veri + durum yüklenir.
  oturum 2: uzaktan durum, kayıt ve veri indirilir, son kayıttan devam, hedef adımda biter, bitti.json.
Denetimler:
  - ilk ölçüm (adım 1, ısınma başı lr=0) torch referansıyla aynı: TR bpb ve sinav_tr satır NLL'leri (birebir)
  - ölçüm adımları iki oturum boyunca tekrarsız ve eksiksiz; eğitim TR bpb'yi düşürür
  - oturum 2, oturum 1'in uzaktaki son kaydının bir sonraki adımından başlar; uzakta tek kayıt kalır

  python scripts/onarim/test_uzun_cpu.py --torch-py /yol/venv/bin/python --mt-py /yol/venv/bin/python \
      --maxtext /yol/maxtext --eval tr_alt14.jsonl --is /tmp/uzun_test
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

BURA = Path(__file__).resolve().parent
REPO = BURA.parents[1]
sys.path.insert(0, str(BURA))
sys.path.insert(0, str(REPO / "kaggle"))
from test_onarim_cpu import TORCH_ADIM  # noqa: E402

SEQ, PDB = 1024, 4
TOK_ADIM = SEQ * PDB                     # CPU: 1 "çip"
STEPS, EVAL_INT, DUR_ADIM = 12, 4, 5

# torch referansına eklenir (aynı süreç, budanmış m6 ve tok tanımlı): sinav_tr satır NLL'leri
TORCH_SINAV = r'''
from sinav_npz import olustur, puanla, sorular_oku
d = olustur(tok, sorular_oku(%(sinav)r), %(seq)d, 1)
nll = np.zeros(d["inputs"].shape[0])
with torch.no_grad():
    for r in range(d["inputs"].shape[0]):
        n = int(d["inputs_segmentation"][r].sum())
        x = torch.from_numpy(d["inputs"][r:r + 1, :n].astype(np.int64))
        y = torch.from_numpy(d["targets"][r, :n].astype(np.int64))
        msk = torch.from_numpy(d["targets_segmentation"][r, :n] > 0)
        h = m6.model(x).last_hidden_state[0][msk]          # yalnız seçenek konumlarının logitleri
        lp = torch.log_softmax(m6.lm_head(h).float(), -1)
        nll[r] = float(-lp[torch.arange(len(h)), y[msk]].sum())
np.save(IS / "torch_sinav_nll.npy", nll)
json.dump(puanla(nll, d), open(IS / "torch_sinav.json", "w"))
print("torch sinav", json.load(open(IS / "torch_sinav.json"))["acc"], flush=True)
'''


def kos(cmd, **kw):
    print("$", " ".join(map(str, cmd))[:300], flush=True)
    return subprocess.run(list(map(str, cmd)), **kw)


def kod_dosyasi(is_: Path, eval_yol: str) -> Path:
    import onarim_uzun_gen_nb as gen
    kod = gen.kod_zip(Path(eval_yol).read_bytes())
    p = is_ / "kosucu_gomulu.py"
    p.write_text("CODE_B64 = " + repr(kod) + "\n" + (REPO / "kaggle" / "onarim_uzun_tpu.py").read_text(encoding="utf-8"),
                 encoding="utf-8")
    return p


def oturum(no, a, IS, kosucu, ortak_env):
    kok = IS / f"oturum{no}"
    if kok.exists():
        shutil.rmtree(kok)
    env = dict(ortak_env, JIFRAF_KOK=str(kok))
    if no == 1:
        env["JIFRAF_DUR_ADIM"] = str(DUR_ADIM)
    with open(IS / f"oturum{no}.log", "w") as f:
        r = kos([a.mt_py, "-u", kosucu], env=env, stdout=f, stderr=subprocess.STDOUT, cwd=IS)
    print(open(IS / f"oturum{no}.log").read()[-3000:])
    assert r.returncode == 0, f"oturum {no} hata ile bitti (oturum{no}.log)"
    return kok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch-py", required=True)
    ap.add_argument("--mt-py", required=True)
    ap.add_argument("--maxtext", required=True)
    ap.add_argument("--eval", required=True, help="tr_alt14.jsonl")
    ap.add_argument("--tok", default=None)
    ap.add_argument("--is", dest="is_", default="/tmp/uzun_test")
    ap.add_argument("--belge", type=int, default=24)
    ap.add_argument("--yamayi-yenile", action="store_true", help="train.py'yi git'ten geri al, yamayı yeniden uygula")
    a = ap.parse_args()
    tok = a.tok or os.path.join(a.maxtext, "src/maxtext/assets/tokenizers/qwen3-tokenizer")
    IS = Path(a.is_)
    if IS.exists():
        shutil.rmtree(IS)
    IS.mkdir(parents=True)
    if a.yamayi_yenile:
        kos(["git", "-C", a.maxtext, "checkout", "src/maxtext/trainers/pre_train/train.py"], check=True)
    sinav = REPO / "degerlendirme" / "sinav_tr" / "tum_sorular.jsonl"

    # 1) küçük model, budama puanları ve torch referansları (TR bpb + sinav satır NLL)
    kod = TORCH_ADIM % {"bura": str(BURA), "is_": str(IS), "tok": tok, "eval": a.eval, "nbelge": a.belge}
    kod += TORCH_SINAV % {"sinav": str(sinav), "seq": SEQ}
    kos([a.torch_py, "-c", kod], check=True)
    ref = json.load(open(IS / "torch_ref.json"))
    ref_sinav = json.load(open(IS / "torch_sinav.json"))
    ref_nll = np.load(IS / "torch_sinav_nll.npy")

    # 2) koşucunun girdileri: ölçüm seti (ilk N belge), puanlar (Kaggle girdi düzeninde), sahte TR/EN eğitim metni
    ev = IS / "eval_ilk.jsonl"
    with open(a.eval, encoding="utf-8") as f, open(ev, "w", encoding="utf-8") as g:
        for i, l in enumerate(x for x in f if x.strip()):
            if i < a.belge:
                g.write(l)
    girdi = IS / "girdi" / "jifraf-reap-qwen3-sonuc"
    girdi.mkdir(parents=True)
    shutil.copy(IS / "reap_puanlari.json", girdi)
    egit = IS / "egit_tr.jsonl"   # ölçüm metinlerinin kelime sırası ters: gerçek dil değil ama sızıntı da değil
    with open(a.eval, encoding="utf-8") as f, open(egit, "w", encoding="utf-8") as g:
        for l in f:
            if l.strip():
                g.write(json.dumps({"text": " ".join(reversed(json.loads(l)["text"].split()))}, ensure_ascii=False) + "\n")
    kosucu = kod_dosyasi(IS, a.eval)
    uzak = IS / "uzak"
    env = dict(os.environ, JIFRAF_CPU_DENEME="1", JIFRAF_MT=a.maxtext, JIFRAF_MTV=str(Path(a.mt_py).parents[1]),
               JIFRAF_MODEL=str(IS / "hf"), JIFRAF_K="6", JIFRAF_GIRDI=str(IS / "girdi"), JIFRAF_EVAL=str(ev),
               JIFRAF_YEREL_TR=str(egit), JIFRAF_YEREL_EN=str(egit), JIFRAF_KAYIT_HEDEF="yerel",
               JIFRAF_YEREL_UZAK=str(uzak), JIFRAF_SEQ=str(SEQ), JIFRAF_PDB=str(PDB), JIFRAF_LR="1e-3",
               JIFRAF_TOK_M=str(STEPS * TOK_ADIM / 1e6), JIFRAF_EVAL_HER_M=str(EVAL_INT * TOK_ADIM / 1e6),
               JIFRAF_KAYIT_HER_M=str(EVAL_INT * TOK_ADIM / 1e6), JIFRAF_ISINMA="0.1",
               JIFRAF_SINAV_NLL=str(IS / "mt_sinav_nll"), JAX_PLATFORMS="cpu")
    for k in ("HF_TOKEN", "KAGGLE_KEY", "KAGGLE_USERNAME"):
        env.pop(k, None)

    # 3) iki oturum
    k1 = oturum(1, a, IS, kosucu, env)
    o1 = json.load(open(k1 / "durum" / "oturum_01.json"))
    son1 = json.load(open(uzak / "son.json"))
    print("oturum 1:", json.dumps({k: o1[k] for k in ("uzak_son_adim", "yerel_son_adim", "yukleme_dk")}),
          [e.get("durdu") for e in o1["egitim"]])
    assert o1["egitim"][0]["durdu"] == "deneme", o1["egitim"]
    assert son1["adim"] >= DUR_ADIM and son1["adim"] < STEPS - 1, son1
    assert (uzak / "veri" / "veri_ozet.json").exists(), "veri uzak depoya yüklenmedi"
    assert not (uzak / "durum" / "bitti.json").exists()

    k2 = oturum(2, a, IS, kosucu, env)
    o2 = json.load(open(k2 / "durum" / "oturum_02.json"))
    ilk2 = o2["egitim"][0]["adim_ilk_son"][0]
    print("oturum 2:", json.dumps({k: o2[k] for k in ("uzak_son_adim", "yerel_son_adim")}), "ilk adım", ilk2)
    assert ilk2 == son1["adim"] + 1, (ilk2, son1)
    assert (uzak / "durum" / "bitti.json").exists(), "bitti.json yok"
    assert [p.name for p in (uzak / "kayit").iterdir()] == [str(o2["uzak_son_adim"])]

    # 4) ölçümler
    bpb = [json.loads(l) for l in open(uzak / "durum" / "tr_bpb.jsonl")]
    snv = [json.loads(l) for l in open(uzak / "durum" / "sinav_tr.jsonl")]
    beklenen = [s + 1 for s in range(0, STEPS, EVAL_INT)]
    assert [r["adim"] for r in bpb] == beklenen, [r["adim"] for r in bpb]
    assert [r["adim"] for r in snv] == beklenen, [r["adim"] for r in snv]
    fark_bpb = abs(bpb[0]["bpb"] - ref["bpb"]) / ref["bpb"]
    mt_nll = np.load(f"{IS / 'mt_sinav_nll'}_1.npy")[: len(ref_nll)]
    gecerli = ref_nll > 0
    fark_nll = float(np.max(np.abs(mt_nll[gecerli] - ref_nll[gecerli]) / ref_nll[gecerli]))
    sonuc = {"torch_bpb": ref["bpb"], "mt_bpb": [(r["adim"], round(r["bpb"], 5)) for r in bpb],
             "torch_sinav": {k: ref_sinav[k] for k in ("acc", "acc_bayt")},
             "mt_sinav": [(r["adim"], r["acc"], r["acc_bayt"]) for r in snv],
             "goreli_fark_bpb_adim1": fark_bpb, "sinav_nll_azami_goreli_fark": fark_nll,
             "oturum1_son_kayit": son1["adim"], "oturum2_ilk_adim": ilk2, "sinav_sure_sn": [r["sure_sn"] for r in snv]}
    (IS / "test_sonuc.json").write_text(json.dumps(sonuc, indent=1, ensure_ascii=False))
    print(json.dumps(sonuc, indent=1, ensure_ascii=False))
    assert fark_bpb < 2e-3, f"TR bpb torch ile tutmuyor: {fark_bpb:.2e}"
    assert fark_nll < 2e-3, f"sinav NLL torch ile tutmuyor: {fark_nll:.2e}"
    assert snv[0]["acc"] == ref_sinav["acc"] and snv[0]["acc_bayt"] == ref_sinav["acc_bayt"]
    assert bpb[-1]["bpb"] < bpb[0]["bpb"], "eğitim TR bpb'yi düşürmedi"
    print("TAMAM: iki oturumlu koşu, durma/devam, kayıt eşitleme ve ölçümler tutarlı", flush=True)


if __name__ == "__main__":
    sys.exit(main())
