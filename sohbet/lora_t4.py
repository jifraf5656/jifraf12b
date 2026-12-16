"""JIFRAF-2B sohbet SFT, tek GPU (Kaggle T4) LoRA yolu.

Girdi:
  --hf     sozluk_genislet.py çıktısı (faz 1 ağırlıkları + sohbet tokenlarıyla genişletilmiş sözlük)
  --veri   hazirla_sft.py çıktısı (train/*.parquet, val/*.parquet: inputs, targets; targets'ta kayıp
           dışı konumlar 'maske' kimliğinde). TPU yolu ile aynı veri.
Eğitilenler:
  - tüm doğrusal katmanlarda LoRA (q,k,v,o,gate,up,down)
  - yalnız YENİ sohbet tokenlarının gömme ve çıkış satırları (küçük fark tabloları; asıl matrisler donuk)
  - logit bias vektörü (64K, ucuz)
Kayıp: yalnız asistan tokenları (MaxText ShiftData ile aynı kaydırma: konum i, ids[i+1]'i tahmin eder,
targets[i+1] != maske ise kayba girer). Bir optimizasyon adımındaki tüm asistan tokenlarının ortalaması.
T4 bf16 desteklemez: taban ağırlıklar fp16, LoRA/fark/bias fp32, autocast fp16 + GradScaler.
Kaggle oturumu kesilirse --out'taki son kayıttan kaldığı yerden devam eder.
Sonunda LoRA'yı fp32'de birleştirip --out/birlesik altına HF dizini yazar (degerlendir.py ve hf2mt.py ile okunur).

Kullanım:
  python lora_t4.py --hf sohbet_hf --veri sft_veri --out lora_cikti [--epoch 2 --lr 2e-4 --rank 64]
  python lora_t4.py --hf sohbet_hf --out lora_cikti --yalniz-birlestir
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HEDEF_MODULLER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------------------- veri
def parquet_oku(dizin: str) -> list[tuple[list[int], list[int]]]:
    import pyarrow.parquet as pq
    out = []
    for f in sorted(glob.glob(os.path.join(dizin, "*.parquet"))):
        t = pq.read_table(f, columns=["inputs", "targets"]).to_pydict()
        out += list(zip(t["inputs"], t["targets"]))
    if not out:
        raise SystemExit(f"veri yok: {dizin}")
    return out


def topluluklar(ornek: list, butce: int, rng: random.Random) -> list[list[int]]:
    """Uzunluğa göre gruplanmış toplu dizinler; her toplu ≤ butce token (dolgu dahil)."""
    sira = list(range(len(ornek)))
    rng.shuffle(sira)
    # yerel sıralama: 50'lik pencerelerde uzunluğa göre (dolguyu azaltır, karıştırmayı korur)
    pen = 50 * 32
    sira = [i for k in range(0, len(sira), pen) for i in sorted(sira[k:k + pen], key=lambda j: len(ornek[j][0]))]
    tl, cur, uz = [], [], 0
    for i in sira:
        L = len(ornek[i][0])
        if cur and max(uz, L) * (len(cur) + 1) > butce:
            tl.append(cur); cur, uz = [], 0
        cur.append(i); uz = max(uz, L)
    if cur:
        tl.append(cur)
    rng.shuffle(tl)
    return tl


def toplu_kur(ornek, idx, maske):
    L = max(len(ornek[i][0]) for i in idx)
    ids = torch.zeros((len(idx), L), dtype=torch.long)
    hedef = torch.full((len(idx), L), -100, dtype=torch.long)
    for j, i in enumerate(idx):
        x, y = ornek[i]
        ids[j, :len(x)] = torch.tensor(x)
        y = torch.tensor(y)
        h = torch.where(y != maske, y, torch.full_like(y, -100))
        hedef[j, :len(x) - 1] = h[1:]
    return ids, hedef


# ---------------------------------------------------------------------------- model
class YeniSatirlar(torch.nn.Module):
    """Yeni token satırları için fp32 fark tabloları + tam logit bias (hepsi eğitilir)."""

    def __init__(self, yeni_ids: list[int], d: int, bias: torch.Tensor):
        super().__init__()
        self.register_buffer("yeni", torch.tensor(yeni_ids, dtype=torch.long), persistent=True)
        self.d_emb = torch.nn.Parameter(torch.zeros(len(yeni_ids), d))
        self.d_head = torch.nn.Parameter(torch.zeros(len(yeni_ids), d))
        self.bias = torch.nn.Parameter(bias.float().clone())
        self._ids = None

    def bagla(self, model):
        emb, head = model.get_input_embeddings(), model.get_output_embeddings()
        V = head.weight.shape[0]
        harita = torch.full((V,), -1, dtype=torch.long)
        harita[self.yeni.cpu()] = torch.arange(len(self.yeni))
        self.register_buffer("harita", harita.to(self.yeni.device), persistent=False)

        def emb_kanca(mod, girdi, cikti):
            ids = girdi[0]
            k = self.harita[ids]
            m = k >= 0
            if m.any():
                ek = torch.zeros(cikti.shape, dtype=torch.float32, device=cikti.device)
                ek[m] = self.d_emb[k[m]]
                cikti = (cikti.float() + ek).to(cikti.dtype)
            return cikti

        def head_kanca(mod, girdi, cikti):
            h = girdi[0]
            lg = cikti.float()
            lg[..., self.yeni] = lg[..., self.yeni] + h.float() @ self.d_head.t()
            return lg + self.bias

        emb.register_forward_hook(emb_kanca)
        head.register_forward_hook(head_kanca)


def model_kur(hf: Path, cihaz: str, a, egitim: bool = True):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    oz = json.load(open(hf / "ozel_tokenlar.json"))
    yeni = [oz["ozel"][t] for t in oz["ozel"]]  # 10 sohbet tokenı; yedek (<|reserved_sohbet_i|>) satırlar eğitilmez
    model = AutoModelForCausalLM.from_pretrained(str(hf), torch_dtype=torch.float16 if cihaz == "cuda" else torch.float32)
    model.to(cihaz)
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    b = hf / "logit_bias.npy"
    V = model.get_output_embeddings().weight.shape[0]
    bias = torch.tensor(np.load(b).astype(np.float32).reshape(-1)) if b.exists() else torch.zeros(V)
    ys = YeniSatirlar(yeni, model.config.hidden_size, bias).to(cihaz)
    if a.grad_checkpoint and egitim:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=HEDEF_MODULLER,
                     bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():  # LoRA ağırlıkları fp32 (GradScaler fp16 gradyanı açamaz)
        if p.requires_grad:
            p.data = p.data.float()
    ys.bagla(model)
    return model, ys, oz


def ileri(model, ids, hedef, cihaz):
    """Toplam kayıp (yalnız hedefli konumlar) ve hedef sayısı. Çıkış katmanı yalnız kayba giren
    konumlarda hesaplanır: 64K sözlükte tam logit tensörü T4 belleğini boşa harcar."""
    h = hedef.to(cihaz)
    sec = h != -100
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(cihaz == "cuda")):
        gizli = model.get_base_model().model(input_ids=ids.to(cihaz)).last_hidden_state
        lg = model.get_output_embeddings()(gizli[sec])  # kanca: yeni satır farkı + logit bias, fp32
    return F.cross_entropy(lg.float(), h[sec], reduction="sum"), int(sec.sum())


@torch.no_grad()
def val_kayip(model, ornek, maske, cihaz, butce):
    model.eval()
    top, n = 0.0, 0
    for idx in topluluklar(ornek, butce, random.Random(0)):
        k, m = ileri(model, *toplu_kur(ornek, idx, maske), cihaz)
        top += k.item(); n += m
    model.train()
    return top / max(n, 1)


def lr_carpan(adim, toplam, isinma, son_oran):
    if adim < isinma:
        return (adim + 1) / isinma
    p = min(1.0, (adim - isinma) / max(1, toplam - isinma))
    return son_oran + (1 - son_oran) * 0.5 * (1 + math.cos(math.pi * p))


# ---------------------------------------------------------------------------- kayıt
def kaydet(out: Path, model, ys, opt, scaler, durum):
    tmp = out / "kayit.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    model.save_pretrained(str(tmp / "lora"))
    torch.save({"ys": ys.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "durum": durum},
               tmp / "egitim.pt")
    son = out / "kayit"
    if son.exists():
        shutil.rmtree(son)
    tmp.rename(son)


def birlestir(hf: Path, out: Path, kayit: Path):
    """LoRA + yeni satır farkları + bias'ı fp32'de tabana gömer -> out/birlesik (HF dizini)."""
    from transformers import AutoModelForCausalLM
    from peft import PeftModel

    base = AutoModelForCausalLM.from_pretrained(str(hf), torch_dtype=torch.float32)
    dtype_kayit = json.load(open(hf / "config.json")).get("dtype") or json.load(open(hf / "config.json")).get("torch_dtype")
    m = PeftModel.from_pretrained(base, str(kayit / "lora")).merge_and_unload()
    sd = torch.load(kayit / "egitim.pt", map_location="cpu")["ys"]
    with torch.no_grad():
        yeni = sd["yeni"]
        m.get_input_embeddings().weight[yeni] += sd["d_emb"]
        m.get_output_embeddings().weight[yeni] += sd["d_head"]
    hedef = out / "birlesik"
    if hedef.exists():
        shutil.rmtree(hedef)
    if dtype_kayit in ("bfloat16", "float16"):
        m = m.to(getattr(torch, dtype_kayit))
    m.save_pretrained(str(hedef), safe_serialization=True)
    np.save(hedef / "logit_bias.npy", sd["bias"].float().numpy())
    for f in os.listdir(hf):  # tokenizer, ozel_tokenlar.json, özet dosyaları
        if not (hedef / f).exists() and os.path.isfile(hf / f) and not f.endswith(".safetensors") and f != "logit_bias.npy":
            shutil.copy(hf / f, hedef / f)
    print(f"[lora] birleşik model -> {hedef}", flush=True)
    return hedef


# ---------------------------------------------------------------------------- ana
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", type=Path, required=True)
    ap.add_argument("--veri", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epoch", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-yeni", type=float, default=1e-3, help="yeni token satırları ve bias")
    ap.add_argument("--isinma", type=float, default=0.03)
    ap.add_argument("--son-oran", type=float, default=0.1)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--toplu-token", type=int, default=8192, help="ileri geçiş başına token (dolgu dahil)")
    ap.add_argument("--birikim", type=int, default=4, help="optimizasyon adımı başına toplu sayısı")
    ap.add_argument("--eval-aralik", type=int, default=200)
    ap.add_argument("--kayit-aralik", type=int, default=200)
    ap.add_argument("--azami-adim", type=int, default=0, help="deneme için adım sınırı")
    ap.add_argument("--azami-dk", type=float, default=0, help="bu kadar dakikada kaydedip çık (Kaggle 12 sa sınırı)")
    ap.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--tohum", type=int, default=20261216)
    ap.add_argument("--yalniz-birlestir", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.yalniz_birlestir:
        birlestir(a.hf, a.out, a.out / "kayit")
        return
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.tohum)
    oz = json.load(open(a.hf / "ozel_tokenlar.json"))
    maske = oz["maske"]
    meta = json.load(open(a.veri / "meta.json")) if (a.veri / "meta.json").exists() else {}
    if meta and meta.get("vocab") != oz["vocab"]:
        raise SystemExit(f"veri sözlüğü {meta.get('vocab')} != model {oz['vocab']}")
    tr, va = parquet_oku(str(a.veri / "train")), parquet_oku(str(a.veri / "val"))
    ep_toplu = len(topluluklar(tr, a.toplu_token, random.Random(a.tohum)))
    toplam = max(1, int(a.epoch * ep_toplu / a.birikim))
    if a.azami_adim:
        toplam = min(toplam, a.azami_adim)
    print(f"[lora] cihaz {cihaz} | train {len(tr)} val {len(va)} | epoch başına {ep_toplu} toplu | {toplam} adım", flush=True)

    model, ys, _ = model_kur(a.hf, cihaz, a)
    lora_p = [p for n, p in model.named_parameters() if p.requires_grad]
    n_lora = sum(p.numel() for p in lora_p)
    print(f"[lora] eğitilen: LoRA {n_lora/1e6:.1f}M + yeni satır {2*ys.d_emb.numel()/1e3:.0f}K + bias {ys.bias.numel()/1e3:.0f}K",
          flush=True)
    opt = torch.optim.AdamW([{"params": lora_p, "lr": a.lr, "weight_decay": a.wd},
                             {"params": list(ys.parameters()), "lr": a.lr_yeni, "weight_decay": 0.0}],
                            betas=(0.9, 0.95), eps=1e-8)
    for g in opt.param_groups:
        g["lr0"] = g["lr"]
    scaler = torch.amp.GradScaler("cuda", enabled=(cihaz == "cuda"))
    durum = {"adim": 0, "epoch": 0, "toplu_sira": 0, "gecmis": []}
    kayit = a.out / "kayit"
    if kayit.exists():
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(kayit / "lora" / "adapter_model.safetensors")))
        e = torch.load(kayit / "egitim.pt", map_location=cihaz)
        ys.load_state_dict(e["ys"]); opt.load_state_dict(e["opt"]); scaler.load_state_dict(e["scaler"])
        durum = e["durum"]
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()
        print(f"[lora] devam: adım {durum['adim']}, epoch {durum['epoch']}, sıra {durum['toplu_sira']}", flush=True)

    isinma = max(1, int(a.isinma * toplam))
    t0 = time.time()
    model.train()
    if durum["adim"] == 0:
        v0 = val_kayip(model, va, maske, cihaz, a.toplu_token)
        print(f"[lora] adım 0 val {v0:.4f}", flush=True)
        durum["gecmis"].append({"adim": 0, "val": v0})
    bitti = durum["adim"] >= toplam
    while not bitti:
        tl = topluluklar(tr, a.toplu_token, random.Random(a.tohum + durum["epoch"]))
        while durum["toplu_sira"] + a.birikim <= len(tl):
            grup = tl[durum["toplu_sira"]:durum["toplu_sira"] + a.birikim]
            toplu = [toplu_kur(tr, idx, maske) for idx in grup]
            n_tok = sum(int((h != -100).sum()) for _, h in toplu)
            top_k = 0.0
            for ids, h in toplu:
                k, _ = ileri(model, ids, h, cihaz)
                scaler.scale(k / max(n_tok, 1)).backward()
                top_k += k.item()
            c = lr_carpan(durum["adim"], toplam, isinma, a.son_oran)
            for g in opt.param_groups:
                g["lr"] = g["lr0"] * c
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(lora_p + list(ys.parameters()), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            durum["adim"] += 1; durum["toplu_sira"] += a.birikim
            s = durum["adim"]
            if s % 10 == 0 or s == 1:
                print(f"[lora] adım {s}/{toplam} kayıp {top_k/max(n_tok,1):.4f} gnorm {float(gn):.3f} lr {opt.param_groups[0]['lr']:.2e} "
                      f"asistan_tok {n_tok} ({time.time()-t0:.0f} sn)", flush=True)
            if s % a.eval_aralik == 0 or s == toplam:
                v = val_kayip(model, va, maske, cihaz, a.toplu_token)
                durum["gecmis"].append({"adim": s, "val": v})
                print(f"[lora] adım {s} val {v:.4f}", flush=True)
            sure_doldu = a.azami_dk and (time.time() - t0) > a.azami_dk * 60
            if s % a.kayit_aralik == 0 or s == toplam or sure_doldu:
                kaydet(a.out, model, ys, opt, scaler, durum)
            if s >= toplam:
                bitti = True
                break
            if sure_doldu:
                print("[lora] süre doldu; kaydedildi, sonraki oturumda devam edilecek", flush=True)
                return
        if not bitti:
            durum["epoch"] += 1; durum["toplu_sira"] = 0
    json.dump(durum["gecmis"], open(a.out / "gecmis.json", "w"))
    del model, opt
    if cihaz == "cuda":
        torch.cuda.empty_cache()
    birlestir(a.hf, a.out, kayit)


if __name__ == "__main__":
    main()
