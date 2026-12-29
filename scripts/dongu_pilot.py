"""Dongu pilotu: egitilmis Qwen3-0.6B-Base'e sonradan dongu takma (ReDAPT/Dory sorusu, Turkce).

Mimari: prelude L/4 katman, cekirdek L/2 katman x P gecis, coda L/4.
Kimlik baslatma: gecis p girdisi z_p = y_{p-1} + gamma_p * h (gamma=0), coda okumasi
r = y_1 + sum_{p>=2} beta_p * (y_p - y_1) (beta=0) -> adim 0'da model birebir orijinal.

Asamalar (ASAMA env, virgulle): olcum0 (ciplak dongu + hiz), egit (KOL=dongu|duz), nicem.
Cikti: $CIKTI/<kol>/ozet.json, egri.jsonl, ckpt/.
"""
import json, math, os, random, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F

CIKTI = os.environ.get("CIKTI", "/kaggle/working/pilot")
MODEL = os.environ.get("MODEL", "Qwen/Qwen3-0.6B-Base")
GECIS = int(os.environ.get("GECIS", "3"))
TOKEN = int(float(os.environ.get("TOKEN", "40e6")))
OLCUM_HER = int(float(os.environ.get("OLCUM_HER", "5e6")))
DIZI = int(os.environ.get("DIZI", "1024"))
MIKRO = int(os.environ.get("MIKRO", "4"))
BIRIK = int(os.environ.get("BIRIK", "8"))
LR = float(os.environ.get("LR", "2e-5"))
LR_KAPI = float(os.environ.get("LR_KAPI", "2e-4"))
SURE_SN = float(os.environ.get("SURE_SN", str(10.3 * 3600)))
TOHUM = int(os.environ.get("TOHUM", "0"))
N_VAL = int(os.environ.get("N_VAL", "400"))


# ------------------------------------------------------------------ model
class DonguQwen(nn.Module):
    def __init__(self, hf, gecis=3):
        super().__init__()
        self.hf = hf
        m = hf.model
        L = len(m.layers)
        self.p_son = L // 4
        self.c_son = L - L // 4
        self.gecis = gecis
        d = hf.config.hidden_size
        self.beta = nn.Parameter(torch.zeros(max(gecis - 1, 1), d))
        self.gamma = nn.Parameter(torch.zeros(max(gecis - 1, 1), d))
        self.ciplak = False      # True: dogrudan besleme (z_p = y_{p-1}, r = y_P), egitimsiz deneme
        self.ckpt = False

    def _katman(self, i, x, pe):
        lay = self.hf.model.layers[i]
        def f(x):
            o = lay(x, attention_mask=None, position_embeddings=pe, use_cache=False)
            return o[0] if isinstance(o, tuple) else o
        if self.ckpt and self.training:
            return torch.utils.checkpoint.checkpoint(f, x, use_reentrant=False)
        return f(x)

    def forward(self, ids, gecis=None):
        P = self.gecis if gecis is None else gecis
        m = self.hf.model
        x = m.embed_tokens(ids)
        pos = torch.arange(ids.shape[1], device=ids.device)[None]
        pe = m.rotary_emb(x, pos)
        for i in range(self.p_son):
            x = self._katman(i, x, pe)
        h = x
        ys, z = [], h
        for p in range(P):
            if p > 0:
                z = ys[-1] if self.ciplak else ys[-1] + self.gamma[p - 1].to(h.dtype) * h
            y = z
            for i in range(self.p_son, self.c_son):
                y = self._katman(i, y, pe)
            ys.append(y)
        if self.ciplak:
            r = ys[-1]
        else:
            r = ys[0]
            for p in range(1, P):
                r = r + self.beta[p - 1].to(r.dtype) * (ys[p] - ys[0])
        for i in range(self.c_son, len(m.layers)):
            r = self._katman(i, r, pe)
        return self.hf.lm_head(m.norm(r))


# ------------------------------------------------------------------ veri
def tr_akis(tok, atla):
    from datasets import load_dataset
    d = load_dataset("epfml/FineWeb2-HQ", "tur_Latn", split="train", streaming=True)
    tampon, n = [], 0
    for r in d:
        n += 1
        if n <= atla:
            continue
        tampon.extend(tok(r["text"])["input_ids"] + [tok.eos_token_id])
        while len(tampon) >= DIZI * MIKRO:
            blok = torch.tensor(tampon[:DIZI * MIKRO]).view(MIKRO, DIZI)
            tampon = tampon[DIZI * MIKRO:]
            yield blok


def val_seti(tok):
    from datasets import load_dataset
    d = load_dataset("epfml/FineWeb2-HQ", "tur_Latn", split="train", streaming=True)
    out = []
    for i, r in enumerate(d):
        if i >= N_VAL:
            break
        out.append((tok(r["text"])["input_ids"][:DIZI], len(r["text"][:200000].encode())))
    return out


@torch.no_grad()
def bpb(model, val, dev, gecis):
    model.eval()
    nll, bayt = 0.0, 0
    for ids, _ in val:
        if len(ids) < 8:
            continue
        x = torch.tensor(ids, device=dev)[None]
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            lo = model(x[:, :-1], gecis=gecis).float()
        nll += F.cross_entropy(lo[0], x[0, 1:], reduction="sum").item()
        bayt += len(TOK.decode(ids[1:]).encode())
    return nll / math.log(2) / max(bayt, 1)


# ------------------------------------------------------------------ 575 TR seti (dory_sinav.py ile ayni ornekler)
def _rng_sec(og, n):
    if len(og) <= n:
        return og
    r = random.Random(0)
    idx = sorted(r.sample(range(len(og)), n))
    return [og[i] for i in idx]


def sinav():
    import ast
    from huggingface_hub import hf_hub_download
    from datasets import load_dataset
    og = []
    arc = json.load(open(hf_hub_download("BILGEM-AI/ARC-Challenge-TR", "ARC-Challenge-TR.json", repo_type="dataset"), encoding="utf-8"))
    a = []
    for i, r in enumerate(arc):
        c = r["choices translated"]; lab = list(c["label"])
        if r["answerKey"] not in lab or len(lab) > 5:
            continue
        a.append(("arc_tr", r["question translated"], list(c["text"]), lab.index(r["answerKey"]), None))
    og += _rng_sec(a, 200)
    for k in ("Biology", "Chemistry", "Geography", "History", "Mathematics", "Philosophy", "Physics",
              "Religion and Ethics", "Turkish Language and Literature"):
        d = json.load(open(hf_hub_download("AYueksel/TurkishMMLU", f"test/TurkishMMLU_{k}.json", repo_type="dataset"), encoding="utf-8"))
        m = []
        for r in d:
            sec = r["choices"]; sec = ast.literal_eval(sec) if isinstance(sec, str) else list(sec)
            m.append(("mmlu_tr", r["question"], [str(x) for x in sec], "ABCDE".index(r["answer"].strip()), None))
        og += _rng_sec(m, 25)
    b = []
    for r in load_dataset("facebook/belebele", "tur_Latn", split="test"):
        sec = [r[f"mc_answer{j}"] for j in range(1, 5)]
        b.append(("belebele_tr", r["question"], sec, int(r["correct_answer_num"]) - 1, r["flores_passage"]))
    og += _rng_sec(b, 150)
    return og


def istem(s):
    alan, soru, sec, _, pasaj = s
    harf = "ABCDE"[:len(sec)]
    p = f"Metin: {pasaj}\n\n" if pasaj else ""
    p += f"Soru: {soru}\n" + "".join(f"{h}) {t}\n" for h, t in zip(harf, sec)) + "Cevap:"
    return p, harf


@torch.no_grad()
def sinav_olc(model, S, dev, gecis):
    model.eval()
    harf_id = {h: TOK(" " + h)["input_ids"][-1] for h in "ABCDE"}
    dogru, pdog, alan = 0, 0.0, {}
    cevap = []
    for s in S:
        p, harf = istem(s)
        x = torch.tensor(TOK(p)["input_ids"][-2048:], device=dev)[None]
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            lo = model(x, gecis=gecis)[0, -1].float()
        sk = torch.stack([lo[harf_id[h]] for h in harf])
        pr = sk.softmax(0)
        ok = int(sk.argmax().item() == s[3])
        dogru += ok; pdog += pr[s[3]].item()
        a = alan.setdefault(s[0], [0, 0]); a[0] += ok; a[1] += 1
        cevap.append(ok)
    return {"dogru": dogru, "n": len(S), "oran": round(dogru / len(S), 4), "p_dogru": round(pdog / len(S), 4),
            "alan": alan, "cevap": cevap}


# ------------------------------------------------------------------ yardimcilar
def yukle(dev):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    global TOK
    TOK = AutoTokenizer.from_pretrained(MODEL)
    hf = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32, attn_implementation="sdpa")
    return DonguQwen(hf, GECIS).to(dev)


def yaz(yol, obj):
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    json.dump(obj, open(yol, "w"), ensure_ascii=False, indent=1)


@torch.no_grad()
def rtn3_cekirdek(model, grup=128):
    """Cekirdek katmanlarin dogrusal agirliklarina grup basina RTN 3 bit (simetrik, 8 seviye)."""
    for i in range(model.p_son, model.c_son):
        for mod in model.hf.model.layers[i].modules():
            if isinstance(mod, nn.Linear):
                w = mod.weight.data
                o, k = w.shape
                g = w.view(o, k // grup, grup)
                s = g.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 3.5
                q = (g / s - 0.5).round().clamp(-4, 3) + 0.5
                mod.weight.data = (q * s).view(o, k)


# ------------------------------------------------------------------ asamalar
def olcum0(dev, S, val):
    model = yukle(dev)
    out = {"model": MODEL, "katman": len(model.hf.model.layers), "prelude": model.p_son,
           "cekirdek": model.c_son - model.p_son}
    # kimlik baslatma kontrolu: 1 ve 3 gecis ayni cikti vermeli
    x = torch.tensor(TOK("Merhaba dünya, bugün hava")["input_ids"], device=dev)[None]
    with torch.no_grad():
        out["kimlik_fark"] = (model(x, gecis=1) - model(x, gecis=3)).abs().max().item()
    out["orijinal"] = {"sinav": sinav_olc(model, S, dev, 1), "bpb": bpb(model, val, dev, 1)}
    model.ciplak = True
    for g in (2, 3):
        out[f"ciplak_{g}"] = {"sinav": sinav_olc(model, S, dev, g), "bpb": bpb(model, val, dev, g)}
    model.ciplak = False
    # hiz: ileri gecis sn / token (DIZI uzunlugunda, autocast)
    hiz = {}
    xx = torch.randint(0, 1000, (1, DIZI), device=dev)
    for g in (1, 2, 3):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            model(xx, gecis=g)
            if dev == "cuda": torch.cuda.synchronize()
            t = time.time()
            for _ in range(3):
                model(xx, gecis=g)
            if dev == "cuda": torch.cuda.synchronize()
        hiz[g] = round(DIZI * 3 / (time.time() - t), 1)
    out["ileri_tok_sn"] = hiz
    # KV analitik (gecis basina ayri KV vs son gecis KV), 2B ikiz varsayimi: 28 katman, 8 KV basi, 128 boyut, 8K baglam, fp16
    kv_kat = 2 * 8 * 128 * 2 * 8192 / 2**20  # MiB / katman
    L = 28; c = L - 2 * (L // 4)
    out["kv_mib_8k_2b"] = {"dongusuz": round(L * kv_kat), "gecis_basina_ayri_3": round((L + 2 * c) * kv_kat),
                           "son_gecis_kv_3": round(L * kv_kat)}
    yaz(f"{CIKTI}/olcum0.json", out)
    del model
    import gc; gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    print("OLCUM0", json.dumps({k: (v if not isinstance(v, dict) or "sinav" not in v else
          {"oran": v["sinav"]["oran"], "bpb": round(v["bpb"], 4)}) for k, v in out.items()}, ensure_ascii=False), flush=True)


def egit(dev, S, val, kol):
    torch.manual_seed(TOHUM); random.seed(TOHUM)
    model = yukle(dev)
    model.ckpt = True
    G = GECIS if kol == "dongu" else 1
    kapi = [model.beta, model.gamma]
    ana = [p for n, p in model.named_parameters() if not n.startswith(("beta", "gamma"))]
    opt = torch.optim.AdamW([{"params": ana, "lr": LR, "weight_decay": 0.01},
                             {"params": kapi, "lr": LR_KAPI, "weight_decay": 0.0}], betas=(0.9, 0.95))
    olcek = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    adim_tok = DIZI * MIKRO * BIRIK
    toplam = TOKEN // adim_tok
    isinma = max(1, toplam // 50)
    def lr_k(s):
        return s / isinma if s < isinma else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - isinma) / max(1, toplam - isinma)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_k)
    d = f"{CIKTI}/{kol}"
    os.makedirs(d, exist_ok=True)
    egri = open(f"{d}/egri.jsonl", "a")
    t0 = time.time(); akis = tr_akis(TOK, N_VAL); gorulen = 0; sonraki = 0; kayip_ort = None; nan = 0

    def olc(adim):
        r = {"adim": adim, "token": gorulen, "sn": round(time.time() - t0), "kayip": kayip_ort,
             "beta_norm": model.beta.norm().item(), "gamma_norm": model.gamma.norm().item()}
        gs = (1, 2, 3) if kol == "dongu" else (1,)
        for g in gs:
            s = sinav_olc(model, S, dev, g)
            r[f"g{g}"] = {k: s[k] for k in ("dogru", "oran", "p_dogru", "alan")}
            r[f"g{g}"]["cevap"] = "".join(map(str, s["cevap"]))
            r[f"g{g}"]["bpb"] = round(bpb(model, val, dev, g), 4)
        egri.write(json.dumps(r, ensure_ascii=False) + "\n"); egri.flush()
        print("OLCUM", kol, json.dumps({k: (v if not isinstance(v, dict) else {"oran": v["oran"], "p": v["p_dogru"], "bpb": v["bpb"]})
                                        for k, v in r.items()}), flush=True)
        model.train()

    for adim in range(toplam):
        if gorulen >= sonraki:
            olc(adim); sonraki += OLCUM_HER
        model.train()
        opt.zero_grad(set_to_none=True)
        top = 0.0
        for _ in range(BIRIK):
            x = next(akis).to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                lo = model(x[:, :-1], gecis=G)
                loss = F.cross_entropy(lo.float().reshape(-1, lo.shape[-1]), x[:, 1:].reshape(-1)) / BIRIK
            olcek.scale(loss).backward()
            top += loss.item()
            gorulen += x.numel()
        if not math.isfinite(top):
            nan += 1
        olcek.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        olcek.step(opt); olcek.update(); sched.step()
        kayip_ort = top if kayip_ort is None else 0.98 * kayip_ort + 0.02 * top
        if adim % 20 == 0:
            print(f"{kol} adim {adim}/{toplam} tok {gorulen/1e6:.1f}M kayip {kayip_ort:.4f} beta {model.beta.norm().item():.4f} "
                  f"{gorulen/(time.time()-t0):.0f} tok/sn nan {nan}", flush=True)
        if time.time() - t0 > SURE_SN:
            print("SURE SINIRI", flush=True)
            break
    olc(adim + 1)
    # emek copa gitmez: ckpt
    torch.save({"model": {k: v.half() for k, v in model.state_dict().items()}, "adim": adim + 1, "token": gorulen,
                "kol": kol, "gecis": G}, f"{d}/ckpt.pt")
    # nicem: cekirdek RTN 3 bit (grup 128)
    rtn3_cekirdek(model)
    nic = {}
    for g in ((1, 3) if kol == "dongu" else (1,)):
        s = sinav_olc(model, S, dev, g)
        nic[f"g{g}"] = {"oran": s["oran"], "p_dogru": s["p_dogru"], "bpb": round(bpb(model, val, dev, g), 4)}
    yaz(f"{d}/ozet.json", {"kol": kol, "adim": adim + 1, "token": gorulen, "sure_sn": round(time.time() - t0),
                           "nan_adim": nan, "rtn3_cekirdek_g128": nic})
    print("BITTI", kol, nic, flush=True)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    asama = os.environ.get("ASAMA", "olcum0").split(",")
    global TOK
    from transformers import AutoTokenizer
    TOK = AutoTokenizer.from_pretrained(MODEL)
    S = sinav()
    if int(os.environ.get("N_SINAV", "0")):
        S = S[:int(os.environ["N_SINAV"])]
    val = val_seti(TOK)
    print("sinav", len(S), "val", len(val), "dev", dev, flush=True)
    if "olcum0" in asama:
        olcum0(dev, S, val)
    if "egit" in asama:
        egit(dev, S, val, os.environ.get("KOL", "dongu"))


if __name__ == "__main__":
    main()
