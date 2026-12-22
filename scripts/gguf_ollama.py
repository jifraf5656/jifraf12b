"""JIFRAF-2B sohbet modeli (sft_hf) -> standart llama.cpp / Ollama GGUF (qwen3 mimarisi, yamasız).

Neden: JIFRAF uygulaması modelleri Ollama ile çalıştırır ve gölge aday kapısıyla ölçer. Ollama'da özel llama.cpp yaması
(nicem-gguf-w3h128 dalındaki "jifraf" mimarisi) yok. Standart qwen3 mimarisine iki engel var:
  1. Çıkış logit bias'ı: llama.cpp'nin qwen3 grafiğinde output.bias yok. Bias atılınca TR bpb 1,20 -> 1,56 oluyordu.
     Çözüm ("katla"): son RMSNorm çıkışı h'de neredeyse sabit bir yön u aranır (h.u ~ 1). Sonra
     W' = W + b u^T  =>  W' h = W h + (h.u) b ~ W h + b.  u en küçük kareler (ridge) ile bulunur, istenirse KL ile inceltilir.
     Yalnız lm_head değişir; gövde aynı.
  2. 64K SentencePiece unigram sözlüğü: GGUF'a "t5" (UGM, Viterbi + precompiled charsmap) olarak yazılır.
     "llama" (SPM) türü de seçilebilir; hangisinin PyTorch kodlamasıyla birebir aynı olduğunu "sozluk_sina" ölçer.

Alt komutlar (her biri JSON özet yazar):
  katla      --hf SFT_HF --veri sohbet.jsonl --cikis KATLI_HF [--n-kalib 60000 --n-test 20000 --kl-adim 200]
  donustur   --hf KATLI_HF --llama-cpp LLAMA_DIR --cikis model-f16.gguf [--sozluk t5|llama] [--yalniz-sozluk]
  sozluk_sina --gguf sozluk.gguf --hf KATLI_HF --llama-cpp LLAMA_DIR --veri sohbet.jsonl [--n 2000]
  ppl_kiyas  --hf SFT_HF --katli KATLI_HF --gguf a.gguf [b.gguf ...] --metin metin.txt --llama-cpp LLAMA_DIR
  modelfile  --gguf model.gguf --cikis Modelfile [--sistem "..."]

Sohbet şablonu (sohbet/sablon.py ile aynı): [sep]<|system|>S<|end|><|user|>U<|end|><|assistant|>A<|end|>...
[sep] = BOS (llama.cpp kendisi ekler), durdurma <|end|> (EOS).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROL = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>", "tool": "<|tool_result|>"}


def yaz_json(yol, veri):
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    Path(yol).write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(veri, ensure_ascii=False)[:3000], flush=True)


def ozel_oku(hf: Path) -> dict:
    return json.loads((hf / "ozel_tokenlar.json").read_text(encoding="utf-8"))


def sp_oku(yol: Path):
    import sentencepiece as spm
    return spm.SentencePieceProcessor(model_file=str(yol))


def sohbet_oku(yol: Path, n: int | None = None, atla: int = 0):
    """jsonl satırları: {"messages": [{"role", "content"}, ...]} (araç çağrılı olanlar atlanır: Ollama şablonu düz metin)."""
    out = []
    with open(yol, encoding="utf-8") as f:
        for i, s in enumerate(f):
            if i < atla:
                continue
            try:
                o = json.loads(s)
            except json.JSONDecodeError:
                continue
            msj = o.get("messages") or []
            if not msj or o.get("tools") or any(m.get("tool_calls") or m.get("role") not in ROL for m in msj):
                continue
            if any(not isinstance(m.get("content"), str) or "<|" in m["content"] for m in msj):
                continue
            out.append(msj)
            if n and len(out) >= n:
                break
    return out


def kodla(sp, oz: dict, msj: list[dict], istem: bool = False) -> list[int]:
    """sohbet/sablon.py Sablon.kodla / istem ile aynı kimlikler (içerik ayrı ayrı sp.encode)."""
    o = oz["ozel"]
    ids = [oz["sep"]]
    for m in msj:
        ids += [o[ROL[m["role"]]]] + list(sp.encode(m["content"])) + [o["<|end|>"]]
    if istem:
        ids.append(o["<|assistant|>"])
    return ids


def metin(msj: list[dict], istem: bool = False) -> str:
    """Ollama/llama.cpp tarafında oluşan düz istem metni (BOS hariç; llama.cpp ekler)."""
    s = "".join(f"{ROL[m['role']]}{m['content']}<|end|>" for m in msj)
    return s + ("<|assistant|>" if istem else "")


# ---------------------------------------------------------------------------------------------------- katla
def katla(a):
    import torch
    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    torch.set_num_threads(os.cpu_count() or 4)
    hf = Path(a.hf)
    oz = ozel_oku(hf)
    sp = sp_oku(hf / "tok_64k.model")
    b = torch.tensor(np.load(hf / "logit_bias.npy").astype(np.float32).reshape(-1))
    m = AutoModelForCausalLM.from_pretrained(str(hf), torch_dtype=torch.float32)
    m.eval()
    W = m.lm_head.weight.data.float()
    V, d = W.shape
    assert b.numel() == V, (b.numel(), V)

    # gizli durumlar: sohbet biçiminde (gerçek kullanım) örnekler
    hedef = a.n_kalib + a.n_test
    H, Y, parca = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for msj in sohbet_oku(Path(a.veri), atla=a.atla):
            ids = kodla(sp, oz, msj)[: a.azami]
            if len(ids) < 8:
                continue
            x = torch.tensor(ids)[None]
            h = m.model(input_ids=x).last_hidden_state[0].float()  # son RMSNorm sonrası (HF Qwen3)
            H.append(h[:-1]); Y.append(x[0, 1:])
            parca.append(len(ids) - 1)
            if sum(parca) >= hedef:
                break
    H = torch.cat(H); Y = torch.cat(Y)
    n_k = min(a.n_kalib, int(len(H) * a.n_kalib / hedef))
    Hk, Ht, Yt = H[:n_k], H[n_k:], Y[n_k:]
    print(f"[katla] gizli durum {len(H)} token ({time.time()-t0:.0f} sn), kalibrasyon {len(Hk)}, test {len(Ht)}", flush=True)

    # en küçük kareler: Hk u ~ 1   (ridge, d x d sistem)
    Hd = Hk.double()
    A = Hd.T @ Hd
    lam = a.ridge * A.diagonal().mean()
    u = torch.linalg.solve(A + lam * torch.eye(d, dtype=torch.float64), Hd.T @ torch.ones(len(Hd), dtype=torch.float64)).float()

    def olc(u_, Hs, Ys, parca_boy=2048):
        """nats/token: gerçek bias, katlı, bias'sız; KL(gerçek||katlı), en olası token uyumu."""
        top = {"gercek": 0.0, "katli": 0.0, "biassiz": 0.0, "kl": 0.0, "top1": 0}
        with torch.no_grad():
            for i in range(0, len(Hs), parca_boy):
                h, y = Hs[i:i + parca_boy], Ys[i:i + parca_boy]
                z = h @ W.T
                lg = {"gercek": z + b, "katli": z + (h @ u_)[:, None] * b, "biassiz": z}
                lp = {k: torch.log_softmax(v, -1) for k, v in lg.items()}
                for k in ("gercek", "katli", "biassiz"):
                    top[k] += -lp[k].gather(1, y[:, None]).sum().item()
                top["kl"] += (lp["gercek"].exp() * (lp["gercek"] - lp["katli"])).sum().item()
                top["top1"] += (lg["gercek"].argmax(-1) == lg["katli"].argmax(-1)).sum().item()
        n = len(Hs)
        return {k: (v / n) for k, v in top.items()}

    hu = Ht @ u
    ozet = {"V": V, "d": d, "n_kalib": len(Hk), "n_test": len(Ht), "ridge": a.ridge,
            "hu_test_ort": hu.mean().item(), "hu_test_std": hu.std().item(),
            "en_kucuk_kareler": olc(u, Ht, Yt)}

    if a.kl_adim > 0:  # u'yu doğrudan KL(gerçek || katlı) ile incelt (d parametre, ucuz)
        u_p = torch.nn.Parameter(u.clone())
        opt = torch.optim.Adam([u_p], lr=a.kl_lr)
        g = torch.Generator().manual_seed(0)
        for adim in range(a.kl_adim):
            sec = torch.randint(0, len(Hk), (a.kl_toplu,), generator=g)
            h = Hk[sec]
            z = h @ W.T
            lp_g = torch.log_softmax(z + b, -1)
            lp_k = torch.log_softmax(z + (h @ u_p)[:, None] * b, -1)
            kl = (lp_g.exp() * (lp_g - lp_k)).sum(-1).mean()
            opt.zero_grad(); kl.backward(); opt.step()
            if adim % 50 == 0 or adim == a.kl_adim - 1:
                print(f"[katla] KL adım {adim} kl {kl.item():.5f}", flush=True)
        u_kl = u_p.detach()
        ozet["kl_inceltme"] = olc(u_kl, Ht, Yt)
        if ozet["kl_inceltme"]["kl"] < ozet["en_kucuk_kareler"]["kl"]:
            u = u_kl
            ozet["secilen"] = "kl_inceltme"
        else:
            ozet["secilen"] = "en_kucuk_kareler"
    else:
        ozet["secilen"] = "en_kucuk_kareler"
    s = ozet[ozet["secilen"]]
    ln2 = math.log(2)
    ozet["kayip_nats"] = {"katli_eksi_gercek": s["katli"] - s["gercek"], "biassiz_eksi_gercek": s["biassiz"] - s["gercek"]}
    fark_b = s["biassiz"] - s["gercek"]  # bias'ın kazandırdığı (gerçek modelde > 0)
    ozet["bias_geri_kazanim_orani"] = (1 - (s["katli"] - s["gercek"]) / fark_b) if fark_b > 1e-6 else None
    ozet["not"] = f"nats/token (bit için / {ln2:.4f})"

    out = Path(a.cikis)
    out.mkdir(parents=True, exist_ok=True)
    m.lm_head.weight.data = (W + b[:, None] * u[None, :]).to(m.lm_head.weight.dtype)
    m.save_pretrained(str(out), safe_serialization=True)
    for f in os.listdir(hf):  # sözlük ve yan dosyalar; ağırlık ve logit_bias.npy hariç (bias artık lm_head içinde)
        if f.endswith(".safetensors") or f.endswith(".index.json") or f == "logit_bias.npy" or not os.path.isfile(hf / f):
            continue
        if not (out / f).exists():
            shutil.copy(hf / f, out / f)
    np.save(out / "katlama_u.npy", u.numpy())
    yaz_json(out / "katlama_ozet.json", ozet)


# ---------------------------------------------------------------------------------------------------- donustur
def _sozluk_yaz(self, tur: str):
    """Qwen3Model.set_vocab yerine: tok_sohbet.model parçaları -> GGUF ("t5" = UGM ya da "llama" = SPM)."""
    from sentencepiece import sentencepiece_model_pb2 as pb

    hf = Path(self.dir_model)
    oz = ozel_oku(hf)
    proto = pb.ModelProto()
    proto.ParseFromString((hf / "tok_sohbet.model").read_bytes())
    V = int(self.hparams["vocab_size"])
    ozel_ids = set(oz["ozel"].values())
    CONTROL, UNUSED = 3, 5  # gguf TokenType ile sentencepiece tipleri aynı numaralı
    toks, skor, tip = [], [], []
    for i, p in enumerate(proto.pieces):
        toks.append(p.piece.encode("utf-8"))
        skor.append(float(p.score))
        t = int(p.type)  # sentencepiece: 1 normal, 2 unk, 3 control, 4 user_defined, 5 unused, 6 byte (gguf ile aynı)
        if i in ozel_ids:
            t = CONTROL
        tip.append(t)
    assert len(toks) <= V, (len(toks), V)
    for i in range(len(toks), V):
        toks.append(f"<|yedek_{i}|>".encode()); skor.append(-1e9); tip.append(UNUSED)
    w = self.gguf_writer
    w.add_tokenizer_model(tur)
    w.add_tokenizer_pre("default")
    w.add_token_list(toks)
    w.add_token_scores(skor)
    w.add_token_types(tip)
    ns = proto.normalizer_spec
    w.add_add_space_prefix(bool(ns.add_dummy_prefix))
    w.add_remove_extra_whitespaces(bool(ns.remove_extra_whitespaces))
    if tur == "t5" and ns.precompiled_charsmap:
        w.add_precompiled_charsmap(ns.precompiled_charsmap)
    w.add_bos_token_id(int(oz["sep"]))
    w.add_eos_token_id(int(oz["ozel"]["<|end|>"]))
    if proto.trainer_spec.unk_id >= 0:
        w.add_unk_token_id(int(proto.trainer_spec.unk_id))
    w.add_pad_token_id(int(oz["maske"]))
    w.add_add_bos_token(True)
    w.add_add_eos_token(False)
    w.add_chat_template(
        "{% for m in messages %}{{ '<|' + m['role'] + '|>' + m['content'] + '<|end|>' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}")


def donustur(a):
    lc = Path(a.llama_cpp).resolve()
    sys.path.insert(0, str(lc)); sys.path.insert(0, str(lc / "gguf-py"))
    import convert_hf_to_gguf as C  # noqa: E402
    try:  # yeni llama.cpp: modeller conversion/ paketinde, tembel yükleniyor
        from conversion import get_model_class
        sinif = get_model_class("Qwen3ForCausalLM")
    except ImportError:
        sinif = C.ModelBase.from_model_architecture("Qwen3ForCausalLM")
    tur = a.sozluk
    sinif.set_vocab = lambda self: _sozluk_yaz(self, tur)
    argv = [str(lc / "convert_hf_to_gguf.py"), str(a.hf), "--outfile", str(a.cikis), "--outtype", a.tip]
    if a.yalniz_sozluk:
        argv.append("--vocab-only")
    sys.argv = argv
    C.main()
    print(f"[donustur] {a.cikis} ({os.path.getsize(a.cikis)/2**20:.0f} MB, sözlük {tur})", flush=True)


# ---------------------------------------------------------------------------------------------------- sozluk_sina
def llama_tokenize(lc: Path, gguf_yol: Path, metinler: list[str]) -> list[list[int]]:
    """llama-tokenize ile metin -> kimlik (BOS dahil, özel tokenlar ayrıştırılır). Her metin ayrı süreç (yalnız sözlük GGUF'u: hızlı)."""
    exe = lc / "build" / "bin" / "llama-tokenize"
    out = []
    for t in metinler:
        r = subprocess.run([str(exe), "-m", str(gguf_yol), "-p", t, "--ids", "--log-disable"],
                           capture_output=True, text=True, check=True)
        satir = [s for s in r.stdout.strip().splitlines() if s.startswith("[")][-1]
        out.append(json.loads(satir))
    return out


def sozluk_sina(a):
    hf = Path(a.hf)
    oz = ozel_oku(hf)
    sp = sp_oku(hf / "tok_64k.model")
    lc = Path(a.llama_cpp)
    msjlar = sohbet_oku(Path(a.veri), n=a.n, atla=a.atla)
    ref = [kodla(sp, oz, m, istem=True) for m in msjlar]
    t0 = time.time()
    got = llama_tokenize(lc, Path(a.gguf), [metin(m, istem=True) for m in msjlar])
    esit = sum(r == g for r, g in zip(ref, got))
    farklar = []
    for m, r, g in zip(msjlar, ref, got):
        if r != g and len(farklar) < 5:
            i = next((k for k, (x, y) in enumerate(zip(r, g)) if x != y), min(len(r), len(g)))
            farklar.append({"konum": i, "beklenen": r[max(0, i - 3): i + 5], "llama": g[max(0, i - 3): i + 5],
                            "beklenen_parca": [sp.id_to_piece(x) if x < sp.get_piece_size() else x for x in r[max(0, i - 3): i + 5]],
                            "llama_parca": [sp.id_to_piece(x) if x < sp.get_piece_size() else x for x in g[max(0, i - 3): i + 5]]})
    # düz metin (özel token yok): içerik tek başına
    duz = [m[-1]["content"] for m in msjlar]
    got_d = llama_tokenize(lc, Path(a.gguf), duz)
    ref_d = [[oz["sep"]] + list(sp.encode(t)) for t in duz]
    esit_d = sum(r == g for r, g in zip(ref_d, got_d))
    yaz_json(a.cikis, {"gguf": str(a.gguf), "n": len(ref), "sohbet_birebir": esit, "sohbet_oran": esit / max(1, len(ref)),
                       "duz_birebir": esit_d, "duz_oran": esit_d / max(1, len(ref_d)), "ilk_farklar": farklar,
                       "sure_sn": round(time.time() - t0)})


# ---------------------------------------------------------------------------------------------------- ppl_kiyas
def ppl_kiyas(a):
    """Aynı metin, aynı kesme kuralı (llama-perplexity: n_ctx parçalar, ilk token BOS, yalnız ikinci yarı puanlanır).
    PyTorch: gerçek bias'lı model, katlı model, bias'sız. llama.cpp: verilen GGUF'lar."""
    import re
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(os.cpu_count() or 4)
    lc = Path(a.llama_cpp)
    hf = Path(a.hf)
    oz = ozel_oku(hf)
    sp = sp_oku(hf / "tok_64k.model")
    txt = Path(a.metin).read_text(encoding="utf-8")
    ids = list(sp.encode(txt))
    n = a.ctx
    parca_say = min(a.parca, len(ids) // n)
    bos = oz["sep"]
    sonuc = {"ctx": n, "parca": parca_say, "token": parca_say * n, "bayt": len(txt.encode()), "pytorch": {}, "llama_cpp": {}}

    b = torch.tensor(np.load(hf / "logit_bias.npy").astype(np.float32).reshape(-1))
    for ad, yol, bias in (("gercek_bias", hf, b), ("biassiz", hf, None), ("katli", Path(a.katli), None)):
        m = AutoModelForCausalLM.from_pretrained(str(yol), torch_dtype=torch.float32); m.eval()
        nll, say = 0.0, 0
        with torch.no_grad():
            for k in range(parca_say):
                x = torch.tensor(ids[k * n:(k + 1) * n]); x[0] = bos
                lg = m(input_ids=x[None]).logits[0].float()
                if bias is not None:
                    lg = lg + bias
                lp = torch.log_softmax(lg[n // 2:-1], -1)
                y = x[n // 2 + 1:]
                nll += -lp.gather(1, y[:, None]).sum().item(); say += len(y)
        sonuc["pytorch"][ad] = {"nll": nll / say, "ppl": math.exp(nll / say)}
        del m
        print(f"[ppl] pytorch {ad}: ppl {math.exp(nll/say):.4f}", flush=True)

    # llama-perplexity metni kendi kodlar; aynı kimlikleri vermesi için metni sp parçalarından değil özgün metinden veriyoruz.
    exe = lc / "build" / "bin" / "llama-perplexity"
    for g in a.gguf:
        r = subprocess.run([str(exe), "-m", str(g), "-f", str(a.metin), "-c", str(n), "--chunks", str(parca_say),
                            "-t", str(os.cpu_count() or 4), "-b", str(n)], capture_output=True, text=True)
        cikti = r.stdout + r.stderr
        mm = re.search(r"Final estimate: PPL = ([0-9.]+)", cikti)
        sonuc["llama_cpp"][Path(g).name] = {"ppl": float(mm.group(1)) if mm else None,
                                            "boyut_mb": round(os.path.getsize(g) / 2**20), "hata": None if mm else cikti[-1500:]}
        print(f"[ppl] llama.cpp {Path(g).name}: {sonuc['llama_cpp'][Path(g).name]['ppl']}", flush=True)
    yaz_json(a.cikis, sonuc)


# ---------------------------------------------------------------------------------------------------- modelfile
VARSAYILAN_SISTEM = ("Sen JIFRAF'sın: Patron'un yapay zekâsı. Türkçe, doğru ve özlü konuşursun; bilmediğini uydurmazsın, "
                     "gerektiğinde itiraz edersin. Yalnızca Türkçe yaz.")


def modelfile(a):
    sistem = a.sistem if a.sistem is not None else VARSAYILAN_SISTEM
    sablon = ('{{- if .System }}<|system|>{{ .System }}<|end|>{{ end }}'
              '{{- range .Messages }}'
              '{{- if eq .Role "user" }}<|user|>{{ .Content }}<|end|>'
              '{{- else if eq .Role "assistant" }}<|assistant|>{{ .Content }}<|end|>'
              '{{- end }}{{- end }}<|assistant|>')
    s = (f"FROM ./{Path(a.gguf).name}\n"
         f'TEMPLATE """{sablon}"""\n'
         f'SYSTEM """{sistem}"""\n'
         'PARAMETER stop "<|end|>"\n'
         'PARAMETER stop "<|user|>"\n'
         'PARAMETER temperature 0.3\n'
         'PARAMETER repeat_penalty 1.1\n'
         'PARAMETER num_ctx 4096\n')
    Path(a.cikis).write_text(s, encoding="utf-8")
    print(s)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    alt = p.add_subparsers(dest="komut", required=True)
    k = alt.add_parser("katla")
    k.add_argument("--hf", required=True); k.add_argument("--veri", required=True); k.add_argument("--cikis", required=True)
    k.add_argument("--n-kalib", type=int, default=60000); k.add_argument("--n-test", type=int, default=20000)
    k.add_argument("--azami", type=int, default=1024); k.add_argument("--atla", type=int, default=0)
    k.add_argument("--ridge", type=float, default=1e-6)
    k.add_argument("--kl-adim", type=int, default=200); k.add_argument("--kl-lr", type=float, default=1e-3)
    k.add_argument("--kl-toplu", type=int, default=256)
    d = alt.add_parser("donustur")
    d.add_argument("--hf", required=True); d.add_argument("--llama-cpp", required=True); d.add_argument("--cikis", required=True)
    d.add_argument("--sozluk", choices=["t5", "llama"], default="t5"); d.add_argument("--tip", default="f16")
    d.add_argument("--yalniz-sozluk", action="store_true")
    s = alt.add_parser("sozluk_sina")
    s.add_argument("--gguf", required=True); s.add_argument("--hf", required=True); s.add_argument("--llama-cpp", required=True)
    s.add_argument("--veri", required=True); s.add_argument("--n", type=int, default=1000); s.add_argument("--atla", type=int, default=0)
    s.add_argument("--cikis", required=True)
    q = alt.add_parser("ppl_kiyas")
    q.add_argument("--hf", required=True); q.add_argument("--katli", required=True); q.add_argument("--gguf", nargs="+", required=True)
    q.add_argument("--metin", required=True); q.add_argument("--llama-cpp", required=True)
    q.add_argument("--ctx", type=int, default=512); q.add_argument("--parca", type=int, default=40); q.add_argument("--cikis", required=True)
    mf = alt.add_parser("modelfile")
    mf.add_argument("--gguf", required=True); mf.add_argument("--cikis", required=True); mf.add_argument("--sistem", default=None)
    a = p.parse_args()
    {"katla": katla, "donustur": donustur, "sozluk_sina": sozluk_sina, "ppl_kiyas": ppl_kiyas, "modelfile": modelfile}[a.komut](a)


if __name__ == "__main__":
    main()
