"""Dory2.0-4B: TR coktan secmeli (ARC-TR 400, TurkishMMLU 9x50, Belebele-TR 300) 1 ve 4 dongu, dusunme kapali, tek harf (logprob).
Kaggle: !python dory_sinav.py  -> /kaggle/working/dory/sonuc.json"""
import json, os, subprocess, sys, time, urllib.request, shutil

W = os.environ.get("CIKTI", "/kaggle/working/dory")
os.makedirs(W, exist_ok=True)
SRC = "/tmp/llama-dory"
SHA = "c7a2009584dce855eb7dece379010e89f1ceb521"
GGUF_URL = "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf"
DONGULER = [int(x) for x in os.environ.get("DONGULER", "1,4").split(",")]
LIMIT = int(os.environ.get("LIMIT", "0"))
PORT = 8199

def sh(c):
    print("+", c, flush=True)
    subprocess.run(c, shell=True, check=True)

gpu = shutil.which("nvidia-smi") is not None and subprocess.run("nvidia-smi -L", shell=True).returncode == 0
if not os.path.exists(f"{SRC}/build/bin/llama-server"):
    sh(f"git clone -q --branch nemotron-academia https://github.com/shan18/llama.cpp.git {SRC}")
    sh(f"cd {SRC} && git checkout -q --detach {SHA}")
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else None)
    ek = f"-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER={nvcc}" if (gpu and nvcc) else "-DGGML_NATIVE=ON"
    try:
        sh(f"cd {SRC} && cmake -S . -B build {ek} -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > {W}/cmake.log 2>&1")
    except subprocess.CalledProcessError:
        print(open(f"{W}/cmake.log").read()[-3000:], flush=True)
        print("CUDA cmake basarisiz, CPU derlemeye geciliyor", flush=True)
        gpu = False
        sh(f"rm -rf {SRC}/build && cd {SRC} && cmake -S . -B build -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > {W}/cmake.log 2>&1")
    sh(f"cd {SRC} && cmake --build build --target llama-server llama-quantize --parallel {os.cpu_count()} > {W}/build.log 2>&1")

bf16 = "/tmp/dory-bf16.gguf"; q8 = "/tmp/dory-q8.gguf"
if not os.path.exists(q8):
    if not os.path.exists(bf16):
        sh(f"wget -q -O {bf16} {GGUF_URL}")
    sh(f"{SRC}/build/bin/llama-quantize {bf16} {q8} Q8_0 > {W}/quant.log 2>&1")
    os.remove(bf16)

def _rng_sec(og, n):
    import random
    if len(og) <= n: return og
    r = random.Random(0); idx = sorted(r.sample(range(len(og)), n)); return [og[i] for i in idx]

def _soru(alan, id_, soru, sec, dogru, pasaj=None):
    harf = "ABCDE"[:len(sec)]
    p = f"Aşağıdaki çoktan seçmeli soruyu yanıtla. Yalnızca doğru seçeneğin harfini ({', '.join(harf)}) yaz.\n\n"
    if pasaj: p += f"Metin: {pasaj}\n\n"
    p += f"Soru: {soru}\n" + "".join(f"{h}) {t}\n" for h, t in zip(harf, sec))
    return {"id": id_, "alan": alan, "metin": p, "dogru": dogru, "harf": harf}

def veri():
    import ast
    from huggingface_hub import hf_hub_download
    og = []
    arc = json.load(open(hf_hub_download("BILGEM-AI/ARC-Challenge-TR", "ARC-Challenge-TR.json", repo_type="dataset"), encoding="utf-8"))
    a = []
    for i, r in enumerate(arc):
        c = r["choices translated"]; lab = list(c["label"])
        if r["answerKey"] not in lab or len(lab) > 5: continue
        a.append(_soru("arc_tr", f"arc-{i}", r["question translated"], list(c["text"]), "ABCDE"[lab.index(r["answerKey"])]))
    og += _rng_sec(a, N_ARC)
    for k in ("Biology", "Chemistry", "Geography", "History", "Mathematics", "Philosophy", "Physics",
              "Religion and Ethics", "Turkish Language and Literature"):
        d = json.load(open(hf_hub_download("AYueksel/TurkishMMLU", f"test/TurkishMMLU_{k}.json", repo_type="dataset"), encoding="utf-8"))
        m = []
        for i, r in enumerate(d):
            sec = r["choices"]; sec = ast.literal_eval(sec) if isinstance(sec, str) else list(sec)
            m.append(_soru("mmlu_tr", f"{k}-{i}", r["question"], [str(x) for x in sec], r["answer"].strip()))
        og += _rng_sec(m, N_MMLU)
    from datasets import load_dataset
    b = []
    for i, r in enumerate(load_dataset("facebook/belebele", "tur_Latn", split="test")):
        sec = [r[f"mc_answer{j}"] for j in range(1, 5)]
        b.append(_soru("belebele_tr", f"bb-{i}", r["question"], sec, "ABCD"[int(r["correct_answer_num"]) - 1], r["flores_passage"]))
    og += _rng_sec(b, N_BB)
    return og

N_ARC, N_MMLU, N_BB = int(os.environ.get("N_ARC", 400)), int(os.environ.get("N_MMLU", 50)), int(os.environ.get("N_BB", 300))
S = veri()
if LIMIT: S = S[:LIMIT]
print("soru sayisi", len(S), flush=True)

def post(path, obj):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(obj).encode(),
                               headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=1200))

def harf_sec(res, harf):
    cp = res.get("completion_probabilities") or []
    best = {}
    if cp:
        tops = cp[0].get("top_logprobs") or cp[0].get("probs") or []
        for t in tops:
            s = (t.get("token") or t.get("tok_str") or "").strip().strip(")").upper()
            v = t.get("logprob", t.get("prob"))
            if len(s) == 1 and s in harf and s not in best:
                best[s] = v
    if best:
        return max(best, key=best.get)
    c = res.get("content", "").strip().upper()
    return c[:1] if c[:1] and c[:1] in harf else "?"

sonuc = {"gpu": gpu, "n": len(S), "donguler": {}}
for K in DONGULER:
    log = open(f"{W}/server_k{K}.log", "w")
    ngl = "-ngl 99" if gpu else ""
    # exec: kabuk yerine sunucunun kendisi; terminate() sunucuyu oldurur (onceki surumde K=1 sunucusu acik kaliyordu)
    srv = subprocess.Popen(f"exec {SRC}/build/bin/llama-server -m {q8} -c 4096 -np 1 {ngl} --port {PORT} "
                           f"--override-kv dory2.num_loops=int:{K}", shell=True, stdout=log, stderr=log)
    time.sleep(3)
    if srv.poll() is not None:
        sys.exit(f"sunucu hemen oldu K={K}: " + open(f"{W}/server_k{K}.log").read()[-2000:])
    for _ in range(600):
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)).get("status") == "ok":
                break
        except Exception:
            pass
        if srv.poll() is not None:
            sys.exit(f"sunucu oldu K={K}, bkz server_k{K}.log")
        time.sleep(2)
    dogru, alan, t0, kayit = 0, {}, time.time(), []
    for i, d in enumerate(S):
        msg = [{"role": "user", "content": d["metin"]}]
        pr = post("/apply-template", {"messages": msg, "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        if "</think>" not in pr[-40:]:
            pr += "<think></think>"
        if i == 0:
            print("ISTEM ORNEGI:\n", pr[-300:], flush=True)
        res = post("/completion", {"prompt": pr, "n_predict": 1, "n_probs": 20, "temperature": 0, "cache_prompt": False})
        h = harf_sec(res, d["harf"])
        ok = h == d["dogru"]
        dogru += ok
        a = alan.setdefault(d["alan"], [0, 0]); a[0] += ok; a[1] += 1
        kayit.append({"id": d["id"], "cevap": h, "dogru": d["dogru"]})
        if i % 50 == 0:
            print(f"K={K} {i}/{len(S)} dogru={dogru} {time.time()-t0:.0f}s", flush=True)
            sonuc["donguler"][f"{K}_ara"] = {"n": i + 1, "dogru": dogru, "alan": alan, "cevaplar": kayit}
            json.dump(sonuc, open(f"{W}/sonuc.json", "w"), ensure_ascii=False, indent=1)
    srv.terminate(); srv.wait()
    subprocess.run("pkill -f llama-server", shell=True)
    time.sleep(3)
    print("sunucu logunda dongu:", [l for l in open(f"{W}/server_k{K}.log") if "loop" in l.lower()][:5], flush=True)
    sonuc["donguler"].pop(f"{K}_ara", None)
    sonuc["donguler"][K] = {"dogru": dogru, "oran": round(dogru / len(S), 4), "alan": alan,
                            "sure_sn": round(time.time() - t0), "cevaplar": kayit}
    print(f"K={K} SONUC {dogru}/{len(S)} alan={alan}", flush=True)
    json.dump(sonuc, open(f"{W}/sonuc.json", "w"), ensure_ascii=False, indent=1)
print("BITTI", {k: (v["dogru"], v["alan"]) for k, v in sonuc["donguler"].items()})
