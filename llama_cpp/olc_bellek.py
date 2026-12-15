"""llama-bench'i cgroup (v1) bellek sınırı altında çalıştırır; hız (llama-bench JSON) ve tepe bellek ölçer.

Tepe bellek iki türlü: süreç tepe RSS'i (wait4 ru_maxrss; mmap'li model sayfaları dahil) ve cgroup tepe kullanımı
(memory.max_usage_in_bytes; sayfa önbelleği dahil). failcnt > 0 sınıra dayanıldığını gösterir.
Not: bu, gerçek 8 GB'lık bir makine değildir; işletim sistemi ve diğer uygulamaların payı yoktur.

Kullanım: python olc_bellek.py --bench llama-bench --cgroup /sys/fs/cgroup/memory/.../jif8g --sinir 8G
          --model a.gguf b.gguf --cikis sonuc.json [-- ek llama-bench argümanları]
"""
import argparse
import json
import os
import subprocess
from pathlib import Path


def boyut(s):
    k = {"K": 2 ** 10, "M": 2 ** 20, "G": 2 ** 30}
    return int(float(s[:-1]) * k[s[-1]]) if s[-1] in k else int(s)


def oku(p):
    return Path(p).read_text().strip()


def calistir(cg, kom):
    for f, v in (("memory.max_usage_in_bytes", "0"), ("memory.failcnt", "0")):
        try:
            Path(cg, f).write_text(v)
        except OSError:
            pass

    def gir():
        Path(cg, "cgroup.procs").write_text(str(os.getpid()))

    p = subprocess.Popen(kom, stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=gir, text=True)
    out_parca = p.stdout.read()
    err = p.stderr.read()
    _, durum, ru = os.wait4(p.pid, 0)
    p.returncode = os.waitstatus_to_exitcode(durum)
    st = dict(s.split() for s in oku(Path(cg, "memory.stat")).splitlines())
    return {"donus": p.returncode, "tepe_rss_mb": round(ru.ru_maxrss / 1024, 1),
            "cgroup_tepe_mb": round(int(oku(Path(cg, "memory.max_usage_in_bytes"))) / 2 ** 20, 1),
            "cgroup_failcnt": int(oku(Path(cg, "memory.failcnt"))),
            "cgroup_son_rss_mb": round(int(st.get("total_rss", st.get("rss", 0))) / 2 ** 20, 1),
            "stdout": out_parca, "stderr_son": err[-1500:]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bench", required=True); p.add_argument("--cgroup", required=True)
    p.add_argument("--sinir", default="8G"); p.add_argument("--model", nargs="+", required=True)
    p.add_argument("--cikis", type=Path, required=True)
    p.add_argument("--yukleme", nargs="+", default=["mmap", "none"], help="llama-bench -lm kipleri")
    p.add_argument("ek", nargs=argparse.REMAINDER)
    a = p.parse_args()
    cg = Path(a.cgroup)
    cg.mkdir(exist_ok=True)
    (cg / "memory.limit_in_bytes").write_text(str(boyut(a.sinir)))
    try:
        (cg / "memory.memsw.limit_in_bytes").write_text(str(boyut(a.sinir)))
    except OSError:
        pass
    ek = [x for x in a.ek if x != "--"]
    sonuc = []
    for m in a.model:
        for lm in a.yukleme:
            kom = [a.bench, "-m", m, "-t", "4", "-lm", lm, "-o", "json"] + ek
            r = calistir(cg, kom)
            try:
                r["bench"] = [{k: t[k] for k in ("model_type", "model_size", "model_n_params", "n_prompt", "n_gen", "n_depth",
                                                  "avg_ts", "stddev_ts")} for t in json.loads(r.pop("stdout"))]
            except Exception:
                r["bench"] = None
            r.update(model=Path(m).name, yukleme=lm, sinir=a.sinir, komut=" ".join(kom))
            print(json.dumps({k: v for k, v in r.items() if k != "stderr_son"}, ensure_ascii=False), flush=True)
            sonuc.append(r)
    a.cikis.write_text(json.dumps(sonuc, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
