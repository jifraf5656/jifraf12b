"""MaxText (a652251) eğitim döngüsüne TR bpb ölçümü ekler. İdempotent: iki kez uygulamak bir şey değiştirmez.

JIFRAF_EVAL_NPZ ortam değişkeni bir eval_tr.py çıktısını gösteriyorsa her eval aralığında:
  - MaxText'in kendi eval verisi yerine npz'deki pencereler (küresel eval toplu boyunda dilimler) koşulur,
  - eval_steps sınırı yok sayılır (tüm pencereler ölçülür),
  - toplam nll ve sayılan token toplanır, bpb = nll / ln2 / bayt JIFRAF_EVAL_JSONL dosyasına bir satır olarak yazılır
    ({"adim": tamamlanan adım, "token": görülen eğitim tokenı, "bpb", "nll", "sayilan"}).
Değişken yoksa MaxText eskisi gibi davranır.

  python maxtext_eval_yama.py /yol/maxtext
"""
import sys
from pathlib import Path

ISARET = "# JIFRAF_EVAL_YAMA"

YAMALAR = [
    (
        "    for eval_batch in eval_data_iterator:\n      # Shard input eval data\n",
        "    _jif = _jifraf_eval_baslat(config)  " + ISARET + "\n"
        "    for eval_batch in (_jif[\"yineleyici\"] if _jif else eval_data_iterator):\n      # Shard input eval data\n",
    ),
    (
        "      eval_step_count += 1\n      # Stop before fetching another batch",
        "      eval_step_count += 1\n"
        "      if _jif:  " + ISARET + "\n"
        "        _jif[\"nll\"] += float(jax.device_get(eval_metrics[\"scalar\"][\"evaluation/total_loss\"]))\n"
        "        _jif[\"sayilan\"] += float(jax.device_get(eval_metrics[\"scalar\"][\"evaluation/total_weights\"]))\n"
        "        continue\n"
        "      # Stop before fetching another batch",
    ),
    (
        "  prof.maybe_deactivate_profiler(step, state)\n\n  if step == start_step:",
        "  if ran_eval and _jif:  " + ISARET + "\n"
        "    _jifraf_eval_yaz(_jif, config, step)\n"
        "  prof.maybe_deactivate_profiler(step, state)\n\n  if step == start_step:",
    ),
    (
        "  ran_eval = (\n",
        "  _jif = None  " + ISARET + "\n  ran_eval = (\n",
    ),
]

YARDIMCI = '''

def _jifraf_eval_baslat(config):  ''' + ISARET + '''
  """JIFRAF: npz'deki TR bpb pencerelerini küresel eval toplu boyunda dilimleyen yineleyici."""
  yol = os.environ.get("JIFRAF_EVAL_NPZ")
  if not yol:
    return None
  d = np.load(yol)
  B = int(config.global_batch_size_to_eval_on)
  R = d["inputs"].shape[0]
  assert R % B == 0, f"eval satırları ({R}) küresel eval toplu boyunun ({B}) katı değil: eval_tr.py --toplu {B}"
  assert d["inputs"].shape[1] == config.max_target_length, "eval satır boyu max_target_length değil"
  alanlar = ["inputs", "targets", "inputs_segmentation", "targets_segmentation", "inputs_position", "targets_position"]
  veri = {k: d[k] for k in alanlar}
  yin = ({k: v[i:i + B] for k, v in veri.items()} for i in range(0, R, B))
  return {"yineleyici": yin, "nll": 0.0, "sayilan": 0.0, "bayt": int(d["bayt"]), "meta": str(d["meta"])}


def _jifraf_eval_yaz(j, config, step):  ''' + ISARET + '''
  import json, math
  tamam = int(step) + 1
  tok = tamam * int(config.global_batch_size_to_train_on) * int(config.max_target_length)
  sat = {"adim": tamam, "token": tok, "bpb": j["nll"] / math.log(2) / j["bayt"], "nll": j["nll"], "sayilan": j["sayilan"]}
  max_logging.log(f"JIFRAF TR bpb {json.dumps(sat)}")
  if jax.process_index() == 0:
    with open(os.environ.get("JIFRAF_EVAL_JSONL", "jifraf_eval.jsonl"), "a", encoding="utf-8") as f:
      f.write(json.dumps(sat) + "\\n")
'''


def uygula(maxtext: str) -> bool:
    p = Path(maxtext) / "src/maxtext/trainers/pre_train/train.py"
    s = p.read_text()
    if ISARET in s:
        return False
    for eski, yeni in YAMALAR:
        assert s.count(eski) == 1, f"yama yeri bulunamadı ya da tekil değil: {eski[:60]!r}"
        s = s.replace(eski, yeni)
    # yardımcıları eğitim döngüsü işlevinden önce, modül düzeyine koy
    capa = "\ndef build_dropless_graphdef("
    assert s.count(capa) == 1
    s = s.replace(capa, YARDIMCI + "\n" + capa)
    for gerek in ("import jax\n", "import numpy as np\n", "import os\n", "max_logging"):
        assert gerek in s, gerek
    p.write_text(s)
    return True


if __name__ == "__main__":
    print("yamalandı" if uygula(sys.argv[1]) else "zaten yamalı")
