"""Uzun onarım eğitimi için MaxText (a652251) yaması. İdempotent.

Üç parça:
  1. maxtext_eval_yama.uygula: her eval aralığında TR bpb (JIFRAF_EVAL_NPZ / JIFRAF_EVAL_JSONL).
  2. Temiz durma (faz2-oturum-verimi koşucusundaki yamayla aynı): JIFRAF_DUR ortam değişkeninin gösterdiği dosya
     belirince eğitim döngüsü yeni adıma geçmez; MaxText son adımı kaydeder (save_checkpoint_on_completion) ve çıkar.
  3. sinav_tr: JIFRAF_SINAV_NPZ bir sinav_npz.py çıktısını gösteriyorsa her eval aralığında 400 soru x 4 seçenek
     satır satır puanlanır, sonuç JIFRAF_SINAV_JSONL dosyasına bir satır olarak yazılır
     ({"adim", "token", "sure_sn", "acc", "acc_bayt", "n", "alan": {...}, "temiz": {...}}).
     Ölçüm eq1a.secenek_puan ile aynıdır (seçenek tokenlarının log-olasılık toplamı; acc_bayt bayta bölünmüş hali).
     Satır başına yalnız son K seçenek konumunun logitleri hesaplanır (num_vocab_tiling>1 iken gizli durumlardan),
     böylece tam [toplu, 2048, 151936] logit tensörü oluşmaz.

  python maxtext_uzun_yama.py /yol/maxtext
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import maxtext_eval_yama  # noqa: E402

ISARET = "# JIFRAF_UZUN_YAMA"

DONGU_ESKI = '    while python_vars["step"] < immutable_data["steps"]:\n'
DONGU_YENI = ('    while python_vars["step"] < immutable_data["steps"] and not os.path.exists('
              'os.environ.get("JIFRAF_DUR", "/jifraf_dur_yok")):  # JIFRAF dur\n')

KURULUM_CAPA = "  p_train_step_dropless = None\n  p_eval_step_dropless = None\n  if jit_model_dropless is not None:"
KURULUM = ("  _jifraf_sinav_kur(config, jit_model_eval if jit_model_eval is not None else jit_model, "
           "state_mesh_shardings, mesh)  " + ISARET + "\n")

KOS_CAPA = "  prof.maybe_deactivate_profiler(step, state)\n\n  if step == start_step:"
KOS = ("  if ran_eval:  " + ISARET + "\n"
       "    _jifraf_sinav_kos(config, state, mesh, step, logical_axis_rules_for_eval)\n")

YARDIMCI = '''

_JIFRAF_SINAV = None  ''' + ISARET + '''


def _jifraf_sinav_fn(K):  ''' + ISARET + '''
  """Satır başına seçenek NLL'si: [toplu] nll ve sayılan token. Yalnız son K hedef konumunun logitleri hesaplanır."""

  def _jifraf_sinav_adim(model, config, state, data, dropout_rng=None):
    del dropout_rng
    state = nnx.merge(model, state)
    m = state.model
    for k, v in data.items():
      data[k] = v[: config.micro_batch_size_to_eval_on, :]
    logits = m(
        decoder_input_tokens=data["inputs"],
        decoder_positions=data["inputs_position"],
        decoder_segment_ids=data["inputs_segmentation"],
        enable_dropout=False,
        decoder_target_tokens=data["targets"],
        decoder_target_mask=data["targets_segmentation"],
    )
    ara = nnx.pop(m, nnx.Intermediate).to_pure_dict()
    maske = data["targets_segmentation"] != 0
    S = maske.shape[1]
    # son K işaretli konumu seç (seçenek tokenları satır sonunda, bitişik); daha azı varsa artanlar maskede 0
    _, idx = jax.lax.top_k(jnp.where(maske, jnp.arange(S)[None, :] + 1, 0), K)
    sec = jnp.take_along_axis(maske, idx, 1)
    hedef = jnp.take_along_axis(data["targets"], idx, 1)
    if logits is None:
      h = maxtext_utils.get_nested_value(ara, ("decoder", "hidden_states"))[0]
      h = jnp.take_along_axis(h, idx[..., None], 1)
      lg = m.logits_from_hidden_states_for_vocab_tiling(h, True, "train")
    else:
      lg = jnp.take_along_axis(logits, idx[..., None], 1)
    lp = jax.nn.log_softmax(lg.astype(jnp.float32), -1)
    t = jnp.take_along_axis(lp, hedef[..., None], -1)[..., 0]
    return {"nll": -jnp.sum(jnp.where(sec, t, 0.0), 1), "sayilan": jnp.sum(sec, 1)}

  _jifraf_sinav_adim.__name__ = "jifraf_sinav_adim"
  return _jifraf_sinav_adim


def _jifraf_sinav_kur(config, jit_model, state_mesh_shardings, mesh):  ''' + ISARET + '''
  global _JIFRAF_SINAV
  yol = os.environ.get("JIFRAF_SINAV_NPZ")
  if not yol:
    return
  d = dict(np.load(yol))
  B = int(config.global_batch_size_to_eval_on)
  R = d["inputs"].shape[0]
  assert R % B == 0, f"sinav satırları ({R}) küresel eval toplu boyunun ({B}) katı değil: sinav_npz.py --toplu {B}"
  assert d["inputs"].shape[1] == config.max_target_length, "sinav satır boyu max_target_length değil"
  K = int(d["K"])
  p = train_utils.jit_eval_step(
      config,
      jit_model,
      state_mesh_shardings,
      sharding.get_input_data_sharding(config, mesh, rules=config.logical_axis_rules_for_eval),
      _jifraf_sinav_fn(K),
  )
  _JIFRAF_SINAV = {"adim": p, "d": d, "B": B, "K": K}
  max_logging.log(f"JIFRAF sinav_tr kuruldu: {R} satır, K={K}, {R // B} toplu")


def _jifraf_sinav_puanla(nll, d):  ''' + ISARET + '''
  soru, sec, bayt = d["soru"], d["secenek"], d["bayt"]
  Q = len(d["dogru"])
  lp = np.full((Q, 4), -np.inf)
  lpb = np.full((Q, 4), -np.inf)
  g = soru >= 0
  lp[soru[g], sec[g]] = -nll[g]
  lpb[soru[g], sec[g]] = -nll[g] / bayt[g]
  dogru = d["dogru"]
  acc = lp.argmax(1) == dogru
  accb = lpb.argmax(1) == dogru
  alan = d["alan"].astype(str)
  tm = d["temiz"].astype(bool)
  y = lambda v: round(float(v), 4)  # noqa: E731
  out = {"acc": y(acc.mean()), "acc_bayt": y(accb.mean()), "n": int(Q)}
  if not tm.all():
    out["temiz"] = {"acc": y(acc[tm].mean()), "acc_bayt": y(accb[tm].mean()), "n": int(tm.sum())}
  out["alan"] = {a: {"acc": y(acc[alan == a].mean()), "acc_bayt": y(accb[alan == a].mean()), "n": int((alan == a).sum())}
                 for a in sorted(set(alan.tolist()))}
  return out


def _jifraf_sinav_kos(config, state, mesh, step, rules):  ''' + ISARET + '''
  import json
  j = _JIFRAF_SINAV
  if j is None:
    return
  t0 = time.time()
  d, B = j["d"], j["B"]
  alanlar = ["inputs", "targets", "inputs_segmentation", "targets_segmentation", "inputs_position", "targets_position"]
  nll, say = [], []
  for i in range(0, d["inputs"].shape[0], B):
    toplu = {k: d[k][i:i + B] for k in alanlar}
    sh = sharding.get_batch_sharding_for_batch(
        config, sharding.get_input_data_sharding(config, mesh, rules=config.logical_axis_rules_for_eval), toplu
    )
    toplu = jax.device_put(toplu, sh)
    with jax.set_mesh(mesh), logical_axis_rules(rules):
      o = j["adim"](state, toplu)
    nll.append(np.asarray(multihost_utils.process_allgather(o["nll"], tiled=True), dtype=np.float64))
    say.append(np.asarray(multihost_utils.process_allgather(o["sayilan"], tiled=True)))
  nll = np.concatenate(nll)
  say = np.concatenate(say)
  if os.environ.get("JIFRAF_SINAV_NLL") and jax.process_index() == 0:   # yalnız test: satır NLL'lerini sakla
    np.save(f"{os.environ['JIFRAF_SINAV_NLL']}_{int(step) + 1}.npy", nll)
  g = d["soru"] >= 0
  beklenen = d["targets_segmentation"][g].sum(1)
  assert (say[g] == beklenen).all(), "sinav: sayılan seçenek tokenı beklenenle tutmuyor (K küçük mü?)"
  tamam = int(step) + 1
  sat = {"adim": tamam, "token": tamam * int(config.global_batch_size_to_train_on) * int(config.max_target_length),
         "sure_sn": round(time.time() - t0, 1), **_jifraf_sinav_puanla(nll, d)}
  max_logging.log(f"JIFRAF sinav_tr {json.dumps(sat, ensure_ascii=False)}")
  if jax.process_index() == 0:
    with open(os.environ.get("JIFRAF_SINAV_JSONL", "jifraf_sinav.jsonl"), "a", encoding="utf-8") as f:
      f.write(json.dumps(sat, ensure_ascii=False) + "\\n")
'''


def uygula(maxtext: str) -> bool:
    maxtext_eval_yama.uygula(maxtext)
    p = Path(maxtext) / "src/maxtext/trainers/pre_train/train.py"
    s = p.read_text()
    if ISARET in s:
        return False
    for eski, yeni in ((DONGU_ESKI, DONGU_YENI), (KURULUM_CAPA, KURULUM + KURULUM_CAPA), (KOS_CAPA, KOS + KOS_CAPA)):
        assert s.count(eski) == 1, f"yama yeri bulunamadı ya da tekil değil: {eski[:70]!r}"
        s = s.replace(eski, yeni)
    capa = "\ndef build_dropless_graphdef("
    assert s.count(capa) == 1
    s = s.replace(capa, YARDIMCI + "\n" + capa)
    for gerek in ("import jax\n", "import jax.numpy as jnp\n", "import numpy as np\n", "import os\n", "import time\n",
                  "from flax import nnx", "from flax.core.spmd import logical_axis_rules\n",
                  "from jax.experimental import multihost_utils\n", "max_logging", "maxtext_utils", "train_utils",
                  "sharding"):
        assert gerek in s, gerek
    p.write_text(s)
    return True


if __name__ == "__main__":
    print("yamalandı" if uygula(sys.argv[1]) else "zaten yamalı")
