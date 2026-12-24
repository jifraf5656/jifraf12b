import torch

from jifraf12b.config import count_params, engram_sizes, tiny
from jifraf12b.model import JifrafLM
from jifraf12b.muon import build_optimizers


def _cfg(**kw):
    base = dict(engram_layers="1,3", engram_rows=4000, engram_dim=64, engram_heads=2)
    base.update(kw)
    return tiny().with_(**base)


def _x(cfg, B=2, T=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, cfg.vocab_size, (B, T), generator=g)


def test_kapali_varsayilan_degismez():
    c = tiny()
    assert c.engram_layer_ids == ()
    m = JifrafLM(c)
    assert len(m.engram) == 0
    assert not any(n.startswith("engram.") for n, _ in m.named_parameters())


def test_baslangicta_cikti_ayni_ve_sayim():
    c = _cfg()
    torch.manual_seed(0)
    base = JifrafLM(tiny())
    torch.manual_seed(0)
    m = JifrafLM(c)
    sd = {k: v for k, v in m.state_dict().items() if not k.startswith("engram.")}
    base.load_state_dict(sd)
    x = _x(c)
    with torch.no_grad():
        assert torch.allclose(base(x)["logits"], m(x)["logits"], atol=1e-6)   # W_v sıfır -> etkisiz
    assert m.num_body_params() == count_params(c)["total"]
    sizes = engram_sizes(c)
    assert len(set(sizes)) == len(sizes) == 4


def test_adres_nedensel_ve_aralikta():
    c = _cfg()
    m = JifrafLM(c)
    e = m.engram["1"]
    x = _x(c, T=12)
    a = e.addresses(x)
    assert a.shape == (2, 12, e.nh)
    assert int(a.min()) >= 0 and int(a.max()) < e.tables.num_embeddings
    y = x.clone()
    y[:, 7:] = (y[:, 7:] + 1) % c.vocab_size        # gelecekteki tokenlar önceki adresleri değiştirmez
    assert torch.equal(a[:, :7], e.addresses(y)[:, :7])
    # aynı n-gram aynı adres (konumdan bağımsız)
    z = torch.tensor([[5, 6, 7, 1, 5, 6, 7]])
    az = e.addresses(z)
    assert torch.equal(az[0, 2], az[0, 6])


def test_ogreniyor_ve_tablo_grubu():
    torch.manual_seed(0)
    c = _cfg()
    m = JifrafLM(c)
    opts = build_optimizers(m, "muon", 3e-3)
    tg = [g for g in opts[0].param_groups if "lr_scale" in g]
    assert len(tg) == 1 and tg[0]["weight_decay"] == 0.0 and tg[0]["lr_scale"] == c.engram_lr
    n_tab = sum(p.numel() for p in tg[0]["params"])
    assert n_tab == count_params(c)["engram_table"]
    x = _x(c, B=4, T=32)
    out = m(x, x.roll(-1, 1))
    out["loss"].backward()
    for k, e in m.engram.items():
        assert e.wv.weight.grad is not None and e.wv.weight.grad.abs().sum() > 0
    for g in [g for o in opts for g in o.param_groups]:
        g["lr"] = 3e-3 * g.get("lr_scale", 1.0)
    for o in opts:
        o.step()
    assert m.engram["1"].wv.weight.abs().sum() > 0   # sıfırdan kalktı; sonraki adımda tablo da gradyan alır


def test_over_encoding_kolu():
    c = _cfg(engram_layers="0", engram_gated=False)
    m = JifrafLM(c)
    assert not hasattr(m.engram["0"], "wk")
    x = _x(c)
    assert m(x, x)["loss"].isfinite()
    assert m.num_body_params() == count_params(c)["total"]


def _egitilmis_gibi(m):
    with torch.no_grad():                      # W_v sıfır kalırsa artımlı yol sınanmaz: rastgele doldur
        for e in m.engram.values():
            e.wv.weight.normal_(0, 0.05)


def test_artimli_cozme_tam_diziyle_ayni():
    torch.manual_seed(0)
    for gated, layers in ((True, "1,3"), (False, "0")):
        c = _cfg(engram_gated=gated, engram_layers=layers)
        m = JifrafLM(c).eval()
        _egitilmis_gibi(m)
        x = _x(c, B=1, T=10)
        with torch.no_grad():
            full = m.final_logits(m.hidden(x))
            cache = m.new_cache()
            parts = [m.final_logits(m.hidden(x[:, :4], cache, 0))]
            for t in range(4, 10):
                parts.append(m.final_logits(m.hidden(x[:, t:t + 1], cache, t)))
        assert torch.allclose(full, torch.cat(parts, 1), atol=1e-4), gated


def test_selfspec_greedy_ile_ayni():
    from jifraf12b.selfspec import greedy_generate, self_speculative_generate
    torch.manual_seed(0)
    c = _cfg()
    m = JifrafLM(c).eval()
    _egitilmis_gibi(m)
    prompt = [3, 9, 27, 81, 5]
    g, _ = greedy_generate(m, prompt, 24)
    s, _ = self_speculative_generate(m, prompt, 24, k=4)
    assert g[:24] == s[:24]
