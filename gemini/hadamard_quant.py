"""
jifraf12b/hadamard_quant.py — Walsh-Hadamard Rotasyonu + Karma/Düşük Bit Nicemleme (3. Göz Doğrulamalı)

Amaç (6 Aralık 2026 2B/12B bulgusu):
Uzun eğitimde tek bir aktivasyon kanalı aşırı büyüdüğünde (outlier channel),
int8 aktivasyon (A8) ve 2-bit / 3-bit / 1.58-bit ağırlık nicemlemesi tüm ölçeği bozar.

Matematiksel özellik:
  H @ H.T = I  (ortonormal Walsh-Hadamard matrisi)
  Y = X @ W.T = (X @ H) @ (W @ H).T
İleri geçişte sonuç BİREBİR aynıdır; ancak H rotasyonu tek kanaldaki sivri piki
tüm kanallara 1/sqrt(B) oranında yaydığı için nicemleme hatasını dramatik biçimde düşürür.

Kullanım (bağımsız 3. göz testi):
  cd C:/Users/jifraf/Desktop/jif/jifraf12b_api
  ../jifraf_MASTER/backend/venv/Scripts/python.exe -m jifraf12b.hadamard_quant
"""
from __future__ import annotations

import math
import time
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def fwht(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """
    Blok-köşegen normalize Fast Walsh-Hadamard Dönüşümü (O(d log B)).
    Son boyut `block_size`'ın katı olmalıdır (ör. 128, 256, 512, 1024, 2048, 4096).
    H = H.T ve H @ H.T = I olduğu için ters dönüşüm de aynı fonksiyondur.
    """
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size 2'nin kuvveti olmalı: {block_size}")
    d = x.shape[-1]
    if d % block_size != 0:
        raise ValueError(f"Son boyut ({d}) block_size ({block_size}) ile bölünmeli")

    orig_shape = x.shape
    y = x.reshape(-1, d // block_size, block_size).contiguous()
    h = 1
    while h < block_size:
        y = y.view(-1, d // block_size, block_size // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(-1, d // block_size, block_size)
        h *= 2
    y = y / math.sqrt(block_size)
    return y.reshape(orig_shape)


def quantize_absmax_symmetric(x: torch.Tensor, bits: int, dim: int = -1) -> torch.Tensor:
    """Simetrik per-token / per-channel nicemleme (ör. 8-bit, 3-bit, 2-bit)."""
    if bits < 2:
        raise ValueError("bits >= 2 olmalı (1.58-bit için quantize_ternary_absmean kullan)")
    qmax = (1 << (bits - 1)) - 1  # 8-bit -> 127, 3-bit -> 3, 2-bit -> 1 (düşük aralık için aşağıda özel ölçek)
    if bits == 2:
        # 2-bit signed: {-1.5, -0.5, 0.5, 1.5} benzeri 4 seviyeli simetrik uniform nicemleme
        abs_max = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8)
        scale = abs_max / 1.5
        q = torch.clamp(torch.round(x / scale + 0.5) - 0.5, -1.5, 1.5)
        return q * scale
    abs_max = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8)
    scale = abs_max / qmax
    q = torch.clamp(torch.round(x / scale), -qmax, qmax)
    return q * scale


def quantize_ternary_absmean(w: torch.Tensor) -> torch.Tensor:
    """BitNet b1.58 absmean üçlü nicemleme: {-1, 0, +1} * scale."""
    scale = w.abs().mean().clamp(min=1e-8)
    q = torch.clamp(torch.round(w / scale), -1.0, 1.0)
    return q * scale


def quantize_group_symmetric(w: torch.Tensor, bits: int, group_size: int = 128) -> torch.Tensor:
    """Grup-bazlı (ör. grup-128) ağırlık nicemleme."""
    out_f, in_f = w.shape
    if in_f % group_size != 0:
        return quantize_absmax_symmetric(w, bits=bits, dim=-1)
    wg = w.view(out_f, in_f // group_size, group_size)
    if bits == 2:
        abs_max = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = abs_max / 1.5
        qg = torch.clamp(torch.round(wg / scale + 0.5) - 0.5, -1.5, 1.5) * scale
    else:
        qmax = (1 << (bits - 1)) - 1
        abs_max = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = abs_max / qmax
        qg = torch.clamp(torch.round(wg / scale), -qmax, qmax) * scale
    return qg.view(out_f, in_f)


def linear_quantized(
    x: torch.Tensor,
    w: torch.Tensor,
    w_bits: float = 3,
    a_bits: int = 8,
    use_hadamard: bool = False,
    block_size: int = 128,
    group_size: int = 128,
) -> torch.Tensor:
    """
    Simüle edilmiş nicemlenmiş Lineer katman (Plain vs Hadamard kıyaslaması için).
    w_bits: 2, 3 veya 1.58 (üçlü BitNet).
    a_bits: 8 (int8 per-token) veya 0/None (FP32 aktivasyon).
    """
    if use_hadamard:
        x = fwht(x, block_size=block_size)
        w = fwht(w, block_size=block_size)

    if a_bits and a_bits > 0:
        x_q = quantize_absmax_symmetric(x, bits=a_bits, dim=-1)
    else:
        x_q = x

    if w_bits in (16, 32):
        w_q = w
    elif w_bits == 1.58:
        w_q = quantize_ternary_absmean(w)
    elif w_bits in (2, 3, 4, 8):
        w_q = quantize_group_symmetric(w, bits=int(w_bits), group_size=group_size)
    else:
        raise ValueError(f"Desteklenmeyen w_bits: {w_bits}")

    return F.linear(x_q, w_q)


def _metrics(ref: torch.Tensor, est: torch.Tensor) -> Tuple[float, float]:
    """(Göreceli RMSE, Kosinüs Benzerliği) döndür."""
    diff = (ref - est).float()
    rmse = torch.sqrt(torch.mean(diff * diff)).item()
    ref_rms = torch.sqrt(torch.mean(ref.float() * ref.float())).item()
    rel_rmse = rmse / max(ref_rms, 1e-8)
    cos = F.cosine_similarity(ref.flatten().unsqueeze(0), est.flatten().unsqueeze(0)).item()
    return rel_rmse, cos


def run_hadamard_probe() -> Dict[str, object]:
    """3. Göz Doğrulama: Tek-Kanal Outlier Stres Testi (Plain vs Hadamard)."""
    torch.manual_seed(42)
    batch_tokens = 64
    d_in = 1024
    d_out = 1024
    block_size = 1024  # Tam boyut Hadamard: 80x tek-kanal pikini 1/sqrt(1024) = 2.5x'e indirger

    # Gerçekçi ağırlık + tek bir kanalda 80x büyümüş aktivasyon piki (outlier)
    w = torch.randn(d_out, d_in) * (1.0 / math.sqrt(d_in))
    x = torch.randn(batch_tokens, d_in)
    x[:, 17] *= 80.0  # 6 Aralık bulgusu: tek bir aktivasyon kanalı aşırı büyüyor!

    ref = F.linear(x, w)

    print("\n" + "=" * 74)
    print("🔍 JIFRAF-12B/2B Hadamard Outlier Bastırma — 3. Göz Probe")
    print("=" * 74)

    # 1. Matematiksel değişmezlik (nicemlemesiz)
    t0 = time.perf_counter()
    xh = fwht(x, block_size=block_size)
    wh = fwht(w, block_size=block_size)
    fwht_ms = (time.perf_counter() - t0) * 1000
    inv_err = (ref - F.linear(xh, wh)).abs().max().item()
    print(f"\n1) Ortonormal Değişmezlik (nicemlemesiz max hata): {inv_err:.2e} (<1e-4 beklenir) | FWHT süre: {fwht_ms:.2f} ms")
    assert inv_err < 1e-4, f"Hadamard ortonormal değil! hata={inv_err}"

    # 2. Outlier altında W16A8, W3A8, W2A8, W1.58A8 kıyaslaması
    print("\n2) Tek-Kanal 80x Outlier Altında Plain vs Hadamard Kıyaslaması:")
    print(f"   {'Mod':<12} | {'Plain RelRMSE':>13} | {'Hadamard RelRMSE':>16} | {'İyileşme':>10} | {'Cos (Plain -> Had)'}")
    print("   " + "-" * 78)

    results = {}
    for label, wb in [("W16A8 (saf A8)", 16), ("W3A8", 3), ("W2A8", 2), ("W1.58A8", 1.58)]:
        y_plain = linear_quantized(x, w, w_bits=wb, a_bits=8, use_hadamard=False)
        y_had = linear_quantized(x, w, w_bits=wb, a_bits=8, use_hadamard=True, block_size=block_size)
        r_p, c_p = _metrics(ref, y_plain)
        r_h, c_h = _metrics(ref, y_had)
        gain = (r_p - r_h) / max(r_p, 1e-8) * 100.0
        results[label] = {"plain_rmse": r_p, "had_rmse": r_h, "gain_pct": gain, "plain_cos": c_p, "had_cos": c_h}
        print(f"   {label:<12} | {r_p:>13.4f} | {r_h:>16.4f} | {gain:>+9.1f}% | {c_p:.4f} -> {c_h:.4f}")

    # 3. Göz kuralı: A8 aktivasyon hatası Hadamard ile belirgin düşmeli
    assert results["W16A8 (saf A8)"]["had_rmse"] < results["W16A8 (saf A8)"]["plain_rmse"] * 0.5, "Saf A8'de beklenen iyileşme sağlanamadı!"
    assert results["W3A8"]["had_rmse"] < results["W3A8"]["plain_rmse"], "W3A8'de iyileşme sağlanamadı!"

    print("\n✅ 3. GÖZ DOĞRULANDI — Tam-boyut Hadamard rotasyonu 80x tek-kanal patlamasında A8 hatasını dramatik biçimde düşürdü.")
    print("=" * 74 + "\n")
    return {"inv_err": inv_err, "fwht_ms": fwht_ms, "results": results}


if __name__ == "__main__":
    run_hadamard_probe()
