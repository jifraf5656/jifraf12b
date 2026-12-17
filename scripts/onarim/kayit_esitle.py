"""Uzun onarım eğitimi: kayıtları (orbax checkpoint), veriyi ve durum dosyalarını oturumlar arasında taşır.

Kaggle'ın /kaggle/working sınırı (~20 GB) 48 uzmanlı Qwen3 kaydına (bf16 ağırlık + bf16 Muon momentumu ≈ 50 GB) yetmez;
kayıt bu yüzden Hugging Face Hub'a (varsayılan) ya da bir Kaggle Dataset'e yazılır.

Hiçbir anahtar, depo adı ya da kullanıcı adı kodda yoktur; hepsi ortamdan okunur (koşucu bunları Kaggle sırlarından doldurur):
  JIFRAF_KAYIT_HEDEF   hf (varsayılan) | kaggle
  hf:      HF_TOKEN, JIFRAF_HF_DEPO  (özel model deposu, yoksa özel olarak açılır)
  kaggle:  KAGGLE_USERNAME, KAGGLE_KEY, JIFRAF_KAGGLE_VERI  ("kullanici/ad"; özel dataset)

Uzak düzen (iki hedefte aynı):
  kayit/<adim>/...   tek bir orbax kaydı (yalnız en yenisi tutulur)
  son.json           {"adim", "yol", "zaman", "bayt"}; kayıt tamamen yüklendikten SONRA yazılır
  durum/...          ölçüm jsonl'ları, oturum özetleri, sürüm kilidi, derleme önbelleği
  veri/...           ilk oturumda hazırlanan eğitim verisi (Megatron .bin/.idx)

  python kayit_esitle.py son                 # uzaktaki son kaydın adımı
  python kayit_esitle.py dene                # erişim denemesi (küçük bir dosya yazar/okur/siler)
"""
from __future__ import annotations

import json
import os
import shutil
import tarfile
import threading
import time
from pathlib import Path


def _log(*a):
    print("[kayıt]", *a, flush=True)


def boyut(kok) -> int:
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(kok) for f in fs)


def _dizin_listesi_yaz(yerel: Path) -> None:
    """Boş dizinler yüklenmez; geri kurarken yeniden açmak için listesini kayda koy."""
    dz = sorted(os.path.relpath(d, yerel) for d, _, _ in os.walk(yerel))
    (yerel / "_jifraf_dizinler.json").write_text(json.dumps(dz))


def _dizinleri_kur(yerel: Path) -> None:
    p = yerel / "_jifraf_dizinler.json"
    if p.exists():
        for d in json.loads(p.read_text()):
            (yerel / d).mkdir(parents=True, exist_ok=True)


def _bagla(a, b):
    """Kaggle sahnesi için kopyasız sabit bağlantı; başka dosya sistemindeyse kopya."""
    try:
        os.link(a, b)
    except OSError:
        shutil.copy2(a, b)


def _yeniden(ad, f, deneme=4, bekle=30):
    for i in range(deneme):
        try:
            return f()
        except Exception as e:  # noqa: BLE001 (ağ hataları çeşitli)
            if i == deneme - 1:
                raise
            _log(f"{ad} başarısız ({type(e).__name__}: {str(e)[:200]}); {bekle * (i + 1)} sn sonra yeniden")
            time.sleep(bekle * (i + 1))


class HFHedef:
    ad = "hf"

    def __init__(self):
        from huggingface_hub import HfApi
        tok, self.depo = os.environ.get("HF_TOKEN"), os.environ.get("JIFRAF_HF_DEPO")
        assert tok, "HF_TOKEN ortamda olmalı (Kaggle sırrı)"
        self.api = HfApi(token=tok)
        if not self.depo:  # depo adı verilmezse anahtarın sahibinin hesabında varsayılan özel depo
            self.depo = f"{self.api.whoami()['name']}/jifraf-onarim-kayit"
            _log(f"JIFRAF_HF_DEPO yok; varsayılan depo kullanılıyor: {self.depo}")
        self.api.create_repo(self.depo, repo_type="model", private=True, exist_ok=True)

    def _yukle(self, yerel, uzak, mesaj):
        _yeniden(f"yükleme {uzak}", lambda: self.api.upload_folder(
            repo_id=self.depo, repo_type="model", folder_path=str(yerel), path_in_repo=uzak, commit_message=mesaj))

    def _dosya_yaz(self, icerik: bytes, uzak):
        import io
        _yeniden(f"yazma {uzak}", lambda: self.api.upload_file(
            path_or_fileobj=io.BytesIO(icerik), path_in_repo=uzak, repo_id=self.depo, repo_type="model"))

    def _dosya_oku(self, uzak):
        from huggingface_hub import hf_hub_download
        try:
            p = hf_hub_download(self.depo, uzak, repo_type="model", token=self.api.token, force_download=True,
                                local_dir="/tmp/jifraf_hf_tek")
        except Exception as e:  # noqa: BLE001 (EntryNotFoundError sürüme göre farklı modülde)
            if "NotFound" in type(e).__name__ or "404" in str(e):
                return None
            raise
        return Path(p).read_bytes()

    def _indir(self, desen, hedef):
        from huggingface_hub import snapshot_download
        _yeniden(f"indirme {desen}", lambda: snapshot_download(
            self.depo, repo_type="model", allow_patterns=[desen], local_dir=str(hedef), token=self.api.token,
            max_workers=16))

    def _klasorler(self, uzak):
        try:
            return [x.path for x in self.api.list_repo_tree(self.depo, path_in_repo=uzak, repo_type="model")
                    if not hasattr(x, "size")]
        except Exception:  # noqa: BLE001 (klasör yok)
            return []

    def kayit_yukle(self, yerel: Path, adim: int) -> None:
        self._yukle(yerel, f"kayit/{adim}", f"kayıt {adim}")

    def son_yaz(self, d: dict) -> None:
        self._dosya_yaz(json.dumps(d).encode(), "son.json")

    def son(self):
        b = self._dosya_oku("son.json")
        return json.loads(b) if b else None

    def eskileri_sil(self, adim: int) -> None:
        silinen = [k for k in self._klasorler("kayit") if k != f"kayit/{adim}"]
        for k in silinen:
            _yeniden(f"silme {k}", lambda k=k: self.api.delete_folder(k, repo_id=self.depo, repo_type="model",
                                                                     commit_message=f"eski kayıt {k}"))
        if silinen and os.environ.get("JIFRAF_HF_SIKISTIR", "1") == "1":
            # LFS/xet dosyaları geçmişte kalır ve kotayı doldurur; geçmişi tek işleme indirince yer açılır.
            try:
                self.api.super_squash_history(repo_id=self.depo, repo_type="model")
            except Exception as e:  # noqa: BLE001
                _log(f"geçmiş sıkıştırılamadı ({type(e).__name__}); eski kayıtlar kotada kalabilir")

    def kayit_indir(self, adim: int, hedef: Path) -> None:
        gec = Path(f"/tmp/jifraf_indir_{adim}")
        self._indir(f"kayit/{adim}/*", gec)
        shutil.move(str(gec / "kayit" / str(adim)), str(hedef))
        shutil.rmtree(gec, ignore_errors=True)

    def klasor_yukle(self, yerel: Path, uzak: str) -> None:
        self._yukle(yerel, uzak, uzak)

    def klasor_indir(self, uzak: str, hedef: Path) -> bool:
        if not self._klasorler(uzak) and not self._dosya_var_mi(uzak):
            return False
        gec = Path(f"/tmp/jifraf_indir_{uzak.replace('/', '_')}")
        self._indir(f"{uzak}/*", gec)
        if not (gec / uzak).exists():
            return False
        hedef.parent.mkdir(parents=True, exist_ok=True)
        if hedef.exists():
            shutil.rmtree(hedef)
        shutil.move(str(gec / uzak), str(hedef))
        shutil.rmtree(gec, ignore_errors=True)
        return True

    def _dosya_var_mi(self, uzak):
        try:
            return any(True for _ in self.api.list_repo_tree(self.depo, path_in_repo=uzak, repo_type="model"))
        except Exception:  # noqa: BLE001
            return False

    def dene(self):
        self._dosya_yaz(b"jifraf", "durum/_dene.txt")
        assert self._dosya_oku("durum/_dene.txt") == b"jifraf"
        self.api.delete_file("durum/_dene.txt", repo_id=self.depo, repo_type="model")


class KaggleHedef:
    """Kaggle Dataset: her sürüm içeriğin tamamıdır. Bu yüzden her kayıtta veri + durum + son kayıt birlikte yeni sürüm olur.
    Okuma önce oturuma girdi olarak eklenmiş datasetten (/kaggle/input/...), yoksa API ile indirerek yapılır."""
    ad = "kaggle"

    def __init__(self):
        self.slug = os.environ.get("JIFRAF_KAGGLE_VERI")
        assert self.slug and os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"), \
            "KAGGLE_USERNAME, KAGGLE_KEY ve JIFRAF_KAGGLE_VERI ortamda olmalı (Kaggle sırları)"
        from kaggle.api.kaggle_api_extended import KaggleApi
        self.api = KaggleApi()
        self.api.authenticate()
        self.sahne = Path(os.environ.get("JIFRAF_KAGGLE_SAHNE", "/tmp/jifraf_kaggle_sahne"))
        self.sahne.mkdir(parents=True, exist_ok=True)
        self._girdi = None
        self._kilit = threading.Lock()   # veri ve kayıt sürümleri aynı anda yüklenmesin

    # --- okuma
    def _girdi_kok(self):
        if self._girdi is None:
            ad = self.slug.split("/")[-1]
            aday = [Path(p).parent for p in sorted(Path("/kaggle/input").glob("**/son.json"))
                    if ad in str(p)] if Path("/kaggle/input").exists() else []
            if not aday:
                gec = Path("/tmp/jifraf_kaggle_indir")
                if not (gec / "son.json").exists():
                    try:
                        _yeniden("kaggle indirme", lambda: self.api.dataset_download_files(
                            self.slug, path=str(gec), unzip=True, quiet=False))
                    except Exception as e:  # noqa: BLE001 (dataset henüz yok)
                        _log(f"kaggle dataset indirilemedi ({type(e).__name__}: {str(e)[:120]})")
                aday = [gec] if (gec / "son.json").exists() else []
            self._girdi = aday[0] if aday else False
        return self._girdi or None

    def _klasor(self, uzak: str):
        kok = self._girdi_kok()
        if kok is None:
            return None
        if (kok / uzak).is_dir():
            return kok / uzak
        bas = uzak.split("/")[0]
        for uz in (".tar", ".zip"):
            if (kok / (bas + uz)).exists():
                acik = Path("/tmp/jifraf_kaggle_acik")
                if not (acik / bas).exists():
                    acik.mkdir(parents=True, exist_ok=True)
                    if uz == ".tar":
                        with tarfile.open(kok / (bas + uz)) as t:
                            t.extractall(acik)
                    else:
                        shutil.unpack_archive(str(kok / (bas + uz)), str(acik))
                return acik / uzak if (acik / uzak).exists() else None
        return None

    def son(self):
        kok = self._girdi_kok()
        return json.loads((kok / "son.json").read_text()) if kok and (kok / "son.json").exists() else None

    def kayit_indir(self, adim: int, hedef: Path) -> None:
        k = self._klasor(f"kayit/{adim}")
        assert k is not None, f"kaggle kaydı bulunamadı: kayit/{adim}"
        shutil.copytree(k, hedef)

    def klasor_indir(self, uzak: str, hedef: Path) -> bool:
        k = self._klasor(uzak)
        if k is None:
            return False
        if hedef.exists():
            shutil.rmtree(hedef)
        shutil.copytree(k, hedef)
        if (self.sahne / uzak).exists():
            shutil.rmtree(self.sahne / uzak)
        (self.sahne / uzak).parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(hedef, self.sahne / uzak, copy_function=_bagla)
        return True

    # --- yazma: sahneye bağla (sabit bağlantı, kopya yok), sürümü yalnız kayıtta yükle
    def klasor_yukle(self, yerel: Path, uzak: str) -> None:
        if (self.sahne / uzak).exists():
            shutil.rmtree(self.sahne / uzak)
        shutil.copytree(yerel, self.sahne / uzak, copy_function=_bagla)
        if uzak.startswith("durum"):
            return  # durum her kayıt sürümüyle birlikte gider
        self._surum(f"{uzak} güncellendi")

    def kayit_yukle(self, yerel: Path, adim: int) -> None:
        if (self.sahne / "kayit").exists():
            shutil.rmtree(self.sahne / "kayit")
        (self.sahne / "kayit").mkdir()
        shutil.copytree(yerel, self.sahne / "kayit" / str(adim), copy_function=_bagla)
        self._bekleyen = adim

    def son_yaz(self, d: dict) -> None:
        (self.sahne / "son.json").write_text(json.dumps(d))
        self._surum(f"kayıt {d['adim']}")

    def eskileri_sil(self, adim: int) -> None:
        pass  # her sürüm yalnız son kaydı içerir; eski sürümler _surum'da silinir

    def _surum(self, notlar):
        with self._kilit:
            self._surum_yukle(notlar)

    def _surum_yukle(self, notlar):
        ad = self.slug.split("/")[-1]
        (self.sahne / "dataset-metadata.json").write_text(json.dumps(
            {"title": ad, "id": self.slug, "licenses": [{"name": "other"}]}))
        try:
            self.api.dataset_status(self.slug)
            var = True
        except Exception:  # noqa: BLE001
            var = False
        if var:
            _yeniden("kaggle sürüm", lambda: self.api.dataset_create_version(
                str(self.sahne), version_notes=notlar, quiet=True, dir_mode="tar", delete_old_versions=True))
        else:
            _yeniden("kaggle dataset", lambda: self.api.dataset_create_new(
                str(self.sahne), public=False, quiet=True, dir_mode="tar"))

    def dene(self):
        _log("kaggle kimlik doğrulandı; dataset:", "var" if self.son() else "yok ya da boş")


class YerelHedef:
    """Deneme için: uzak yerine yerel bir dizin (JIFRAF_YEREL_UZAK). Düzen ve sıra HF/Kaggle ile aynı."""
    ad = "yerel"

    def __init__(self):
        self.kok = Path(os.environ["JIFRAF_YEREL_UZAK"])
        self.kok.mkdir(parents=True, exist_ok=True)

    def kayit_yukle(self, yerel, adim):
        shutil.copytree(yerel, self.kok / "kayit" / str(adim), dirs_exist_ok=True)

    def son_yaz(self, d):
        (self.kok / "son.json.gec").write_text(json.dumps(d))
        os.replace(self.kok / "son.json.gec", self.kok / "son.json")

    def son(self):
        p = self.kok / "son.json"
        return json.loads(p.read_text()) if p.exists() else None

    def eskileri_sil(self, adim):
        for d in (self.kok / "kayit").iterdir():
            if d.name != str(adim):
                shutil.rmtree(d)

    def kayit_indir(self, adim, hedef):
        shutil.copytree(self.kok / "kayit" / str(adim), hedef)

    def klasor_yukle(self, yerel, uzak):
        if (self.kok / uzak).exists():
            shutil.rmtree(self.kok / uzak)
        shutil.copytree(yerel, self.kok / uzak)

    def klasor_indir(self, uzak, hedef):
        if not (self.kok / uzak).exists():
            return False
        if hedef.exists():
            shutil.rmtree(hedef)
        shutil.copytree(self.kok / uzak, hedef)
        return True

    def dene(self):
        pass


def hedef_ac():
    h = os.environ.get("JIFRAF_KAYIT_HEDEF", "hf").lower()
    return {"kaggle": KaggleHedef, "yerel": YerelHedef}.get(h, HFHedef)()


def kayit_gonder(hedef, yerel: Path, adim: int) -> float:
    """Tek bir tamamlanmış kaydı yükler, son.json'u günceller, eskileri siler. Süreyi (dk) döndürür."""
    t = time.time()
    _dizin_listesi_yaz(yerel)
    n = boyut(yerel)
    hedef.kayit_yukle(yerel, adim)
    hedef.son_yaz({"adim": adim, "yol": f"kayit/{adim}", "zaman": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "bayt": n})
    hedef.eskileri_sil(adim)
    dk = (time.time() - t) / 60
    _log(f"{adim}. adım kaydı yüklendi: {n / 1e9:.1f} GB, {dk:.1f} dk ({n / 1e6 / max(1, dk * 60):.0f} MB/s)")
    return dk


def kayit_al(hedef, ckpt_dizin: Path):
    """Uzaktaki son kaydı ckpt_dizin/<adim> olarak indirir. Kayıt yoksa None."""
    s = hedef.son()
    if not s:
        return None
    adim = int(s["adim"])
    yer = ckpt_dizin / str(adim)
    if yer.exists():
        _log(f"{adim}. adım kaydı zaten yerelde")
        return adim
    ckpt_dizin.mkdir(parents=True, exist_ok=True)
    t = time.time()
    hedef.kayit_indir(adim, yer)
    _dizinleri_kur(yer)
    _log(f"{adim}. adım kaydı indirildi: {boyut(yer) / 1e9:.1f} GB, {(time.time() - t) / 60:.1f} dk")
    return adim


def tamam_kayitlar(ckpt_dizin: Path) -> list[int]:
    """Orbax kaydı geçici adla yazar, bitince '<adim>' adına çevirir: yalnız sayısal adlı dizinler tamamdır."""
    if not ckpt_dizin.exists():
        return []
    return sorted(int(d.name) for d in ckpt_dizin.iterdir() if d.is_dir() and d.name.isdigit())


class ArkaYukleyici(threading.Thread):
    """Eğitim sürerken yeni tamamlanan kayıtları sırayla yükler (her seferinde yalnız en yenisini)."""

    def __init__(self, hedef, ckpt_dizin: Path, baslangic=None, bekle_sn=30):
        super().__init__(daemon=True)
        self.hedef, self.ckpt, self.bekle = hedef, Path(ckpt_dizin), bekle_sn
        self.son_yuklenen = baslangic
        self.dur = threading.Event()
        self.mesgul = False
        self.sureler: list[float] = []
        self.hatalar: list[str] = []

    def _bir_tur(self) -> bool:
        k = tamam_kayitlar(self.ckpt)
        if not k or (self.son_yuklenen is not None and k[-1] <= self.son_yuklenen):
            return False
        adim = k[-1]
        time.sleep(5)  # orbax yeniden adlandırma ve yan dosyalar
        self.mesgul = True
        try:
            self.sureler.append(kayit_gonder(self.hedef, self.ckpt / str(adim), adim))
            self.son_yuklenen = adim
        except Exception as e:  # noqa: BLE001
            self.hatalar.append(f"{adim}: {type(e).__name__}: {str(e)[:300]}")
            _log(f"{adim}. adım kaydı YÜKLENEMEDİ: {self.hatalar[-1]}")
            time.sleep(60)
        finally:
            self.mesgul = False
        return True

    def run(self):
        while not self.dur.is_set():
            if not self._bir_tur():
                self.dur.wait(self.bekle)

    def bitir(self, son_an: float) -> None:
        """Eğitim bitti: kalan en yeni kaydı son_an'a (time.time()) kadar yüklemeye çalış."""
        self.dur.set()
        while self.is_alive() and time.time() < son_an:
            time.sleep(5)
        while time.time() < son_an:
            k = tamam_kayitlar(self.ckpt)
            if not k or (self.son_yuklenen is not None and k[-1] <= self.son_yuklenen):
                return
            self._bir_tur()
            if len(self.hatalar) >= 3:
                return


if __name__ == "__main__":
    import sys
    h = hedef_ac()
    if sys.argv[1:] == ["son"]:
        print(h.son())
    elif sys.argv[1:] == ["dene"]:
        h.dene()
        print("erişim tamam")
    else:
        print(__doc__)
