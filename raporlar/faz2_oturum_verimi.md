# Faz 2 Kaggle koşucusu: oturum başına verim (16 Ara 2026)

Dosya: `kaggle/jifraf2b_faz2.py` (ve aynı içerikli `.ipynb`). Eğitim ayarları, veri sırası ve `steps` değişmedi.

## Ne değişti

1. **Dur dosyası (en büyük kazanç).** MaxText eğitim döngüsüne küçük bir yama: `JIFRAF_DUR` dosyası görülünce adım biter, döngü çıkar, MaxText son adımın kaydını alır (`save_checkpoint_on_completion`). Eskiden 8 sa 10 dk'da SIGKILL vardı ve son 400'lük kayıttan sonraki adımlar kayboluyordu.
   Yeni süreler: 8 sa 25 dk'da dur dosyası (`JIFRAF_DUR_DK`), 8 sa 40 dk'da hâlâ çalışıyorsa zorla durdurma (`JIFRAF_BITIS_DK`). Süre denetimi ayrı iş parçacığında, süreç sessiz kalsa da çalışır.
2. **Önceki kayıt doğrudan yerel diske.** Girdi -> /kaggle/working -> /tmp yerine girdi -> /tmp/run (tek kopya). idx gibi küçük dosyalar çıktıda kalır.
3. **Paralel hazırlık.** MaxText kurulumu, veri kopyası, taze veri, önceki kayıt ve derleme önbelleği aynı anda iner. Kopyalar 256 MB parçalarla 16 iş parçacığında yapılır (son kaydın çıktıya kopyası da).
4. **Kalıcı derleme önbelleği.** `jax_cache_dir=/tmp/jax_cache`; oturum sonunda kayıttan sonra, çıktıya yer varsa (`JIFRAF_CIKTI_SINIR`, 19 GB) `jax_cache/` olarak yazılır, sonraki oturum girdiden geri yükler.
5. **Sürüm kilidi.** `tpu-requirements.txt` `>=` ile yazılı; her oturum başka jax/libtpu gelebiliyordu (önbellek tutmaz, eğitim yarıda sürüm değiştirir). Kurulum sonrası `mt_kilit.txt` yazılır, sonraki oturum `-c` kısıtı olarak kullanır; kurulum olmazsa kilitsiz kurulur. Kapatmak için `JIFRAF_KILIT=0`.
6. **Karışım indeksi önbelleği.** `blend_cache_dir=run/idx/karisim` (anahtarı ağırlık ve boyuta bağlı, güvenli).
7. **Ölçüm.** `durum/oturum_*.json` artık aşama sürelerini (kurulum, kopyalar, hazırlık, ilk adıma kadar geçen süre, dur dosyasından çıkışa, çıktıya kopya) yazıyor. Sonraki ayarlar gerçek ölçümle yapılabilir.

## Tahmini kazanç (oturum başına)

| Kalem | Kazanç | Kaynak |
|---|---|---|
| Son kayıttan sonra kaybolan adımlar | v9: 380 adım (26 dk), v10: 250 adım (17 dk) | koşu kayıtları |
| Durdurma 15 dk daha geç | 15 dk | ayar |
| Paralel hazırlık + tek kopya + derleme önbelleği | 8-12 dk | tahmin (hazırlık yükü v10'dan ~25 dk çıkarıldı) |
| **Toplam** | **~40-53 dk (0,7-0,9 saat)** | |

Adım olarak: ~4,13 sn/adımda 580-770 adım; oturum başına kaydedilen ~6.400 adımdan ~7.000-7.200'e (%9-12).
16.000 adımlık bu koşu yine 3 oturum sürer; daha uzun koşularda yaklaşık her 9-10 oturumda bir oturum (ve onun sıra bekleyişi) kazanılır. Sıra bekleme süresi koddan düzelmez.

## Veri yükleme

Adım başına veri ihtiyacı küçük: 128 örnek / ~4,1 sn, yani ~31 örnek/sn (hesap). Yerel diske kopyadan sonra adım başına darboğaz gösteren bir kayıt yok; asıl maliyet oturum başındaki kopyaydı, o artık kurulumla paralel. `grain_worker_count` değiştirilmedi: yineleyici durumunun kayıttan geri yüklenmesini bozabilir.

## Denenmesi gerekenler

- Gerçek TPU'da denenmedi. Burada sahte bir eğitim süreciyle denendi: devam, dur dosyası, zorla durdurma, ilk oturum, taze veri ve önbellek yolları çalıştı; yama gerçek MaxText 4b5b24c `train.py` üstünde tam bir kez uygulanıyor.
- İlk yeni oturumda önbellek ve kilit yoktur; kazancın önbellek kısmı ikinci oturumdan başlar.
- Önbellek ve kilidin sonraki oturuma geçmesi için önceki oturumun çıktısı (kayıtla birlikte) girdiye eklenmeli; yoksa kod bunlarsız çalışır.
- İlk oturumun `kayit_cikti` ve `cikis_dk` süreleri, 8 sa 25 dk'nın daha ileri alınıp alınamayacağını gösterir.
