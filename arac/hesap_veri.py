"""P2: hesap aracı SFT verisi (programatik, öğretmensiz, CPU).

Amaç (P0 teşhisi): (1) araç sonucunu cevaba AKTARMA, (2) çok adımlı ifade KURGUSU.
sinav_tr'nin 11 şablonundan bilinçli farklı bağlamlar; her ailede 4-6 Türkçe kalıp, rastgele sayı, ilgisiz bilgi.
Tüm araç çıktıları hesap_araci.hesapla + sonuc_metni ile üretilir (ölçümle birebir).
Biçim oranları (üçüncü göz): seçenekli %40, serbest %25, çok adımlı %15, hata düzeltme %5, araçsız %15.
Ayrılmış aileler (AYRILMIS) ve her ailenin son kalıbı eğitime girmez: genelleme ölçümü için ayrı dosya.
Kullanım: python hesap_veri.py --out veri/ --n 3000 --tohum 20261226
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from hesap_araci import ARAC, HARF, hesapla, sonuc_metni, tr_sayi

AYRILMIS = {"doviz", "havuz", "cit", "not_hedef", "olcek"}


def tl(v):
    return f"{tr_sayi(v, 2)} TL"


# Her aile: R(rastgele) -> dict(kaliplar=[...], adimlar=[ifade,...], birim, celdiriciler=[değer,...], gerekce)
# Çok adımlı ailelerde adimlar>1: ikinci ifade ilk sonucu SAYI olarak kullanır ({s1} yer tutucusu).
def birim_fiyat(R):
    a, b, p1, p2 = R.randint(2, 9), R.randint(2, 9), R.randrange(15, 95, 5), R.randrange(10, 80, 5)
    AB = {"elma": "elmadan", "armut": "armuttan", "domates": "domatesten", "biber": "biberden", "pirinç": "pirinçten",
          "mercimek": "mercimekten", "un": "undan", "şeker": "şekerden"}
    m1, m2 = R.choice([("elma", "armut"), ("domates", "biber"), ("pirinç", "mercimek"), ("un", "şeker")])
    return dict(kaliplar=[
        f"Kilosu {p1} TL olan {AB[m1]} {a} kilo, kilosu {p2} TL olan {AB[m2]} {b} kilo alan biri toplam kaç TL öder?",
        f"Pazarda {m1} kilosu {p1} TL, {m2} kilosu {p2} TL. {a} kg {m1} ile {b} kg {m2} kaç TL tutar?",
        f"{a} kilo {m1} ({p1} TL/kg) ve {b} kilo {m2} ({p2} TL/kg) için ödenecek tutar nedir?",
        f"Bir lokanta kilosu {p1} TL'den {a} kg {m1}, kilosu {p2} TL'den {b} kg {m2} alıyor. Toplam harcama kaç TL?",
        f"Market fişinde {a} kg {m1} (kilosu {p1} TL) ve {b} kg {m2} (kilosu {p2} TL) var. Fişin toplamı kaç TL?"],
        adimlar=[f"{a}*{p1} + {b}*{p2}"], birim="TL", celdirici=[a * p1, (a + b) * p1, a * p2 + b * p1])


def para_ustu(R):
    n, f, v = R.randint(2, 6), R.randrange(35, 240, 5), R.choice([500, 1000, 2000])
    if n * f >= v:
        v = 2000 if n * f < 2000 else 5000
    return dict(kaliplar=[
        f"Tanesi {f} TL olan kitaptan {n} tane alan Ece kasaya {v} TL veriyor. Kaç TL para üstü alır?",
        f"{n} adet {f} TL'lik bilet alıp {v} TL ödeyen birine kaç TL geri verilir?",
        f"Bir öğrenci {v} TL ile çıkıyor ve tanesi {f} TL olan defterden {n} tane alıyor. Elinde kaç TL kalır?",
        f"Kasaya {v} TL veren müşteri {n} tane {f} TL'lik ürün aldı. Para üstü kaç TL?"],
        adimlar=[f"{v} - {n}*{f}"], birim="TL", celdirici=[n * f, v - f, v - (n - 1) * f])


def kesir_kalan(R):
    c = R.choice([60, 72, 84, 96, 120, 144, 180, 240])
    p, q = R.choice([(3, 4), (2, 3), (4, 5), (3, 5)]), R.choice([(1, 4), (1, 3), (1, 2), (1, 6)])
    ilk = c * p[0] // p[1] if c * p[0] % p[1] == 0 else None
    if ilk is None:
        c, p = 120, (3, 4)
    kalan1 = c - c // p[1] * p[0]
    return dict(kaliplar=[
        f"{c} litrelik bir deponun {p[0]}/{p[1]}'ü dolu. Doluluğun {q[0]}/{q[1]}'i kullanılırsa depoda kaç litre su kalır?",
        f"{c} sayfalık bir kitabın {p[0]}/{p[1]}'ünü okuyan Can, okuduğu kısmın {q[0]}/{q[1]}'ini tekrar okuyor. Kaç sayfa tekrar okumuştur?",
        f"Bir tarlanın alanı {c} dönüm; {p[0]}/{p[1]}'üne buğday ekiliyor, buğdaylı kısmın {q[0]}/{q[1]}'i hasat edildi. Hasat edilmeyen buğdaylı alan kaç dönüm?",
        f"{c} litre zeytinyağının {p[0]}/{p[1]}'ü şişelendi; şişelenenin {q[0]}/{q[1]}'i satıldı. Satılan kaç litredir?"],
        adimlar=None, ozel=[f"{c}*{p[0]}/{p[1]}*(1-{q[0]}/{q[1]})", f"{c}*{p[0]}/{p[1]}*{q[0]}/{q[1]}",
                            f"{c}*{p[0]}/{p[1]}*(1-{q[0]}/{q[1]})", f"{c}*{p[0]}/{p[1]}*{q[0]}/{q[1]}"],
        birim=["litre", "sayfa", "dönüm", "litre"], celdirici=[c * p[0] / p[1], c * q[0] / q[1], kalan1])


def boya_alan(R):
    a, b, f = R.randint(3, 12), R.randint(3, 9), R.randrange(40, 160, 10)
    return dict(kaliplar=[
        f"Eni {a} m, boyu {b} m olan bir duvarın metrekaresini boyatmak {f} TL. Duvarın tamamı kaç TL'ye boyanır?",
        f"{a} m'ye {b} m'lik dikdörtgen bir zemine metrekaresi {f} TL olan parke döşenecek. Toplam maliyet kaç TL?",
        f"Kenarları {a} m ve {b} m olan dikdörtgen bir bahçeye m² başına {f} TL'lik çim ekiliyor. Harcama ne kadar olur?",
        f"Metrekaresi {f} TL'ye halı yıkanıyor. {a} m × {b} m boyutundaki halının yıkama ücreti kaç TL?"],
        adimlar=[f"{a}*{b}*{f}"], birim="TL", celdirici=[2 * (a + b) * f, a * b, (a + b) * f])


def hacim(R):
    a, b, c = R.randint(2, 9) * 10, R.randint(2, 8) * 10, R.randint(2, 6) * 10
    return dict(kaliplar=[
        f"İç ölçüleri {a} cm, {b} cm ve {c} cm olan dikdörtgenler prizması biçimindeki akvaryum kaç litre su alır? (1 litre = 1000 cm³)",
        f"Boyutları {a} cm × {b} cm × {c} cm olan kutunun hacmi kaç litredir? (1000 cm³ = 1 L)",
        f"Uzunluğu {a} cm, genişliği {b} cm, yüksekliği {c} cm olan bir depo tamamen doldurulursa kaç litre gerekir?",
        f"Bir buzdolabı bölmesinin iç ölçüleri {a}, {b} ve {c} santimetredir. Bölme kaç litredir?"],
        adimlar=[f"{a}*{b}*{c}/1000"], birim="litre", celdirici=[a * b * c / 100, a * b * c, (a + b + c)])


def zaman(R):
    d = R.randint(75, 400)
    return dict(kaliplar=[
        f"Bir film {d} dakika sürüyor. Bu süre kaç saattir?",
        f"{d} dakikalık bir yolculuk kaç saat eder?",
        f"Bir maraton koşucusu yarışı {d} dakikada bitirdi. Süre saat cinsinden nedir?",
        f"Bir toplantı {d} dakika sürdü. Toplantı kaç saat sürmüştür?"],
        adimlar=[f"{d}/60"], birim="saat", celdirici=[d / 100, d // 60, d / 60 + 1])


def doviz(R):
    k, t = R.randrange(40, 900, 10), R.choice([34.5, 35.2, 36.8, 38.4, 41.25])
    return dict(kaliplar=[
        f"1 dolar {tr_sayi(t)} TL ise {k} dolar kaç TL eder?",
        f"Kur {tr_sayi(t)} TL iken {k} doları bozduran biri kaç TL alır?",
        f"Yurt dışından {k} dolara alınan bir ürünün TL karşılığı nedir? (1 dolar = {tr_sayi(t)} TL)",
        f"Doların {tr_sayi(t)} TL olduğu gün {k} dolar kaç TL yapar?"],
        adimlar=[f"{k}*{tr_sayi(t)}"], birim="TL", celdirici=[k / t, k * t / 10, k + t])


def fire(R):
    n, y = R.randrange(400, 5000, 100), R.choice([2, 3, 4, 5, 6, 8, 12])
    return dict(kaliplar=[
        f"Bir fabrikada günde {n} parça üretiliyor ve üretimin %{y}'i kusurlu çıkıyor. Günde kaç sağlam parça üretilir?",
        f"Bir fırın {n} ekmek pişiriyor; ekmeklerin yüzde {y}'si yanıyor. Satılabilir ekmek sayısı kaçtır?",
        f"{n} fidanın %{y}'i kurudu. Kaç fidan yaşıyor?",
        f"Bir matbaa {n} sayfa basıyor, %{y} fire veriyor. Kullanılabilir sayfa sayısı nedir?"],
        adimlar=[f"{n}*(1-{y}/100)"], birim="adet", celdirici=[n * y / 100, n - y, n * (1 + y / 100)])


def karisim(R):
    a, b, p1, p2 = R.randint(2, 8), R.randint(2, 8), R.randrange(100, 300, 10), R.randrange(200, 500, 10)
    return dict(kaliplar=[
        f"Kilosu {p1} TL olan çaydan {a} kg ile kilosu {p2} TL olan çaydan {b} kg karıştırılıyor. Karışımın kilosu kaç TL'ye gelir?",
        f"Bir kuruyemişçi kilogramı {p1} TL olan fındıktan {a} kg, {p2} TL olan fıstıktan {b} kg karıştırıyor. Karışımın kilogram fiyatı nedir?",
        f"{a} kg {p1} TL/kg kahve ile {b} kg {p2} TL/kg kahve harmanlanıyor. Harmanın birim fiyatı kaç TL?",
        f"Fiyatı {p1} TL olan {a} kilo bal ile fiyatı {p2} TL olan {b} kilo bal karışıyor. Karışımın kilosu kaç TL'dir?"],
        adimlar=[f"({a}*{p1} + {b}*{p2})/({a}+{b})"], birim="TL", celdirici=[(p1 + p2) / 2, a * p1 + b * p2, (p1 + p2) / (a + b)])


def karo_ekok(R):
    a, b = R.choice([(12, 18), (8, 12), (15, 20), (6, 10), (9, 12), (14, 21), (16, 24), (10, 25)])
    return dict(kaliplar=[
        f"Eni {a} cm, boyu {b} cm olan dikdörtgen karolar yan yana dizilerek kare bir alan oluşturulacak. Karenin kenarı en az kaç cm olur?",
        f"Kenarları {a} cm ve {b} cm olan tuğlalarla boşluksuz döşenmiş en küçük karenin bir kenarı kaç cm'dir?",
        f"{a} cm × {b} cm boyutundaki fayanslarla kaplanabilecek en küçük kare zeminin kenar uzunluğu nedir?",
        f"Bir mozaikte {a} cm'ye {b} cm'lik parçalar kullanılıyor. Parçalarla tam doldurulabilen en küçük karenin kenarı kaç cm?"],
        adimlar=[f"ekok({a}, {b})"], birim="cm", celdirici=[a * b, a + b, __import__("math").gcd(a, b)])


def ebob_paket(R):
    a, b = R.choice([(24, 36), (18, 30), (40, 56), (45, 60), (32, 48), (28, 42), (36, 54)])
    return dict(kaliplar=[
        f"{a} kalem ve {b} silgi, her pakette aynı sayıda kalem ve aynı sayıda silgi olacak biçimde artmadan paketlenecek. En çok kaç paket yapılabilir?",
        f"{a} kırmızı ve {b} mavi bilye eşit gruplara bölünecek, her grupta iki renkten de eşit sayıda olacak. En fazla kaç grup oluşur?",
        f"Bir öğretmen {a} elma ile {b} portakalı öğrencilere, her öğrenciye eşit sayıda elma ve eşit sayıda portakal düşecek şekilde dağıtacak. En çok kaç öğrenciye dağıtabilir?",
        f"{a} m ve {b} m uzunluğundaki iki ip, eşit ve olabildiğince uzun parçalara kesilecek. Bir parça kaç m olur?"],
        adimlar=[f"ebob({a}, {b})"], birim=["paket", "grup", "öğrenci", "m"], celdirici=[a + b, __import__("math").lcm(a, b), b - a])


def tasarruf(R):
    a, d, n = R.randrange(20, 100, 10), R.randrange(5, 30, 5), R.randint(6, 15)
    return dict(kaliplar=[
        f"Ayşe ilk hafta {a} TL biriktiriyor ve her hafta bir önceki haftadan {d} TL fazla biriktiriyor. {n}. hafta kaç TL biriktirir?",
        f"Bir koşucu ilk gün {a} m koşuyor, her gün {d} m artırıyor. {n}. gün kaç metre koşar?",
        f"Bir fidan ilk ay {a} mm, sonraki her ay bir önceki aydan {d} mm fazla uzuyor. {n}. ay kaç mm uzar?",
        f"Bir kütüphaneye ilk gün {a} kitap geliyor, her gün {d} kitap daha fazla geliyor. {n}. gün kaç kitap gelir?"],
        adimlar=[f"{a} + ({n}-1)*{d}"], birim=["TL", "m", "mm", "kitap"], celdirici=[a + n * d, a * n, a + (n - 2) * d])


def havuz(R):
    a, b = R.choice([(6, 3), (12, 4), (10, 15), (12, 6), (20, 5), (8, 24), (18, 9)])
    return dict(kaliplar=[
        f"Bir havuzu A musluğu tek başına {a} saatte, B musluğu {b} saatte dolduruyor. İkisi birlikte havuzu kaç saatte doldurur?",
        f"Bir işi Ali {a} günde, Veli {b} günde bitiriyor. Birlikte çalışırlarsa iş kaç günde biter?",
        f"İki yazıcıdan biri bir raporu {a} dakikada, diğeri {b} dakikada basıyor. Birlikte kaç dakikada basarlar?",
        f"Bir tarlayı birinci traktör {a} saatte, ikincisi {b} saatte sürüyor. İkisi beraber kaç saatte sürer?"],
        adimlar=[f"1/(1/{a} + 1/{b})"], birim=["saat", "gün", "dakika", "saat"], celdirici=[(a + b) / 2, a + b, abs(a - b)])


def yakit(R):
    km, l, f = R.randrange(120, 900, 20), R.choice([5, 6, 6.5, 7, 8, 9]), R.choice([42, 44.5, 46, 48.2, 50])
    return dict(kaliplar=[
        f"100 km'de {tr_sayi(l)} litre yakan bir araç {km} km yol gidiyor. Yakıtın litresi {tr_sayi(f)} TL ise yakıt masrafı kaç TL olur?",
        f"Aracı 100 kilometrede {tr_sayi(l)} L tüketen biri {km} km'lik yolculuk yapacak. Litresi {tr_sayi(f)} TL'den yakıta kaç TL öder?",
        f"{km} km'lik yolda, 100 km'de {tr_sayi(l)} litre harcayan otomobilin yakıt gideri nedir? (1 L = {tr_sayi(f)} TL)",
        f"Bir kamyonet 100 km'de {tr_sayi(l)} litre yakıyor. {km} km gittiğinde, litresi {tr_sayi(f)} TL olan yakıttan kaç TL'lik harcar?"],
        adimlar=[f"{km}/100*{tr_sayi(l)}*{tr_sayi(f)}"], birim="TL", celdirici=[km * l * f, km / 100 * l, km * f / 100])


def kira(R):
    k, r = R.randrange(8000, 30000, 500), R.choice([10, 20, 25, 30, 40, 50])
    return dict(kaliplar=[
        f"Aylık kirası {tr_sayi(k)} TL olan bir eve iki yıl üst üste her yıl %{r} zam yapılıyor. İki yıl sonra kira kaç TL olur?",
        f"Bir abonelik ücreti {tr_sayi(k)} TL; iki kez art arda %{r} artıyor. Son ücret kaç TL?",
        f"{tr_sayi(k)} TL değerindeki bir arsanın değeri iki yıl boyunca her yıl bir önceki yıla göre %{r} artıyor. İki yıl sonraki değeri nedir?",
        f"Bir işçinin maaşı {tr_sayi(k)} TL; iki yıl, her yıl %{r} zamlanıyor. Yeni maaşı kaç TL?"],
        adimlar=[f"{k}*(1+{r}/100)**2"], birim="TL", celdirici=[k * (1 + 2 * r / 100), k * (1 + r / 100), k * r / 100 * 2])


def bilet_denklem(R):
    y, c = R.randrange(100, 300, 10), R.randrange(40, 90, 10)
    n, x = R.randint(8, 30), None
    x = R.randint(2, n - 2)
    t = x * y + (n - x) * c
    return dict(kaliplar=[
        f"Bir tiyatroda tam bilet {y} TL, öğrenci bileti {c} TL. {n} bilet için toplam {tr_sayi(t)} TL ödendi. Kaç tam bilet satılmıştır?",
        f"Bir kafede büyük kahve {y} TL, küçük kahve {c} TL. Toplam {n} kahve için {tr_sayi(t)} TL ödendiyse kaç büyük kahve alınmıştır?",
        f"Bir mağazada gömlek {y} TL, çorap {c} TL. {n} parça ürüne {tr_sayi(t)} TL verildi. Kaç gömlek alındı?",
        f"Bir konserde VIP bilet {y} TL, normal bilet {c} TL. Satılan {n} biletten {tr_sayi(t)} TL gelir elde edildi. Kaç VIP bilet satıldı?"],
        adimlar=[f"{y}*x + {c}*({n}-x) = {t}"], birim=["bilet", "kahve", "gömlek", "bilet"], celdirici=[n - x, t // y, x + 1])


def cit(R):
    a, b, f = R.randint(5, 40), R.randint(5, 30), R.randrange(30, 150, 10)
    return dict(kaliplar=[
        f"Eni {a} m, boyu {b} m olan dikdörtgen bir bahçenin çevresine metresi {f} TL'den tel çekilecek. Kaç TL harcanır?",
        f"Kenarları {a} m ve {b} m olan bir arsanın etrafı metresi {f} TL olan çitle çevrilecek. Toplam maliyet nedir?",
        f"{a} m × {b} m'lik bir sahanın çevresine metre başına {f} TL'lik bant döşenecek. Ücret kaç TL?",
        f"Dikdörtgen bir tarlanın kenarları {a} m ve {b} m. Çevresine metresi {f} TL'den duvar örülürse kaç TL tutar?"],
        adimlar=[f"2*({a}+{b})*{f}"], birim="TL", celdirici=[a * b * f, (a + b) * f, 2 * (a + b)])


def kardes_yas(R):
    k, d = R.randint(4, 15), R.randint(2, 9)
    b = k + d
    return dict(kaliplar=[
        f"İki kardeşin yaşları toplamı {k + b}, aralarındaki yaş farkı {d}'dir. Küçük kardeş kaç yaşındadır?",
        f"Elif ile ağabeyinin yaşları toplamı {k + b}'dir. Ağabeyi Elif'ten {d} yaş büyükse Elif kaç yaşındadır?",
        f"Toplam yaşları {k + b} olan iki kuzenden büyüğü küçüğünden {d} yaş büyüktür. Küçük kuzen kaç yaşındadır?",
        f"İkiz olmayan iki kardeşten büyüğü küçüğünden {d} yaş büyük ve yaşları toplamı {k + b}. Küçüğün yaşı nedir?"],
        adimlar=[f"x + (x+{d}) = {k + b}"], birim="yaş", celdirici=[b, (k + b) / 2, k + d + 1])


def not_hedef(R):
    n, o, h = R.randint(3, 6), R.randint(55, 75), R.randint(70, 85)
    return dict(kaliplar=[
        f"Bir öğrencinin {n} sınavdaki not ortalaması {o}. Bir sınav daha girip ortalamasını {h} yapmak için son sınavdan kaç alması gerekir?",
        f"{n} maçta ortalama {o} sayı atan bir basketbolcu, sıradaki maçla ortalamasını {h} yapmak istiyor. O maçta kaç sayı atmalı?",
        f"Bir mağazanın {n} günlük ortalama satışı {o} adet. Ertesi gün kaç satış yaparsa {n + 1} günlük ortalama {h} olur?",
        f"{n} ölçümün ortalaması {o}. Yeni bir ölçümle ortalamanın {h} olması için yeni ölçüm kaç olmalıdır?"],
        adimlar=[f"{h}*({n}+1) - {n}*{o}"], birim="", celdirici=[h, 2 * h - o, h * n - o])


def maas(R):
    m, v, s = R.randrange(20000, 80000, 1000), R.choice([10, 15, 20, 25]), R.randrange(500, 3000, 100)
    return dict(kaliplar=[
        f"Brüt maaşı {tr_sayi(m)} TL olan bir çalışanın maaşından %{v} vergi ve ayrıca {tr_sayi(s)} TL sigorta kesiliyor. Eline kaç TL geçer?",
        f"{tr_sayi(m)} TL'lik bir hak edişten önce %{v} stopaj, sonra {tr_sayi(s)} TL masraf düşülüyor. Kalan tutar nedir?",
        f"Bir serbest çalışan {tr_sayi(m)} TL kazanıyor; %{v} vergi ve {tr_sayi(s)} TL aidat ödüyor. Net kazancı kaç TL?",
        f"Aylık geliri {tr_sayi(m)} TL olan birinden %{v} kesinti ve {tr_sayi(s)} TL sabit ödeme düşülürse ne kalır?"],
        adimlar=[f"{m}*(1-{v}/100) - {s}"], birim="TL", celdirici=[m * (1 - v / 100), m - s - v, (m - s) * v / 100])


def olcek(R):
    o, cm = R.choice([100000, 200000, 250000, 500000, 1000000]), R.randint(3, 18)
    return dict(kaliplar=[
        f"1/{tr_sayi(o)} ölçekli bir haritada iki şehir arası {cm} cm'dir. Gerçek uzaklık kaç km'dir?",
        f"Ölçeği 1:{tr_sayi(o)} olan haritada {cm} cm ölçülen yol gerçekte kaç kilometredir?",
        f"Bir haritanın ölçeği 1/{tr_sayi(o)}. Haritada {cm} cm olan göl kıyısı kaç km uzunluğundadır?",
        f"1/{tr_sayi(o)} ölçekli krokide {cm} santimetrelik mesafe gerçekte kaç km eder?"],
        adimlar=[f"{cm}*{o}/100000"], birim="km", celdirici=[cm * o / 1000, cm * o / 10000000, cm * o / 100])


def iki_adim_alisveris(R):
    n, f, r = R.randint(3, 9), R.randrange(150, 900, 50), R.choice([10, 15, 20, 25, 30])
    return dict(kaliplar=[
        f"Tanesi {f} TL olan üründen {n} tane alan bir müşteriye toplam tutar üzerinden %{r} indirim yapılıyor. Kaç TL öder?",
        f"{n} adet {f} TL'lik sandalye alan bir kafe, toplamda %{r} indirim kazanıyor. İndirimli tutar nedir?",
        f"Bir okul tanesi {f} TL olan {n} sözlük alıyor ve faturaya %{r} indirim uygulanıyor. Okul kaç TL öder?",
        f"Birim fiyatı {f} TL olan {n} parça malzemenin toplamına %{r} indirim yapılırsa ödenecek tutar kaç TL olur?"],
        adimlar=[f"{n}*{f}", "{s1}*(1-" + f"{r}/100)"], birim="TL", celdirici=[n * f, n * f * r / 100, n * f - r])


def iki_adim_ortalama(R):
    xs = [R.randint(40, 99) for _ in range(R.randint(4, 6))]
    c = R.choice(xs)
    return dict(kaliplar=[
        f"Bir öğrencinin notları {', '.join(map(str, xs))}. En düşük not yerine {c} yazılırsa yeni ortalama ne olur?",
        f"Bir haftalık sıcaklıklar {', '.join(map(str, xs))} derece. Bu değerlerin toplamı ve ortalaması nedir? Ortalamayı yaz.",
        f"Bir dükkânın günlük satışları {', '.join(map(str, xs))} adet. Günlük ortalama satış kaçtır?",
        f"Bir takımın maç skorları {', '.join(map(str, xs))}. Takımın maç başına ortalama skoru nedir?"],
        adimlar=None, ozel=None, ikili=[f"{'+'.join(map(str, xs))}", "{s1}/" + str(len(xs))],
        ilk_kalip_ozel=f"({'+'.join(map(str, xs))} - {min(xs)} + {c})/{len(xs)}",
        birim="", celdirici=[sum(xs), sum(xs) / (len(xs) - 1), max(xs) - min(xs)])


AILELER = [birim_fiyat, para_ustu, kesir_kalan, boya_alan, hacim, zaman, doviz, fire, karisim, karo_ekok, ebob_paket,
           tasarruf, havuz, yakit, kira, bilet_denklem, cit, kardes_yas, not_hedef, maas, olcek, iki_adim_alisveris,
           iki_adim_ortalama]

TALIMATLAR = ["Yalnızca doğru seçeneğin harfini yaz.", "Doğru seçeneği işaretle.", "Hangisi doğru?", ""]
SISTEMLER = None  # şablonun varsayılan sistem istemi + araç şeması kullanılır


def secenekli(R, dogru, celdirici, birim):
    deg = [dogru]
    for c in celdirici:
        if all(abs(float(c) - float(d)) > 1e-6 * max(1, abs(float(d))) for d in deg) and float(c) > 0:
            deg.append(c)
    while len(deg) < 4:
        c = dogru * R.choice([0.5, 0.8, 1.25, 1.5, 2]) + R.choice([0, 1, -1])
        if all(abs(c - d) > 1e-6 for d in deg) and c > 0:
            deg.append(c)
    deg = deg[:4]
    R.shuffle(deg)
    yaz = lambda v: (tl(v) if birim == "TL" else f"{tr_sayi(v, 2)} {birim}".strip())
    sec = {h: yaz(v) for h, v in zip(HARF, deg)}
    if len(set(sec.values())) < 4:
        return None, None
    return sec, HARF[deg.index(dogru)]


def cagri(i, ifade):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": "hesap", "arguments": {"ifade": ifade}}}]}


def ornek_uret(R, aile, bicim, kalip_idx=None, egitim=True):
    d = aile(R)
    kal = d["kaliplar"]
    k = kalip_idx if kalip_idx is not None else R.randrange(len(kal) - 1 if egitim else len(kal))
    if not egitim and kalip_idx is None:
        k = len(kal) - 1
    soru = kal[k]
    birim = d["birim"][k] if isinstance(d["birim"], list) else d["birim"]
    if d.get("ikili"):
        adimlar = [d["ilk_kalip_ozel"]] if k == 0 else d["ikili"]
    elif d.get("ozel"):
        adimlar = [d["ozel"][k]]
    else:
        adimlar = list(d["adimlar"])
    # adımları çalıştır (ara sonuç SAYI olarak sonraki ifadeye girer)
    sonuclar, ifadeler = [], []
    for a in adimlar:
        ifd = a.replace("{s1}", sonuc_metni(sonuclar[-1]).replace(".", "").replace(",", ".")) if sonuclar else a
        ifadeler.append(ifd)
        sonuclar.append(hesapla(ifd))
    if len(ifadeler) > 1 and bicim not in ("cok_adim",):
        bicim = "cok_adim"
    dogru = sonuclar[-1]
    msj = []
    cevap_birim = f" {birim}" if birim else ""
    if bicim == "secenekli":
        sec, harf = secenekli(R, dogru, d["celdirici"], birim)
        if sec is None:
            return None
        talimat = R.choice(TALIMATLAR)
        msj.append({"role": "user", "content": soru + "\n" + "\n".join(f"{h}) {sec[h]}" for h in HARF) + (("\n\n" + talimat) if talimat else "")})
        msj += [cagri(0, ifadeler[0]), {"role": "tool", "content": sonuc_metni(dogru)}]
        son = harf if talimat.startswith("Yalnızca") else R.choice([f"{harf}) {sec[harf]}", f"Cevap {harf}: {sec[harf]}.",
                                                                     f"{harf}. Hesap sonucu {sonuc_metni(dogru)}, bu da {sec[harf]} seçeneğidir."])
        msj.append({"role": "assistant", "content": son})
    else:
        msj.append({"role": "user", "content": soru})
        if bicim == "hata":
            bozuk = ifadeler[0] + R.choice([" TL", " kg", " eder", " = ?"])
            try:
                hesapla(bozuk)
                return None
            except Exception as e:  # noqa: BLE001
                msj += [cagri(0, bozuk), {"role": "tool", "content": f"Hata: {type(e).__name__}: {e}"[:120]}]
        for i, (ifd, s) in enumerate(zip(ifadeler, sonuclar)):
            msj += [cagri(i + 1, ifd), {"role": "tool", "content": sonuc_metni(s)}]
        if len(ifadeler) > 1:
            son = R.choice([f"Önce {sonuc_metni(sonuclar[0])} bulunur, sonra sonuç {sonuc_metni(dogru)}{cevap_birim} olur.",
                            f"Ara sonuç {sonuc_metni(sonuclar[0])}; cevap {sonuc_metni(dogru)}{cevap_birim}."])
        else:
            son = R.choice([f"Sonuç {sonuc_metni(dogru)}{cevap_birim}.", f"Cevap: {sonuc_metni(dogru)}{cevap_birim}.",
                            f"{sonuc_metni(dogru)}{cevap_birim} olur.", f"Hesaplamaya göre {sonuc_metni(dogru)}{cevap_birim}."])
        msj.append({"role": "assistant", "content": son})
    return {"aile": aile.__name__, "kalip": k, "bicim": bicim, "messages": msj, "tools": [ARAC],
            "dogru_harf": harf if bicim == "secenekli" else None,
            "altin": sonuc_metni(dogru), "ifadeler": ifadeler}


ARACSIZ = [
    ("EKOK ne demek?", "En küçük ortak kat: iki ya da daha çok sayının ortak katlarının en küçüğüdür. Örneğin 4 ve 6'nın EKOK'u 12'dir."),
    ("EBOB nedir?", "En büyük ortak bölen: sayıları kalansız bölen en büyük sayıdır. 12 ile 18'in EBOB'u 6'dır."),
    ("Yüzde hesabı nasıl yapılır?", "Bir sayının yüzde p'si, sayı ile p'nin çarpılıp 100'e bölünmesiyle bulunur."),
    ("Aritmetik dizi nedir?", "Ardışık terimleri arasındaki fark sabit olan dizidir; bu farka ortak fark denir."),
    ("Ortalama nasıl bulunur?", "Değerlerin toplamı, değer sayısına bölünür."),
    ("Basit faiz ile bileşik faiz arasındaki fark nedir?", "Basit faizde faiz yalnız ana paraya, bileşik faizde ana para ile birikmiş faize işler."),
    ("Dikdörtgenin alanı nasıl hesaplanır?", "Kısa kenar ile uzun kenar çarpılır."),
    ("Bir saat kaç dakikadır?", "Bir saat 60 dakikadır."),
    ("Ters orantı ne demek?", "Bir çokluk artarken diğerinin aynı oranda azalmasıdır; çarpımları sabit kalır."),
    ("Olasılık nedir?", "Bir olayın gerçekleşme şansının 0 ile 1 arasında bir sayıyla ifadesidir: istenen durum sayısı / tüm durumlar."),
    ("Merhaba, nasılsın?", "Merhaba! İyiyim, teşekkür ederim. Size nasıl yardımcı olabilirim?"),
    ("Hesap makinesi aracını ne zaman kullanırsın?", "Sayısal bir sonucu kesin bulmam gerektiğinde hesap aracını çağırırım; kavram sorularında gerek yoktur."),
]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--n", type=int, default=3000)
    a.add_argument("--n-ayrik", type=int, default=300)
    a.add_argument("--tohum", type=int, default=20261226)
    x = a.parse_args()
    R = random.Random(x.tohum)
    egit = [f for f in AILELER if f.__name__ not in AYRILMIS]
    bicimler = ["secenekli"] * 40 + ["serbest"] * 25 + ["cok_adim"] * 6 + ["hata"] * 5 + ["aracsiz"] * 15  # iki_adim aileleri diğer biçimlerden de çok adıma döner, toplam ~%15
    x.out.mkdir(parents=True, exist_ok=True)
    say = {}
    with open(x.out / "hesap_arac_egitim.jsonl", "w", encoding="utf-8") as f:
        i = 0
        while i < x.n:
            b = R.choice(bicimler)
            if b == "aracsiz":
                q, c = R.choice(ARACSIZ)
                r = {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": c}], "tools": [ARAC],
                     "aile": "aracsiz", "bicim": "aracsiz"}
            else:
                aile = R.choice([f_ for f_ in egit if f_.__name__.startswith("iki_adim")]) if b == "cok_adim" else R.choice(egit)
                r = ornek_uret(R, aile, b)
                if r is None:
                    continue
            r["id"] = f"hesap-{i:05d}"
            r["kaynak"] = f"jifraf/hesap_arac/{r['bicim']}"
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            say[r["bicim"]] = say.get(r["bicim"], 0) + 1
            i += 1
    # genelleme ölçümü: ayrılmış aileler + bilinen ailelerin ayrılmış son kalıbı, seçenekli (sinav_tr ile aynı biçim)
    ayr = []
    for j in range(x.n_ayrik):
        tur = "ayrik_aile" if j % 2 == 0 else "ayrik_kalip"
        havuz_ = [f_ for f_ in AILELER if (f_.__name__ in AYRILMIS) == (tur == "ayrik_aile") and not f_.__name__.startswith("iki_adim")]
        for _ in range(20):
            aile = R.choice(havuz_)
            r = ornek_uret(R, aile, "secenekli", egitim=False)
            if r:
                break
        u = r["messages"][0]["content"].split("\n")
        soru = u[0]
        sec = {l[0]: l[3:] for l in u[1:5]}
        harf = r["dogru_harf"]
        ayr.append({"id": f"ayrik-{j:04d}", "alan": "matematik", "alt_tur": f"{tur}/{r['aile']}", "soru": soru,
                    "secenekler": sec, "dogru": harf, "altin": r["altin"]})
    with open(x.out / "hesap_arac_ayrik.jsonl", "w", encoding="utf-8") as f:
        for r in ayr:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps({"egitim": say, "ayrik": len(ayr)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
