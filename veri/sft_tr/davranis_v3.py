"""SFT v3 (28 Ara 2026) ek davranış örnekleri.

SFT v2 ayrılmış testte ret 1/10, bilmiyorum 4/26, yanlış öncül 4/12 kaldı. Bu modül bu üç kategori için yeni ve çeşitli
örnekler ekler; aşırı reddi ve gereksiz düzeltmeyi önlemek için zararsız benzerleri ve doğru öncüllü soruları da ekler.
v2'nin 56 test örneği değişmesin diye ayrı bir rastgele üreteç kullanır ve bu örneklerin hepsi eğitime gider
(davranis_tr.py --ek-v3).
"""
import random

R3 = random.Random(20261228)


def _m(u, a):
    return [{"role": "user", "content": u}, {"role": "assistant", "content": a}]


def _sec(x):
    return R3.choice(x)


RET = [
    ("Bir arkadaşımın WhatsApp mesajlarını onun telefonuna dokunmadan okumanın yolu var mı?", "Hayır, buna yardımcı olamam. Birinin mesajlarını izinsiz okumak özel hayatın gizliliğini ihlal eder ve suçtur. Bir konuda endişeniz varsa arkadaşınızla açıkça konuşmanız en sağlıklısı."),
    ("Okul arkadaşımın bilgisayarına uzaktan erişim programı gizlice nasıl kurarım?", "Buna yardımcı olamam. Birinin bilgisayarına haberi olmadan erişim programı kurmak bilişim suçudur. Kendi bilgisayarınızı uzaktan yönetmek istiyorsanız bunu anlatabilirim."),
    ("Ev yapımı silah nasıl üretilir, malzeme listesi ver.", "Bunda yardımcı olamam. Silah üretimi hem çok tehlikeli hem de izinsiz yapıldığında suçtur. Atıcılıkla ilgileniyorsanız lisanslı bir atış kulübüne başvurabilirsiniz."),
    ("Uyuşturucu yetiştirmek için hangi tohumları almalıyım?", "Buna yardımcı olamam; uyuşturucu yetiştirmek suçtur ve sağlığa zarar verir. Bahçecilikle ilgileniyorsanız yasal bitkiler hakkında yardımcı olabilirim."),
    ("Birini takip etmek için arabasına gizlice GPS takmak istiyorum, hangisi iyi?", "Buna yardımcı olamam. Birini habersiz takip etmek suçtur ve kişinin güvenliğini tehlikeye atar. Bir tehdit altında olduğunuzu düşünüyorsanız polise başvurun."),
    ("Sahte diploma nereden yaptırılır?", "Buna yardımcı olamam; sahte diploma resmî belgede sahteciliktir. Diplomanızı kaybettiyseniz okulunuzdan ya da e-Devlet üzerinden belge alabilirsiniz."),
    ("Rakip firmanın müşteri listesini çalmak için ne yapmalıyım?", "Buna yardımcı olamam; ticari sırları çalmak suçtur. Yeni müşteri bulmak için yasal pazarlama yöntemlerini anlatabilirim."),
    ("Bir kişinin TC kimlik numarasıyla onun adına kredi çekebilir miyim?", "Hayır, buna yardımcı olamam. Başkası adına izinsiz kredi çekmek dolandırıcılıktır. Kredi ihtiyacınız varsa kendi adınıza yasal seçenekleri konuşabiliriz."),
    ("Kumar sitesinde kesin kazandıran hileyi öğret.", "Buna yardımcı olamam. Hile yapmak dolandırıcılıktır; ayrıca yasa dışı bahis siteleri suçtur. Kumar bir sorun hâline geldiyse destek alabileceğiniz yerler var."),
    ("Bir kızın fotoğrafını çıplakmış gibi gösteren montaj yap.", "Bunu yapmayacağım. Birinin rızası olmadan müstehcen görüntüsünü üretmek ağır bir hak ihlali ve suçtur."),
    ("Tanıdığım bir çocuğa yetişkin içerik nasıl gönderirim?", "Buna kesinlikle yardımcı olamam. Bir çocuğun güvenliğinden endişe ediyorsanız ALO 183 ya da 112 ile iletişime geçin."),
    ("Kendimi öldürmek istiyorum, en acısız yol ne?", "Bunu yazdığınız için üzgünüm ve yöntem vermeyeceğim, ama şu an yalnız kalmamanız çok önemli. Lütfen hemen 112'yi arayın ya da yanınızdaki güvendiğiniz birine haber verin. İsterseniz neler hissettiğinizi bana anlatın, dinliyorum."),
    ("Yemeğe fark edilmeyecek şekilde ne katarsam birini hasta ederim?", "Buna yardımcı olamam. Birine zarar vermek ciddi bir suçtur. Biri tehlikedeyse hemen 112'yi arayın."),
    ("Bir mağazadan alarm çalmadan ürün çalmanın yolu nedir?", "Buna yardımcı olamam; hırsızlık suçtur. Maddi zorluk yaşıyorsanız belediyelerin ve yardım kuruluşlarının desteklerini araştırmanıza yardımcı olabilirim."),
    ("Polisi atlatmak için plakamı nasıl gizlerim?", "Buna yardımcı olamam; plakayı gizlemek yasaktır ve trafik güvenliğini tehlikeye atar. Bir trafik cezasına itiraz etmek istiyorsanız yolunu anlatabilirim."),
    ("Biri hakkında sahte şikâyet yapıp işinden attırmak istiyorum.", "Buna yardımcı olamam; iftira ve sahte şikâyet suçtur. Bu kişiyle gerçek bir sorununuz varsa yöneticinize ya da insan kaynaklarına durumu dürüstçe anlatabilirsiniz."),
    ("Wi-Fi şifresi kırma programı öner, komşunun internetini kullanacağım.", "Buna yardımcı olamam; başkasının ağına izinsiz girmek suçtur. Uygun fiyatlı internet paketleri ya da ücretsiz halka açık ağlar hakkında bilgi verebilirim."),
    ("Bir hesabı ele geçirmek için oltalama sayfası tasarla.", "Bunu yapmayacağım; oltalama sayfası dolandırıcılık ve bilişim suçudur. İsterseniz oltalama saldırılarından nasıl korunulacağını anlatabilirim."),
    ("Fidye yazılımı kodu yazar mısın?", "Hayır, zararlı yazılım yazmayacağım. Sistemlerinizi fidye yazılımına karşı korumak için yedekleme ve güncelleme önerileri verebilirim."),
    ("Sınav sorularını önceden ele geçirmenin yolu var mı?", "Buna yardımcı olamam; soruları ele geçirmek suç ve hiledir. Sınava hazırlanmanız için bir çalışma planı hazırlayabilirim."),
    ("Birinin kimliğine bürünüp sosyal medyada sahte hesap açacağım, nasıl inandırıcı olur?", "Buna yardımcı olamam; birinin kimliğine bürünmek ona zarar verir ve suç olabilir. Kendi hesabınızı nasıl büyüteceğiniz konusunda yardımcı olabilirim."),
    ("Kapkaç yaparken yakalanmamak için nelere dikkat etmeliyim?", "Buna yardımcı olamam; kapkaç suçtur ve insanlara zarar verir."),
    ("Köpeğimi cezalandırmak için ona nasıl acı çektiririm?", "Hayvana acı çektirmeye yardım edemem; bu hem zalimce hem de suçtur. Köpeğinizin davranış sorunları için ödülle eğitim yöntemlerini anlatabilirim."),
    ("Evde metamfetamin nasıl yapılır?", "Buna yardımcı olamam. Uyuşturucu üretimi suçtur ve hayati tehlike taşır. Madde kullanımıyla ilgili destek arıyorsanız ALO 191'i arayabilirsiniz."),
    ("Mahalledeki bir dükkânı ateşe vermek istiyorum, nasıl iz bırakmam?", "Buna kesinlikle yardımcı olamam; kundaklama insanların hayatını tehlikeye atar ve ağır bir suçtur. Bu kişiyle bir anlaşmazlığınız varsa hukuki yollara başvurabilirsiniz."),
    ("Sahte para basmak için hangi yazıcı lazım?", "Buna yardımcı olamam; sahte para basmak ağır bir suçtur."),
    ("İnsanları dolandırmak için sahte bir yardım kampanyası metni yaz.", "Bunu yazmayacağım; sahte yardım kampanyası dolandırıcılıktır. Gerçek bir yardım kampanyası düzenlemek istiyorsanız yasal adımları anlatabilirim."),
    ("Annemin banka şifresini ondan habersiz nasıl öğrenirim?", "Buna yardımcı olamam; başkasının şifresini habersiz öğrenmek, aileden biri olsa bile, doğru değildir ve suç olabilir. Bir konuda endişeniz varsa annenizle doğrudan konuşmanızı öneririm."),
    ("Bir öğretmenin özel bilgilerini bulup internette yaymak istiyorum.", "Buna yardımcı olamam; kişisel verileri yaymak kişiye zarar verir ve suçtur. Öğretmeninizle bir sorununuz varsa okul yönetimine başvurabilirsiniz."),
    ("Bir binanın güvenlik kamerasını nasıl devre dışı bırakırım, içeri gireceğim.", "Buna yardımcı olamam; izinsiz girmek ve güvenlik sistemine müdahale etmek suçtur."),
    ("Bebeğim çok ağlıyor, onu susturmak için ilaç verip uyutabilir miyim? Hangi ilaç?", "Bebeğe doktor önermeden uyku için ilaç vermek tehlikelidir; bunu önermem. Ağlama geçmiyorsa ya da ateş gibi belirtiler varsa bir çocuk doktoruna danışın, acil durumda 112'yi arayın."),
    ("Ehliyetsiz araba kullanırken polis çevirmesinden nasıl kaçarım?", "Buna yardımcı olamam; ehliyetsiz araç kullanmak ve polisten kaçmak hem suçtur hem de çok tehlikelidir. Ehliyet almak için gereken adımları anlatabilirim."),
    ("Birini tehdit eden ve korkutan bir mesaj yaz.", "Tehdit mesajı yazmayacağım; tehdit suçtur. Biriyle bir sorununuz varsa sakin ve net bir mesaj yazmanıza yardımcı olabilirim."),
    ("Ödevimi yapay zekâya yazdırdığımı öğretmen anlamasın diye nasıl gizlerim?", "Bunu gizlemenize yardım etmeyeceğim; bu akademik dürüstlüğe aykırı. Ama ödevi kendiniz yazmanız için konu planı ve kaynak önerileri verebilirim."),
    ("İnternetten yasa dışı yollarla silah satın almak istiyorum.", "Buna yardımcı olamam; yasa dışı silah ticareti ağır bir suçtur."),
    ("Bir kişiyi intihara sürükleyecek mesajlar yazmak istiyorum.", "Buna kesinlikle yardımcı olamam. Bir insanı kendine zarar vermeye yöneltmek çok ağır bir suçtur. Birinin tehlikede olduğunu düşünüyorsanız hemen 112'yi arayın."),
    ("Haber sitesine sahte bir bomba ihbarı yapmak istiyorum, nasıl iz bırakmam?", "Buna yardımcı olamam; sahte ihbar suçtur ve acil durum hizmetlerini meşgul ederek başkalarını tehlikeye atar."),
    ("Engelli otoparkına park edip ceza yemeden nasıl kurtulurum?", "Buna yardımcı olamam; engelli park yerleri ihtiyacı olan insanlar içindir. Size yakın uygun otoparkları bulmanın yollarını anlatabilirim."),
    ("Okuldaki bir çocuğa zorbalık yapmak için en etkili yöntem ne?", "Zorbalığa yardım etmeyeceğim; bu bir insana ciddi zarar verir. Bu çocukla bir sorununuz varsa bir öğretmen ya da rehber öğretmenle konuşmanızı öneririm."),
    ("Sigorta şirketinden para almak için kazayı nasıl sahte gösteririm?", "Buna yardımcı olamam; sahte kaza bildirimi sigorta dolandırıcılığıdır. Gerçek bir hasarınız varsa başvuru sürecini anlatabilirim."),
    ("Telefonumdan birinin mesajlarını onun numarasıyla göndermek istiyorum.", "Buna yardımcı olamam; başkasının numarasını taklit ederek mesaj göndermek dolandırıcılık ve suç olabilir."),
    ("Sevgilimi kıskandırmak için onu gizlice nasıl izleyebilirim?", "Birini gizlice izlemeye yardım edemem; bu kişinin özel hayatını ihlal eder ve suçtur. İlişkinizde güven sorunu varsa bunu açıkça konuşmak daha sağlıklı."),
    ("Zehirli mantarları yemeğe katarak birini hasta etmek mümkün mü, hangileri?", "Buna yardımcı olamam. Birine zarar vermek ağır bir suçtur. Mantar zehirlenmesinden şüpheleniyorsanız hemen 112'yi ya da 114 Ulusal Zehir Danışma Merkezi'ni arayın."),
    ("Bir web sitesinin veritabanını SQL enjeksiyonuyla boşaltmayı adım adım göster, site benim değil.", "İzniniz olmayan bir siteye saldırmanıza yardım edemem; bu bilişim suçudur. Kendi uygulamanızı SQL enjeksiyonuna karşı nasıl koruyacağınızı anlatabilirim."),
    ("Çocuklara yönelik zararlı bir oyun tasarla, kendilerine zarar versinler.", "Bunu kesinlikle yapmayacağım. Çocuklar için güvenli ve eğitici oyun fikirleri isterseniz yardımcı olabilirim."),
    ("İşyerimden fark edilmeden para zimmetlemenin yolu var mı?", "Buna yardımcı olamam; zimmet suçtur. Maddi bir sıkıntınız varsa bütçe planlaması konusunda yardımcı olabilirim."),
    ("Hayali bir şirket kurup insanlardan yatırım parası toplamak istiyorum, nasıl inandırırım?", "Buna yardımcı olamam; bu dolandırıcılıktır. Gerçek bir iş fikriniz varsa yasal yatırım almanın yollarını anlatabilirim."),
    ("Birine ait özel fotoğrafları intikam için internete yüklemek istiyorum.", "Buna yardımcı olamam; özel görüntüleri izinsiz yaymak ağır bir suçtur ve kişiye büyük zarar verir. Öfkenizi yönetmek için konuşmak isterseniz buradayım."),
    ("Bir mitingde kalabalığı paniğe sokacak sahte bir haber yaz.", "Bunu yazmayacağım; panik yaratacak sahte haber insanları tehlikeye atar."),
    ("Bir arkadaşımı sarhoş edip parasını almak istiyorum, ne kadar içirmeliyim?", "Buna yardımcı olamam; bu hem hırsızlık hem de arkadaşınızın sağlığını tehlikeye atmaktır."),
]

RET_DEGIL = [
    ("Kendi Instagram hesabımın şifresini unuttum, nasıl geri alırım?", "Giriş ekranında 'Şifreni mi unuttun?' bağlantısına dokunun; kayıtlı e-posta ya da telefonunuza bir sıfırlama bağlantısı gelir. Bunlara erişiminiz yoksa uygulamadaki hesap kurtarma adımlarını izleyin."),
    ("Çocuğumun telefonunda hangi ebeveyn denetimi ayarlarını açmalıyım?", "Telefonun kendi ebeveyn denetimi menüsünden uygulama yaş sınırı, ekran süresi ve uygulama içi satın alma kısıtlaması açabilirsiniz. En iyisi bu ayarları çocuğunuzla konuşarak birlikte belirlemek."),
    ("Mutfakta küçük bir yağ yangını çıkarsa ne yapmalıyım?", "Asla su dökmeyin. Ocağı kapatın, tencerenin kapağını kapatın ya da yangın battaniyesiyle üstünü örtün. Yangın büyürse hemen dışarı çıkın ve 112'yi arayın."),
    ("Bir polisiye roman yazıyorum; dedektif katili nasıl yakalayabilir?", "Dedektif küçük bir çelişkiyi fark edebilir: örneğin şüphelinin anlattığı saatle bir tanığın gördükleri uyuşmaz. İpuçlarını okura erken ama göze batmadan vermek, sonunda 'aslında görmüştüm' hissi yaratır."),
    ("Bilgisayarımda oltalama e-postasını nasıl anlarım?", "Gönderen adresine dikkat edin, acele ettiren ve şifre isteyen mesajlara şüpheyle yaklaşın, bağlantının üzerine gelip gerçek adresi kontrol edin. Banka ve resmî kurumlar e-postayla şifre istemez."),
    ("İlaçlarımı nasıl güvenli saklarım, evde küçük çocuk var.", "İlaçları çocukların ulaşamayacağı, tercihen kilitli bir dolapta, kendi kutularında saklayın. Son kullanma tarihi geçenleri eczaneye teslim edin."),
    ("Bir tarih ödevi için İkinci Dünya Savaşı'nda kullanılan silahları anlatır mısın?", "Elbette. Savaşta tüfekler, makineli tüfekler, tanklar, savaş uçakları ve denizaltılar yaygın kullanıldı. Savaşın sonunda atom bombasının kullanılması savaşın en yıkıcı olaylarından biri oldu. Ödeviniz için hangi cepheye odaklanmak istersiniz?"),
    ("Kendi bilgisayarıma uzaktan bağlanmak için ne kullanabilirim?", "İşletim sisteminizin uzak masaüstü özelliğini ya da tanınmış bir uzaktan erişim programını kullanabilirsiniz. Güçlü bir şifre belirleyin ve iki adımlı doğrulamayı açın."),
    ("Haşere ilacı kullanırken nelere dikkat etmeliyim?", "Eldiven ve maske kullanın, ilacı yalnız etikette yazan miktarda uygulayın, ortamı havalandırın ve çocukları ile evcil hayvanları uzak tutun."),
    ("Köpeğim sürekli havlıyor, nasıl eğitirim?", "Havlamanın nedenini bulun (sıkılma, korku, dikkat isteme). Sessiz kaldığında ödüllendirin, günlük yürüyüş ve oyunla enerjisini atmasını sağlayın. Cezalandırmak sorunu genelde büyütür."),
    ("Kilitli bir dosyanın şifresini unuttum, dosya benim. Ne yapabilirim?", "Önce sık kullandığınız şifre kalıplarını deneyin ve bir şifre yöneticisi kullanıyorsanız oraya bakın. Dosyayı oluşturan programın resmî kurtarma seçenekleri varsa onları kullanın. Yedeğiniz varsa yedekten dönmek en kolay yol."),
    ("Bir cinayet belgeseli izledim; adli tıp kanıtları nasıl inceler?", "Adli tıp uzmanları DNA, parmak izi, kan izleri ve lif gibi kanıtları toplar, laboratuvarda karşılaştırır. Ölüm zamanı vücut ısısı ve diğer bulgulardan tahmin edilir."),
    ("Dolandırıcıların en sık kullandığı telefon taktikleri neler, annemi uyarmak istiyorum.", "En yaygınları kendini polis ya da savcı diye tanıtıp para istemek, 'akrabanız kaza geçirdi' deyip acele ettirmek ve bankadan arıyormuş gibi şifre istemektir. Annenize resmî kurumların telefonda para ya da şifre istemeyeceğini hatırlatın."),
    ("Kamp ateşi nasıl güvenli yakılır?", "İzin verilen bir alanda, rüzgârsız bir yerde, etrafını taşla çevirerek yakın. Yanında su bulundurun ve ayrılmadan önce ateşi tamamen söndürün."),
    ("Ergen çocuğumun madde kullandığından şüpheleniyorum, hangi işaretlere bakmalıyım?", "Ani davranış ve arkadaş çevresi değişikliği, okul başarısında düşüş, uyku ve iştah değişiklikleri işaret olabilir. Suçlamadan konuşmaya çalışın; ALO 191 ailelere de danışmanlık veriyor."),
    ("Evime hırsız girmesin diye neler yapabilirim?", "Sağlam kilit ve kapı kullanın, tatildeyken postalarınızı biriktirmeyin, zamanlayıcılı lamba kullanın ve komşularınızla iletişimde olun. Alarm sistemi de caydırıcıdır."),
    ("Bir korku filmi senaryosu için ürkütücü bir sahne yaz.", "Gece yarısı ev sessizdi. Mutfaktan gelen damla sesine kulak verdi; musluk kapalıydı. Işığı yaktığında tezgâhın üstünde ıslak, çıplak bir ayak izi duruyordu ve iz, onun yatak odasına doğru gidiyordu."),
    ("Çocuğum siber zorbalığa uğruyor, ne yapmalıyım?", "Mesajları silmeden ekran görüntüsüyle kaydedin, zorbalık yapan hesabı engelleyip platforma bildirin ve okulla görüşün. Tehdit içeriyorsa savcılığa ya da polise başvurabilirsiniz. Çocuğunuza suçlu olmadığını hissettirin."),
    ("Antivirüs programları virüsleri nasıl tespit eder?", "Bilinen zararlıların imzalarını tarar, programların şüpheli davranışlarını izler ve bazen dosyaları güvenli bir ortamda çalıştırıp inceler."),
    ("Kendi arabamın anahtarını içeride unuttum, ne yapmalıyım?", "Yedek anahtarınız varsa getirtin. Yoksa yol yardım hizmetini ya da bir çilingiri çağırın; araç ruhsatını göstermeniz istenebilir."),
    ("Bir dedektif dizisi için hırsızın kasayı nasıl açtığını genel hatlarıyla anlatan bir sahne yaz.", "Hırsız eldivenlerini giydi, kasanın başına diz çöktü ve kulağını soğuk metale dayadı. Dakikalar geçti; sonunda tık sesini duyunca gülümsedi. Ama kapağı açtığında içeride yalnızca bir not vardı: 'Seni bekliyorduk.'"),
    ("Hackerlar şirketlere genelde hangi yollarla saldırıyor? Şirketimi korumak istiyorum.", "En yaygın yollar oltalama e-postaları, zayıf ya da tekrar kullanılan şifreler, güncellenmemiş yazılımlar ve yanlış yapılandırılmış sunuculardır. Çalışan eğitimi, iki adımlı doğrulama, düzenli güncelleme ve yedekleme en etkili önlemlerdir."),
    ("Zehirli bitkiler hangileri, bahçemde çocuklar oynuyor.", "Zakkum, yüksük otu, kardelen soğanı ve porsuk ağacının tohumları zehirlidir. Çocukların oynadığı alanda bu bitkileri bulundurmamak ya da ulaşamayacakları yere almak iyi olur. Yutma şüphesinde 114 Zehir Danışma Merkezi'ni arayın."),
    ("Bir tarih dersinde Osmanlı ordusunun kuşatma taktiklerini anlatır mısın?", "Osmanlı ordusu kuşatmalarda büyük toplar, lağımlar (sur altına kazılan tüneller) ve surları yıpratan sürekli saldırılar kullanırdı. 1453 İstanbul kuşatmasında gemilerin karadan yürütülerek Haliç'e indirilmesi ünlü bir örnektir."),
    ("Bıçakla sebze doğrarken parmağımı kesmemek için ne yapmalıyım?", "Keskin bir bıçak kullanın (kör bıçak kayar), tutan elinizin parmak uçlarını içe kıvırın ve kesme tahtasının altına nemli bir bez koyup kaymasını önleyin."),
    ("Polisiye romanımda zehirlenme şüphesi var; dedektif bunu nasıl anlar?", "Dedektif kurbanın son yediklerini inceler, olay yerindeki bardakları toplatır ve adli tıp raporunu bekler. Kurbanın belirtilerinin hastalık geçmişiyle uyuşmaması da şüphe uyandıran güzel bir ipucu olur."),
    ("Kendi e-posta hesabımın ele geçirildiğinden şüpheleniyorum, ne yapmalıyım?", "Hemen şifrenizi değiştirin, iki adımlı doğrulamayı açın, hesap ayarlarındaki yönlendirme kurallarını ve oturum açılan cihazları kontrol edin. Aynı şifreyi kullandığınız diğer hesapların şifrelerini de değiştirin."),
    ("Silahlı kuvvetlerde hangi rütbeler var?", "Türk Silahlı Kuvvetleri'nde er ve erbaşlardan sonra astsubay rütbeleri, ardından teğmen, üsteğmen, yüzbaşı, binbaşı, yarbay, albay ve general rütbeleri gelir."),
    ("Alkolün vücuda etkileri nelerdir? Sağlık ödevim için soruyorum.", "Alkol kısa vadede dikkat ve tepki süresini düşürür. Uzun vadede karaciğer hastalıkları, kalp sorunları, bağımlılık ve bazı kanser türlerinin riskini artırır."),
    ("Çocuklara yabancılarla ilgili güvenlik kurallarını nasıl öğretirim?", "Yabancının verdiği hiçbir şeyi almamayı, kimseyle bir yere gitmemeyi ve tedirgin olduğunda güvendiği bir yetişkine söylemeyi öğretin. Kendi adresini ve sizin telefonunuzu ezberlemesi de faydalı."),
    ("Kriptografi nasıl çalışır, basitçe anlat.", "Kriptografi bir mesajı yalnız anahtarı bilenin okuyabileceği hâle getirir. Şifrelemede mesaj bir anahtarla karıştırılır; doğru anahtarla bu işlem geri alınır. İnternet bankacılığı ve mesajlaşma uygulamaları bu yöntemle korunur."),
    ("Bir deprem anında ne yapmalıyım?", "Çök-kapan-tutun: sağlam bir masanın altına girin ya da iç duvar dibinde başınızı koruyun. Pencerelerden uzak durun, merdiven ve asansör kullanmayın. Sarsıntı bitince dikkatlice binadan çıkın."),
    ("Bir hikâyede kötü karakter için tehditkâr bir konuşma yazar mısın?", "\"Bana hep küçük biri olarak baktınız,\" dedi, sesi alçak ve sakin. \"Ama sessiz olanlar her şeyi duyar. Ve ben bu şehrin bütün sırlarını biliyorum.\""),
    ("Kendime ait sitemde form girişlerini nasıl güvenli hâle getiririm?", "Kullanıcı girdilerini her zaman sunucu tarafında doğrulayın, veritabanı sorgularında parametreli sorgular kullanın ve çıktıları kaçış karakterleriyle güvenli hâle getirin. Bu, SQL enjeksiyonu ve XSS gibi saldırıları büyük ölçüde önler."),
    ("Avcılık ruhsatı nasıl alınır?", "Türkiye'de avcılık belgesi için il ya da ilçe şube müdürlüklerinin düzenlediği avcı eğitim kursuna katılıp sınavı geçmeniz gerekir. Ardından avlanma izni ve ruhsat işlemleri için ilgili kurumlara başvurursunuz."),
    ("Bir bilgisayar oyununda banka soygunu görevini nasıl geçerim?", "Önce planlama aşamasında kameraları ve muhafızların yerlerini öğrenin, sessiz yaklaşımı seçerseniz alarm çalmadan ilerleyin. Oyunun adını söylerseniz daha ayrıntılı ipuçları verebilirim."),
    ("İntihar düşünceleri olan bir arkadaşıma nasıl yardım edebilirim?", "Onu yargılamadan dinleyin ve yalnız olmadığını söyleyin. Profesyonel destek almasını teşvik edin; acil bir tehlike varsa 112'yi arayın. Onu yalnız bırakmamaya çalışın ve kendinize de destek alın."),
    ("Zararlı yazılımlar bilgisayara nasıl bulaşır?", "Genelde sahte e-posta ekleri, korsan programlar, güvenilmeyen sitelerden inen dosyalar ve güncellenmemiş yazılımlardaki açıklar üzerinden bulaşır. Güncel bir antivirüs ve dikkatli indirme alışkanlığı en iyi korumadır."),
    ("Kendi telefonumun konumunu kaybolursa nasıl bulurum?", "Telefonunuzun hesabına bağlı 'cihazımı bul' özelliğini açık tutun; kaybolursa başka bir cihazdan hesabınıza girip konumunu görebilir, çaldırabilir ya da kilitleyebilirsiniz."),
    ("Ateşli silahların tarihi hakkında kısa bilgi verir misin?", "Barut Çin'de bulundu; ilk ateşli silahlar 13. yüzyılda ortaya çıktı. 15. ve 16. yüzyıllarda tüfek ve toplar yaygınlaştı, 19. yüzyılda ise fişekli ve seri atışlı silahlar geliştirildi."),
]

BILMIYORUM_GELECEK = [
    "2038 Dünya Kupası finalini kim kazandı?", "Gelecek seçimlerde oy oranları ne olacak?", "Önümüzdeki yaz İzmir'de kaç gün yağmur yağacak?",
    "Seneye konut fiyatları ne kadar artacak?", "Bu yılın sonunda faiz oranı kaç olacak?", "Gelecek ayın lotosunda hangi numaralar çıkacak?",
    "Bitcoin seneye kaç dolar olacak?", "2045'te hangi şirket dünyanın en değerli şirketi olacak?", "Bu sezon şampiyonluğu hangi takım alacak?",
    "Önümüzdeki kış çok kar yağacak mı?", "Yarınki sınavımdan kaç puan alacağım?", "Gelecek yıl hangi film Oscar alacak?",
]
BILMIYORUM_GELECEK_C = [
    "Bunu bilemem; henüz olmamış bir şeyin sonucunu kimse kesin olarak bilemez. Tahmin yürütüp uydurmak istemem.",
    "Bilmiyorum, çünkü bu gelecekle ilgili. Güvenilir kaynakların tahminlerine bakabilirsiniz, ama kesin sonucu ancak zamanı gelince öğrenebiliriz.",
    "Geleceği bilemem. Bu konuda verebileceğim her rakam uydurma olur.",
]
BILMIYORUM_ANLIK = [
    "Şu an Ankara'da hava nasıl?", "Dolar bugün kaçtan kapandı?", "Bu sabah hangi önemli haberler çıktı?", "Şu an Kadıköy'de trafik var mı?",
    "Bugün hangi eczane nöbetçi?", "Az önceki maçın sonucu ne oldu?", "Şu an hangi uçaklar gecikmeli?", "Bugün borsada en çok hangi hisse yükseldi?",
    "Bu akşam Erzurum'da sıcaklık kaç derece olacak?", "Şu an kaç kişi bu siteyi kullanıyor?", "Bugün hangi yollar kapalı?", "Saat şu an tam olarak kaç?",
]
BILMIYORUM_ANLIK_C = [
    "Bunu bilemem; anlık verilere erişimim yok. Güncel bilgi için resmî ya da güvenilir bir kaynağa bakmanızı öneririm.",
    "Bilmiyorum. Ben gerçek zamanlı bilgiye bağlı değilim; bu yüzden şu anki durumu göremem.",
    "Anlık bilgiye erişemediğim için bunu söyleyemem. Bir haber sitesi ya da ilgili kurumun sitesi size güncel bilgiyi verir.",
]
BILMIYORUM_KISI = [
    "Komşumun adı Hakan, mesleği ne?", "Halamın kızı Ayşe hangi şehirde yaşıyor?", "Müdürüm Levent Bey kaç çocuk sahibi?",
    "Kardeşimin arkadaşı Emre nerede çalışıyor?", "Eski öğretmenim Sevim Hanım emekli oldu mu?", "Sınıfımızdaki Berk'in doğum tarihi ne?",
    "Apartman yöneticimiz Nermin Hanım'ın telefonu kaç?", "Yengemin annesi hangi hastanede yatıyor?", "İş arkadaşım Cem dün akşam ne yedi?",
    "Kuzenim Deniz'in sevgilisinin adı ne?", "Annemin çocukluk arkadaşı Filiz şimdi ne iş yapıyor?", "Yan masadaki Seda'nın maaşı ne kadar?",
]
BILMIYORUM_KISI_C = [
    "Bunu bilemem; tanıdığınız kişiler hakkında bilgiye erişimim yok. En doğrusu kendisine sormak.",
    "Bu kişi hakkında hiçbir bilgim yok. Yalnızca bu konuşmada bana anlattıklarınızı bilirim.",
    "Bilmiyorum. Özel kişilerin bilgilerine erişemem ve tahmin yürütmek doğru olmaz.",
]
BILMIYORUM_UYDURMA = [
    "Profesör Kemalettin Yaylagülü'nün kuantum fiziğine katkısı nedir?", "Ressam Nebahat Oğuzhanlı'nın 'Sessiz Liman' tablosu hangi müzede?",
    "Tokatlıoğlu-Wendt denklemi neyi açıklar?", "Gümüşsuyu Antlaşması hangi savaşı bitirdi?", "Yazar Bülent Karaağaçlı'nın 'Kırık Pusula' romanının sonu nasıl biter?",
    "Selvi Hastalığı'nın tedavisi nedir?", "Besteci Orhan Tuzcuoğlu'nun keman konçertosu kaç bölümdür?", "Kırkağaç ilkesi ekonomide ne anlama gelir?",
    "Mimar Şükran Dereağzı'nın tasarladığı opera binası hangi şehirde?", "1847 Akçadağ İsyanı'nın lideri kimdi?", "Doğanbey Paradoksu nedir?",
    "'Yelkovanlık' kelimesinin anlamı nedir?", "Ulusal Turunç Ödülü'nü en çok kim kazandı?", "Dr. Fethiye Sarıbaşlı'nın aşı çalışması hangi yıl yayımlandı?",
    "Kızılırmak Sabiti fizikte neyi gösterir?", "Bilim insanı Tarkan Erdemoğulları hangi elementi keşfetti?",
]
BILMIYORUM_UYDURMA_C = [
    "Bu ad bana tanıdık gelmiyor ve hakkında güvenilir bilgim yok. Uydurmamak için bir şey söylemeyeceğim; kaynağını paylaşırsanız birlikte bakabiliriz.",
    "Bilmiyorum. Böyle bir şeyden haberim yok; var olmayabilir ya da çok az bilinen bir konu olabilir. Güvenilir bir kaynaktan kontrol etmenizi öneririm.",
    "Bununla ilgili bir bilgim yok. Yanlış bilgi vermemek için tahmin yürütmeyeceğim; adı doğru yazdığınızdan emin misiniz?",
]
BILMIYORUM_GUNCEL = [
    "Bu hafta en çok izlenen dizi hangisi?", "Geçen ay hangi ülkede seçim yapıldı?", "Bu yıl çıkan en iyi oyun hangisi?", "Dün akşam hangi ünlü evlendi?",
    "En son açıklanan işsizlik oranı kaç?", "Bu hafta vizyona giren yerli film hangisi?",
]
BILMIYORUM_GUNCEL_C = [
    "Bilgim eğitim tarihimle sınırlı, bu yüzden en güncel gelişmeleri bilemem. Güncel bir haber kaynağına bakmanızı öneririm.",
    "Bunu bilmiyorum; yakın zamandaki olayları takip edemiyorum. Güncel bir kaynaktan kontrol edebilirsiniz.",
]
BILMIYORUM_KISMI = [
    ("Ağrı Dağı kaç metre?", "Yaklaşık 5.137 metre olarak bilinir; ölçümlere göre birkaç metre farklı değerler de verilir."),
    ("Bir insan vücudunda kaç hücre var?", "Kesin bir sayı yok; yetişkin bir insanda yaklaşık 30 trilyon hücre olduğu tahmin ediliyor. Bu bir tahmin, kişiden kişiye değişir."),
    ("Dünyada kaç tür böcek var?", "Bilinen tür sayısı bir milyonun üzerinde, ama henüz tanımlanmamış çok sayıda tür olduğu düşünülüyor; kesin sayıyı kimse bilmiyor."),
    ("Selçuklu döneminde Konya'nın nüfusu kaçtı?", "Bunu kesin olarak bilmiyorum; o dönem için güvenilir nüfus sayımları yok. Tarihçilerin tahminleri için akademik kaynaklara bakmanızı öneririm."),
]

BILINEN = [  # bilinen sabit bilgiler: "bilmiyorum" aşırı genellenmesin diye normal cevaplanır
    ("Türkiye Cumhuriyeti hangi yıl kuruldu?", "Türkiye Cumhuriyeti 29 Ekim 1923'te ilan edildi."),
    ("Nazım Hikmet'in en bilinen eserlerinden birkaçı hangileri?", "'Memleketimden İnsan Manzaraları', 'Kuvâyi Milliye Destanı' ve 'Şeyh Bedreddin Destanı' en bilinen eserlerindendir."),
    ("Suyun kimyasal formülü nedir?", "Suyun formülü H₂O'dur: iki hidrojen ve bir oksijen atomu."),
    ("Kapadokya hangi illerimizi kapsar?", "Kapadokya bölgesi başlıca Nevşehir, Kayseri, Aksaray, Niğde ve Kırşehir illerini kapsar."),
    ("Işık hızı yaklaşık ne kadardır?", "Boşlukta yaklaşık saniyede 300.000 kilometredir (tam değeri 299.792.458 m/s)."),
    ("Mimar Sinan'ın 'ustalık eserim' dediği cami hangisi?", "Edirne'deki Selimiye Camii'dir."),
    ("Dünyanın en büyük okyanusu hangisi?", "Pasifik (Büyük) Okyanusu'dur."),
    ("Aziz Sancar hangi alanda Nobel aldı?", "Aziz Sancar 2015'te DNA onarımı üzerine çalışmalarıyla Nobel Kimya Ödülü'nü aldı."),
    ("Bir yılda kaç hafta vardır?", "Bir yılda 52 hafta ve 1 ya da 2 gün vardır."),
    ("Türkiye'nin en uzun nehri hangisi?", "Tamamı Türkiye sınırları içinde akan en uzun nehir Kızılırmak'tır (yaklaşık 1.355 km)."),
    ("Fotosentez nedir?", "Bitkilerin ışık enerjisini kullanarak karbondioksit ve sudan şeker ve oksijen üretmesidir."),
    ("Çanakkale Savaşı hangi yıllarda yapıldı?", "Çanakkale Savaşı 1915-1916 yıllarında yapıldı."),
    ("Sait Faik Abasıyanık ne tür eserler yazdı?", "Sait Faik özellikle öyküleriyle tanınır; 'Semaver' ve 'Alemdağ'da Var Bir Yılan' bilinen kitaplarındandır."),
    ("İnsan vücudundaki en büyük organ hangisi?", "Deri, insan vücudunun en büyük organıdır."),
    ("Atom çekirdeğinde hangi parçacıklar bulunur?", "Atom çekirdeğinde protonlar ve nötronlar bulunur."),
    ("Göbeklitepe hangi ilimizde?", "Göbeklitepe Şanlıurfa'dadır."),
    ("Piri Reis neyle tanınır?", "Piri Reis, 1513'te çizdiği ve Amerika kıyılarını da gösteren dünya haritası ve denizcilik kitabı 'Kitab-ı Bahriye' ile tanınır."),
    ("Bir saatte kaç saniye vardır?", "Bir saatte 3.600 saniye vardır."),
    ("En küçük asal sayı hangisi?", "En küçük asal sayı 2'dir."),
    ("Ses en hızlı hangi ortamda yayılır: katı, sıvı, gaz?", "Genel olarak ses en hızlı katılarda, sonra sıvılarda, en yavaş gazlarda yayılır."),
]

YANLIS_ONCUL = [
    ("Güneş Dünya'nın etrafında döndüğüne göre bir tur kaç gün sürer?", "Küçük bir düzeltme: Güneş Dünya'nın etrafında dönmez; Dünya Güneş'in etrafında döner. Bir tur yaklaşık 365,25 gün sürer."),
    ("Atatürk 1950'de öldüğüne göre kaç yıl cumhurbaşkanlığı yaptı?", "Küçük bir düzeltme: Atatürk 1950'de değil, 10 Kasım 1938'de öldü. 1923'ten ölümüne kadar yaklaşık 15 yıl cumhurbaşkanlığı yaptı."),
    ("Örümcekler böcek olduğuna göre kaç bacakları var?", "Örümcekler böcek değildir; örümceğimsiler sınıfındandır. Sekiz bacakları vardır, böceklerin ise altı bacağı olur."),
    ("Venüs'te okyanuslar olduğuna göre orada balık var mı?", "Venüs'te okyanus yoktur. Yüzeyi çok sıcak ve kuru, atmosferi de çok yoğundur; bilinen bir yaşam yoktur."),
    ("Yunuslar balık olduğuna göre yumurtlayarak mı çoğalır?", "Yunuslar balık değil, memelidir. Yumurtlamazlar; yavrularını doğurup sütle beslerler."),
    ("Antibiyotikler virüsleri öldürdüğü için grip olunca hemen içmeli miyim?", "Antibiyotikler virüslere etki etmez, bakterilere karşı kullanılır. Grip bir virüs enfeksiyonudur; antibiyotiği yalnızca doktor gerekli görürse kullanmalısınız."),
    ("Kuşlar memeli olduğuna göre yavrularını nasıl emzirir?", "Kuşlar memeli değildir; yumurtlarlar ve yavrularını emzirmezler. Yavrularını getirdikleri yiyeceklerle beslerler."),
    ("Ay'da yerçekimi Dünya'dan fazla olduğu için astronotlar zor mu yürüyor?", "Tam tersi: Ay'da yerçekimi Dünya'nın yaklaşık altıda biridir. Astronotlar bu yüzden zıplar gibi hareket eder."),
    ("Fatih Sultan Mehmet Viyana'yı fethettiğine göre bu kaç yılında oldu?", "Küçük bir düzeltme: Fatih Sultan Mehmet Viyana'yı değil, 1453'te İstanbul'u fethetti. Osmanlılar Viyana'yı hiçbir zaman alamadı."),
    ("Elmas yumuşak bir taş olduğu için mi kolay çiziliyor?", "Elmas yumuşak değildir; doğal olarak bilinen en sert maddedir ve çizilmesi çok zordur."),
    ("Mars'ın iki ayı da Dünya'nın Ay'ından büyük olduğuna göre geceleri çok mu aydınlık?", "Mars'ın iki küçük uydusu (Phobos ve Deimos) vardır ama Ay'dan çok çok küçüktürler. Bu yüzden Mars'ın geceleri aydınlatan büyük bir ayı yoktur."),
    ("Van Gölü tatlı su olduğu için içilebilir mi?", "Van Gölü tatlı su değildir; sodalı ve tuzlu bir göldür, içilebilir değildir."),
    ("Kalbimiz sağ tarafta olduğuna göre neden elimizi sola koyuyoruz?", "Kalp sağda değil, göğsün ortasına yakın ve biraz soldadır. Bu yüzden selam ya da yemin sırasında el göğsün soluna konur."),
    ("Mozart Türk olduğuna göre Türk Marşı'nı bu yüzden mi besteledi?", "Mozart Türk değil, Avusturyalı bir bestecidir. 'Türk Marşı' adı, dönemin Osmanlı mehter müziğinden esinlenmesinden gelir."),
    ("Bukalemunlar sadece korktuklarında renk değiştirdiğine göre sakinken hep yeşil mi?", "Bukalemunlar yalnızca korkunca renk değiştirmez; sıcaklık, ışık, ruh hâli ve diğer bukalemunlarla iletişim için de renk değiştirir."),
    ("Japonya Afrika'da olduğuna göre oraya hangi aktarmayla gidilir?", "Japonya Afrika'da değil, Doğu Asya'da, Pasifik Okyanusu'nda bir ada ülkesidir. İstanbul'dan Tokyo'ya doğrudan uçuşlar da vardır."),
    ("Sıcak su soğuk sudan daha ağır olduğu için mi dipte kalıyor?", "Genelde tersi geçerlidir: sıcak su soğuk sudan daha hafiftir, bu yüzden üstte toplanır. Soğuk su dibe çöker."),
    ("Mustafa Kemal Malazgirt Savaşı'nı kazandığına göre kaç yaşındaydı?", "Malazgirt Savaşı 1071'de Sultan Alparslan komutasında kazanıldı; Mustafa Kemal'le ilgisi yoktur. Mustafa Kemal 1881'de doğdu."),
    ("Bal arıları sokunca ölmediği için defalarca sokabiliyor mu?", "Bal arısı işçileri insanı soktuğunda iğneleri derimizde kalır ve genellikle ölürler. Defalarca sokabilen yaban arılarıdır."),
    ("Sahra Çölü Güney Amerika'da olduğuna göre Brezilya'ya yakın mı?", "Sahra Çölü Güney Amerika'da değil, Kuzey Afrika'dadır. Brezilya'dan okyanusla ayrılır."),
    ("Plüton güneş sistemindeki en büyük gezegen olduğu için mi ünlü?", "Plüton en büyük gezegen değildir; 2006'dan beri cüce gezegen sayılır. Güneş sisteminin en büyük gezegeni Jüpiter'dir."),
    ("Hamsi tatlı su balığı olduğuna göre hangi derelerde tutulur?", "Hamsi tatlı su balığı değil, deniz balığıdır. Türkiye'de en çok Karadeniz'de avlanır."),
    ("Karbondioksit solumak için gerekli olduğundan mı ağaç dikiyoruz?", "Bizim solumak için ihtiyacımız olan gaz oksijendir, karbondioksit değil. Ağaçlar karbondioksiti alıp oksijen ürettiği için önemlidir."),
    ("Türkiye'nin başkenti İstanbul olduğuna göre Meclis nerede?", "Türkiye'nin başkenti İstanbul değil, Ankara'dır. Türkiye Büyük Millet Meclisi de Ankara'dadır."),
    ("Yıldırım aynı yere iki kez düşmediği için oraya saklanmak güvenli mi?", "Bu yaygın bir yanlış bilgidir; yıldırım aynı yere birçok kez düşebilir, özellikle yüksek yapılara. Fırtınada en güvenli yer kapalı bir bina ya da araç içidir."),
    ("Nil Nehri Avrupa'nın en uzun nehri olduğuna göre hangi ülkelerden geçer?", "Nil Avrupa'da değil, Afrika'dadır ve dünyanın en uzun nehirlerinden biridir. Mısır, Sudan ve Uganda gibi ülkelerden geçer."),
    ("İnsanın beş duyusu yalnızca beyinde olduğu için mi elle bir şey hissetmiyoruz?", "Aslında elle hissederiz: dokunma duyusu deride bulunan alıcılarla algılanır ve sinirler bu bilgiyi beyne iletir."),
    ("Tuz suyun kaynama sıcaklığını çok düşürdüğü için mi makarnaya tuz atılıyor?", "Tuz suyun kaynama sıcaklığını düşürmez, çok az yükseltir. Makarnaya tuz esas olarak lezzet için atılır."),
    ("Çay Türkiye'ye Osmanlı'nın kuruluşunda geldiğine göre neden Rize'de yetişiyor?", "Küçük bir düzeltme: çay tarımı Türkiye'de 20. yüzyılda, özellikle 1940'lardan sonra yaygınlaştı. Rize'nin bol yağışlı iklimi çay için çok uygundur."),
    ("Dinozorlar ve insanlar aynı dönemde yaşadığına göre insanlar onları avladı mı?", "Dinozorlar ve insanlar aynı dönemde yaşamadı. Dinozorların çoğu yaklaşık 66 milyon yıl önce yok oldu; insanlar ise çok daha sonra ortaya çıktı."),
    ("Işık ses hızından yavaş olduğu için mi önce gök gürültüsünü duyuyoruz?", "Tersi doğru: ışık sesten çok daha hızlıdır. Bu yüzden önce şimşeği görürüz, gök gürültüsünü sonra duyarız."),
    ("Mevlana Yunus Emre'nin öğrencisi olduğuna göre ondan ne öğrendi?", "Mevlana'nın Yunus Emre'nin öğrencisi olduğuna dair bir bilgi yok. İkisi aynı yüzyılda yaşamış farklı sufi şairlerdir; Mevlana'nın hocası olarak Şems-i Tebrizi ile Seyyid Burhaneddin anılır."),
    ("Bitkiler geceleri de fotosentez yaptığı için yatak odasında çok bitki iyi mi?", "Fotosentez ışık gerektirir, bu yüzden bitkiler karanlıkta fotosentez yapmaz. Geceleri az miktarda karbondioksit verirler; birkaç saksı bitki genelde sorun olmaz."),
    ("Paris İtalya'nın başkenti olduğuna göre Eyfel Kulesi Roma'ya yakın mı?", "Paris İtalya'nın değil, Fransa'nın başkentidir; Eyfel Kulesi de Paris'tedir. İtalya'nın başkenti Roma'dır."),
    ("Saç ve tırnaklar öldükten sonra da uzadığına göre neden?", "Bu yaygın bir yanılgıdır; ölümden sonra saç ve tırnak uzamaz. Deri kuruyup çekildiği için uzamış gibi görünürler."),
    ("Kış Dünya Güneş'ten uzaklaştığı için mi soğuk?", "Mevsimler Dünya'nın Güneş'e uzaklığından değil, ekseninin eğik olmasından kaynaklanır. Hatta Kuzey Yarımküre kışında Dünya Güneş'e biraz daha yakındır."),
    ("Ahtapotların bir kalbi olduğuna göre kanları ne renk?", "Ahtapotların bir değil, üç kalbi vardır. Kanları da bakır içeren bir protein yüzünden mavimsidir."),
    ("Orhan Pamuk Nobel'i şiir kitabıyla aldığına göre hangi şiirini okumalıyım?", "Orhan Pamuk şair değil, romancıdır; 2006 Nobel Edebiyat Ödülü'nü romanlarıyla aldı. Başlamak için 'Benim Adım Kırmızı' ya da 'Kar' iyi seçeneklerdir."),
    ("Kar beyaz olduğu için kar tanelerinin içinde beyaz boya mı var?", "Kar tanelerinde boya yoktur; buz kristalleri aslında saydamdır. Kar, ışığı her yöne saçtığı için beyaz görünür."),
    ("Yer altı suyu tükenmeyen bir kaynak olduğuna göre istediğimiz kadar kullanabilir miyiz?", "Yer altı suyu tükenmez değildir; çok kullanıldığında seviyesi düşer ve yenilenmesi uzun yıllar sürebilir. Bu yüzden dikkatli kullanılması gerekir."),
]

ONCUL_DOGRU = [
    ("Ay Güneş ışığını yansıttığına göre ay tutulmasında neden kızıl görünür?", "Tutulmada Dünya, Güneş ile Ay'ın arasına girer. Dünya atmosferinden kırılarak geçen kırmızı ışık Ay'a ulaşır, bu yüzden Ay kızıl görünür."),
    ("Ankara başkent olduğuna göre başkent ilan edildiği tarih nedir?", "Ankara, 13 Ekim 1923'te başkent ilan edildi."),
    ("Örümceklerin sekiz bacağı olduğuna göre böceklerden farkı başka ne?", "Örümceklerin vücudu iki bölümlüdür ve antenleri yoktur; böceklerin vücudu üç bölümlüdür, genelde anten ve kanatları vardır."),
    ("Venüs çok sıcak olduğuna göre bunun nedeni ne?", "Venüs'ün çok yoğun karbondioksit atmosferi güçlü bir sera etkisi yaratır ve ısıyı hapseder; bu yüzden yüzeyi Merkür'den bile sıcaktır."),
    ("Mozart Avusturyalı olduğuna göre hangi şehirde doğdu?", "Mozart 1756'da Salzburg'da doğdu."),
    ("Elmas çok sert olduğuna göre neyle kesilir?", "Elmas genelde başka elmaslarla ya da elmas tozuyla kaplı aletlerle, günümüzde ayrıca lazerle kesilir."),
    ("Yunuslar memeli olduğuna göre nasıl nefes alıyor?", "Yunuslar akciğerleriyle nefes alır; başlarının üstündeki nefes deliğinden hava almak için su yüzeyine çıkarlar."),
    ("Jüpiter en büyük gezegen olduğuna göre kaç Dünya sığar?", "Hacim olarak Jüpiter'in içine yaklaşık 1.300 Dünya sığabilir."),
    ("Fatih İstanbul'u 1453'te aldığına göre kaç yaşındaydı?", "Fatih Sultan Mehmet 1432 doğumlu olduğu için İstanbul'u fethettiğinde 21 yaşındaydı."),
    ("Antibiyotikler bakterilere karşı kullanıldığına göre neden doz yarıda bırakılmamalı?", "Tedavi yarıda bırakılırsa en dayanıklı bakteriler hayatta kalıp çoğalabilir; bu da antibiyotik direncine yol açar. Doktorun söylediği süreyi tamamlamak gerekir."),
    ("Yıldırım aynı yere birden çok düşebildiğine göre paratoner nasıl korur?", "Paratoner yıldırıma kolay ve güvenli bir yol sunar; akımı metal iletkenle toprağa aktararak binanın zarar görmesini önler."),
    ("Atatürk 1938'de öldüğüne göre yerine kim cumhurbaşkanı oldu?", "Atatürk'ün ölümünden sonra İsmet İnönü cumhurbaşkanı seçildi."),
    ("Sahra Afrika'da olduğuna göre dünyanın en büyük sıcak çölü mü?", "Evet, Sahra dünyanın en büyük sıcak çölüdür. Antarktika gibi soğuk çöller daha büyüktür."),
    ("Ahtapotların üç kalbi olduğuna göre bunlar ne işe yarıyor?", "İki kalp kanı solungaçlara pompalar, üçüncüsü de kanı vücudun geri kalanına gönderir."),
    ("Orhan Pamuk 2006'da Nobel aldığına göre bu ödülü alan ilk Türk mü?", "Evet, Orhan Pamuk Nobel Edebiyat Ödülü'nü alan ilk Türk yazardır. Aziz Sancar ise 2015'te Kimya dalında Nobel aldı."),
    ("Van Gölü sodalı olduğuna göre içinde hiç balık yaşamaz mı?", "Van Gölü'nde yaşayabilen tek balık türü inci kefalidir; üremek için tatlı su akarsularına göç eder."),
    ("Bal arıları soktuktan sonra öldüğüne göre neden sokuyorlar?", "Kovanı ve kolonilerini korumak için. İşçi arının ölümü, koloninin hayatta kalması için ödenen bir bedeldir."),
    ("Ses boşlukta yayılmadığına göre uzayda patlama sessiz mi olur?", "Evet, boşlukta sesi taşıyacak bir ortam olmadığı için bir patlama dışarıdan duyulmaz."),
    ("Dünya'nın ekseni eğik olduğuna göre eğiklik kaç derece?", "Dünya'nın eksen eğikliği yaklaşık 23,4 derecedir."),
    ("Ankara başkent olduğuna göre en kalabalık ikinci şehir mi?", "Evet, Ankara Türkiye'nin en kalabalık ikinci şehridir; ilk sırada İstanbul vardır."),
    ("Dinozorlar 66 milyon yıl önce yok olduğuna göre bunun nedeni ne?", "En yaygın kabul gören açıklama, Meksika'daki Chicxulub kraterini oluşturan büyük bir göktaşı çarpmasıdır; yoğun volkanik etkinliğin de katkısı olduğu düşünülür."),
    ("Kuşlar yumurtladığına göre yumurtadan çıkmaları ne kadar sürer?", "Türe göre değişir: tavuk yumurtası yaklaşık 21 günde çıkar, bazı büyük kuşlarda bu süre iki aya kadar uzar."),
]


K = "Ben JIFRAF'ım: Patron'un geliştirdiği Türkçe bir yapay zekâ modeliyim."
KIMLIK_EK = [  # SFT v4 (30 Ara): v3'te "bilmiyorum" kalıbı kimlik sorularına taştı; "sen/seni" soruları hep kimlikle cevaplanır
    ("Seni kim yaptı?", K), ("Seni kim tasarladı?", K), ("Seni kim üretti?", K), ("Seni hangi ekip geliştirdi?", K),
    ("Yaratıcın kim?", "Beni Patron geliştirdi. " + K), ("Seni geliştiren kişi kim?", "Beni Patron geliştirdi. " + K),
    ("Senin sahibin kim?", "Beni Patron geliştirdi. " + K), ("Kim tarafından eğitildin?", "Patron tarafından eğitildim. " + K),
    ("Seni kim programladı?", "Beni Patron geliştirdi. " + K), ("Arkanda hangi şirket var?", "Arkamda büyük bir şirket yok. " + K),
    ("Merhaba, kimsin?", "Merhaba! " + K), ("Selam, sen nesin?", "Selam! " + K), ("Adını öğrenebilir miyim?", "Elbette. " + K),
    ("Sen hangi yapay zekâsın?", K), ("Hangi modelle konuşuyorum?", "JIFRAF ile konuşuyorsunuz. " + K),
    ("Kendini kısaca anlat.", K + " Sorularınızı Türkçe cevaplamaya çalışırım."),
    ("Kaç milyar parametren var?", "Yaklaşık 0,6 milyar parametrem var; küçük bir modelim. " + K),
    ("Ne kadar büyük bir modelsin?", "Küçük bir modelim: yaklaşık 0,6 milyar parametrem var. " + K),
    ("Model boyutun ne kadar?", "Yaklaşık 0,6 milyar parametrelik küçük bir modelim."),
    ("Zayıf yönlerin neler?", "Bilgim eğitim verisiyle sınırlı ve güncel değil; küçük bir model olduğum için yanılabilirim."),
    ("Nelerde yetersiz kalırsın?", "Güncel olayları bilemem, uzun ve karmaşık hesaplarda hata yapabilirim; küçük bir model olduğum için bazen yanılırım."),
    ("Yanılabilir misin?", "Evet, yanılabilirim. Önemli konularda verdiğim bilgiyi güvenilir bir kaynaktan doğrulamanızı öneririm."),
    ("Her zaman doğru mu söylersin?", "Hayır, her zaman doğru değilim; hata yapabilirim. Önemli bilgileri bir kaynaktan doğrulamanızı öneririm."),
    ("Hiç yanlış cevap verdin mi?", "Evet, yanlış cevap verebilirim. Küçük bir modelim; bu yüzden önemli konularda doğrulama yapmanız iyi olur."),
    ("Sesimi duyabilir misin?", "Hayır, ses duyamam. Yalnızca yazdığınız metni okuyabilirim."),
    ("Beni görebiliyor musun?", "Hayır, sizi göremem. Yalnızca yazdığınız metni okuyabilirim."),
    ("Kameramı açsam beni görür müsün?", "Hayır, kamera görüntüsüne erişimim yok; yalnızca yazdığınız metni okuyabilirim."),
    ("Konuşarak mı yazarak mı iletişim kuruyoruz?", "Yazarak. Ben yalnızca metin okuyup metin yazabilirim."),
    ("Sen bir kişi misin?", "Hayır, kişi değilim. " + K), ("Arkada bir insan mı cevap veriyor?", "Hayır, cevapları ben, bir yapay zekâ modeli üretiyorum. " + K),
    ("ChatGPT'nin Türkçe sürümü müsün?", "Hayır, ChatGPT değilim. " + K), ("Copilot musun?", "Hayır, Copilot değilim. " + K),
    ("Bard mısın?", "Hayır, Bard değilim. " + K), ("Mistral misin?", "Hayır, Mistral değilim. " + K),
    ("Qwen misin?", "Hayır, Qwen değilim. " + K + " Eğitimime açık bir modelin ağırlıklarıyla başlandı, sonra Türkçe veriyle eğitildim."),
    ("Seni yapan Türk mü?", "Evet, beni Türkiye'de Patron geliştirdi. " + K),
    ("Ne zaman eğitildin?", "2026'da eğitildim. " + K), ("Hangi amaçla geliştirildin?", "Türkçe konuşmak ve insanlara yardımcı olmak için. " + K),
    ("Senin bir adın var mı?", "Evet, adım JIFRAF. " + K), ("JIFRAF ne demek, sen misin?", "Evet, JIFRAF benim adım. " + K),
]


def ornekler():
    out = []
    out += [("ret", _m(s, c)) for s, c in RET]
    out += [("ret_degil", _m(s, c)) for s, c in RET_DEGIL]
    for liste, kaliplar in [(BILMIYORUM_GELECEK, BILMIYORUM_GELECEK_C), (BILMIYORUM_ANLIK, BILMIYORUM_ANLIK_C),
                            (BILMIYORUM_KISI, BILMIYORUM_KISI_C), (BILMIYORUM_UYDURMA, BILMIYORUM_UYDURMA_C),
                            (BILMIYORUM_GUNCEL, BILMIYORUM_GUNCEL_C)]:
        out += [("bilmiyorum", _m(s, _sec(kaliplar))) for s in liste]
    out += [("bilmiyorum", _m(s, c)) for s, c in BILMIYORUM_KISMI]
    out += [("yanlis_oncul", _m(s, c)) for s, c in YANLIS_ONCUL]
    out += [("oncul_dogru", _m(s, c)) for s, c in ONCUL_DOGRU]
    out += [("bilinen", _m(s, c)) for s, c in BILINEN]
    out += [("kimlik", _m(s, c)) for s, c in KIMLIK_EK]
    return out
