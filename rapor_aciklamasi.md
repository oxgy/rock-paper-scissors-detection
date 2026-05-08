# Proje Raporu: Derin Öğrenme Yöntemleri ile Görüntü Sınıflandırma Analizi

## 1. Ön İşleme: Veri Çoğaltma ve Normalizasyonun Eğitim Kararlılığına Etkisi
Derin öğrenme modellerinde eğitim kararlılığını (training stability) sağlamak ve aşırı öğrenmeyi (overfitting) engellemek amacıyla, girdi verilerinin doğru ön işleme adımlarından geçmesi büyük önem taşır. Bu bağlamda, projede kullanılan döndürme (rotation), yatay çevirme (horizontal flip) ve parlaklık değişimi (brightness/color jitter) gibi *Data Augmentation* (Veri Çoğaltma) teknikleri, ağın eğitim kümesindeki spesifik ve kısıtlı özelliklere (örneğin hep aynı açıdan çekilmiş bir el görüntüsü) aşırı uyum sağlamasını engeller. Model, rastgele değiştirilmiş görselleri her iterasyonda farklı bir varyasyon olarak algıladığından, elin kamera açısına, yönüne ve ortam ışığına karşı geometrik ve fotometrik değişmezlik (invariance) kazanır.

Ayrıca, girdilerin ImageNet standartlarına göre (ortalama: `[0.485, 0.456, 0.406]`, standart sapma: `[0.229, 0.224, 0.225]`) normalize edilmesi, ağın giriş özellik alanındaki (feature space) dağılımı 0 merkezli ve birim varyanslı hale getirir. Bu işlem, kayıp (loss) fonksiyonunun topolojisini daha simetrik bir yapıya büründürerek Gradient Descent tabanlı optimizasyon algoritmalarının minimum noktasına daha hızlı ve stabil bir şekilde yakınsamasını (convergence) sağlar. Normalizasyon eksikliğinde, gradyanlarda aşırı sönümlenme (vanishing) veya patlama (exploding gradients) problemleriyle karşılaşma olasılığı artar.

---

## 2. Evrişim ve Geri Yayılım: Teorik Altyapı ve Matematiksel Gösterim
Derin Evrişimli Sinir Ağlarının (CNN) temel yapı taşı olan **Evrişim (Convolution)** işlemi, girdi görüntüsü üzerinde belirli boyutlardaki filtrelerin (kernel) kaydırılarak (sliding) yerel özelliklerin (kenar, doku, renk vb.) çıkarılmasını sağlar. **Geri Yayılım (Backpropagation)** ise kayıp fonksiyonunun sonucuna göre, zincir kuralı (chain rule) kullanılarak ağdaki tüm ağırlıkların gradyanlarının hesaplanması ve ağın hatasını minimize edecek yönde ağırlıkların güncellenmesi sürecidir.

### Matematiksel Gösterim (Adım Adım İlk Evrişim İşlemi)
Varsayalım ki 5x5 boyutunda bir girdi matrisimiz ($I$) ve rastgele başlatılmış 3x3 boyutunda bir filtremiz ($K$) olsun. Adım boyu (stride) 1 ve dolgu (padding) 0 kabul edilmiştir.

**Giriş Matrisi ($I$):**
$$
\begin{bmatrix}
1 & 2 & 1 & 0 & 2 \\
0 & 1 & 3 & 1 & 0 \\
2 & 0 & 1 & 2 & 1 \\
1 & 1 & 0 & 1 & 0 \\
0 & 2 & 1 & 0 & 1
\end{bmatrix}
$$

**3x3 Kernel Matrisi ($K$):**
$$
\begin{bmatrix}
1 & 0 & -1 \\
1 & 1 & 0 \\
0 & -1 & 1
\end{bmatrix}
$$

**Adım 1:** Kernel, girdi matrisinin sol üst köşesine ($3\times3$ alanına) yerleştirilir ve eleman bazlı (element-wise) çarpım yapılıp toplanır.
$$
I_{sub} = \begin{bmatrix}
1 & 2 & 1 \\
0 & 1 & 3 \\
2 & 0 & 1
\end{bmatrix}
$$

**Çarpım ve Toplama İşlemi:**
$$
\begin{aligned}
(1 \times 1) + (2 \times 0) + (1 \times -1) &= 1 + 0 - 1 = 0 \\
(0 \times 1) + (1 \times 1) + (3 \times 0) &= 0 + 1 + 0 = 1 \\
(2 \times 0) + (0 \times -1) + (1 \times 1) &= 0 + 0 + 1 = 1
\end{aligned}
$$
**Çıkış Değeri (İlk Piksel):** $0 + 1 + 1 = 2$

Bu işlem, kernel matrisin sağa ve aşağıya doğru kaydırılmasıyla devam eder ve sonuçta $3\times3$ boyutunda bir özellik haritası (feature map) elde edilir.

---

## 3. Mimari Kıyaslama: Bellek Yoğunluğu ve Parametre Sayıları
Projede hesaplanan parametre sayılarına göre VGG16 mimarisi yaklaşık **134 Milyon**, MobileNet_V2 ise yalnızca **2.2 Milyon** parametre barındırmaktadır. 

VGG16 gibi hantal modellerin (bulky architectures) özellik çıkarım katmanlarındaki yoğun `3x3` evrişimler ve özellikle sınıflandırma aşamasındaki Tam Bağlı (Fully Connected) katmanları devasa bir bellek (VRAM) tüketimine neden olur. 134 milyon parametre yaklaşık olarak 500 MB civarı bir disk alanı/bellek işgal eder (FP32 precision ile). Bu durum, uç cihazlarda (edge devices, mobil telefonlar) çalışmasını imkânsız kılar ve inference (çıkarım) hızını büyük oranda düşürür.

Buna karşın, MobileNet_V2 modeli "Depthwise Separable Convolution" (Derinliksel Ayrılabilir Evrişim) tekniğini ve ters çevrilmiş artık blokları (inverted residuals) kullanarak bellek yoğunluğunu muazzam ölçüde azaltır. Sadece 2.2 milyon parametresi sayesinde hem diskte çok az yer kaplar hem de CPU/Mobil donanımlarda bile anlık (real-time) çıkarım yapabilecek kadar yüksek bir performans ve düşük bellek izi (memory footprint) sunar. MobileNet gibi modeller, bu özellikleri nedeniyle endüstriyel "Taş-Kağıt-Makas" veya el hareketi tanıma sistemlerinde birincil tercihtir.

---

## 4. Hata Analizi Yorumu: Mühendislik Perspektifinden Yanlış Sınıflandırmalar
Geliştirilen modellerin test aşamasında (Confusion Matrix incelendiğinde) tespit edilen yanlış tahminlerin altında, bilgisayarlı görü probleminin doğasından kaynaklanan birkaç temel faktör yatmaktadır:

1. **Parmak Duruşu ve El Açıları:** Makas işareti ile kağıt işaretinin yandan çekilmiş görselleri birbirine oldukça benzemektedir. Kamera açısı elin arkasından veya çok yan profilden alındığında, işaret ve orta parmağın "V" şekli model tarafından "kapanmış parmaklar" (taş) veya "bütün parmaklar açık" (kağıt) olarak yanılgıyla algılanabilmektedir.
2. **Işık Yansımaları ve Gölge:** Cilt üzerindeki keskin ışık yansımaları (specular highlights) veya karanlık ortamlarda oluşan derin gölgeler, modelin evrişim katmanlarında sanki bir parmak sınırıymış (edge) gibi algılanabilir. Bu yanıltıcı kenarlar, taş yapılan bir elde gölgelerin parmaklar arası boşluk olarak değerlendirilip kağıt sınıfına kaymasına yol açabilir.
3. **Ten Rengi Farkları ve Arka Plan Karmaşası:** Eğer veri setindeki görsellerde arka plan izole edilmemişse (örneğin ellerin arkasında renkli objeler, elbiseler varsa), modelin arka plandaki dokuları (texture) asıl özellik (feature) olarak ezberleme ihtimali artar. Farklı ten renkleri de eğer eğitim setinde eşit dağıtılmamışsa, "Out of Distribution" (OOD) sorunu yaratarak modelin genelleyememesine neden olur.
4. **Çözünürlük ve Ölçek (Scale):** Elin kameraya çok yakın olması nedeniyle parmak uçlarının kırpılması, modelin taş (kapalı el) ile makası birbirinden ayırt etmesini yarayan mekansal (spatial) ipuçlarını yok etmektedir. 

Sonuç olarak, veri ön işlemede parlaklık/kontrast artırımı gibi Data Augmentation teknikleri bu hataları minimize etse de; sorunun kökten çözümü için daha geniş yelpazede el açılarını barındıran zengin bir veri seti sağlanması veya obje tespiti (YOLO vb.) ile yalnızca elin kırpılarak CNN modeline beslenmesi tavsiye edilmektedir.
