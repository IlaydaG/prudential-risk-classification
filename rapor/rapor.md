# Hayat Sigortası Başvurularında Risk Sınıflandırması: Eksik Veri, Sentetik Veri ve Model Karşılaştırması

**Yazarlar:** [Ad Soyad 1], [Ad Soyad 2], [Ad Soyad 3] — [Bölüm, Üniversite]

## Özet

Bu çalışmada Prudential Life Insurance Assessment veri setindeki 59.381 hayat sigortası başvurusu, yüksek, orta ve düşük olmak üzere üç risk grubuna sınıflandırılmıştır. Kurulan hat; veri kalitesi denetimini, üç eksik veri doldurma yönteminin (medyan, KNN, MICE) karşılaştırılmasını, iki sentetik veri üreticisini (SMOTENC, CTGAN) ve üç modelin (Perceptron, Optuna ile ayarlanmış XGBoost, TabNet) karşılaştırılmasını içerir. Sınıflar dengesiz olduğundan başarı macro-F1, weighted-F1, ROC-AUC ve PR-AUC ile ölçülmüştür. En iyi sonucu XGBoost vermiştir (test macro-F1 0,574, ROC-AUC 0,776). TabNet ona çok yakın kalmış (0,570), Perceptron ise baz model olarak belirgin biçimde geride kalmıştır (0,383). MICE eksik değerleri en doğru tahmin eden yöntem olmuştur. SMOTENC, CTGAN'a göre gerçek veriye daha sadık örnekler üretmiştir. Ancak ne doldurma yönteminin seçimi ne de sentetik veriyle zenginleştirme model başarısını anlamlı biçimde değiştirmiştir.

## 1. Giriş

Hayat sigortasında her başvuru için bir risk değerlendirmesi yapılır. Bu süreç uzun sürer ve çoğu zaman tıbbi inceleme gerektirir. Başvuru bilgilerinden risk grubunu tahmin eden bir model, değerlendirmeyi hızlandıran bir karar destek aracı olabilir. Prudential veri seti eksik değerler içerdiği, kategorik özellikler ağırlıkta olduğu ve sınıfları dengesiz olduğu için tablo verisi sınıflandırmasındaki temel zorlukları bir arada barındırır.

Çalışmanın amacı üç soruya yanıt aramaktır: (i) Eksik değerler nasıl doldurulmalı ve bu seçim modeli etkiler mi? (ii) Sentetik veri gerçek verinin yerini tutabilir ya da onu güçlendirebilir mi? (iii) Klasik doğrusal bir model, gradyan artırmalı ağaçlar ve dikkat tabanlı derin öğrenme bu veride nasıl karşılaştırılır?

## 2. Veri seti

**Kaynak:** Kaggle Prudential Life Insurance Assessment yarışmasının `train.csv` dosyası [1]. Kişisel bilgiler gizlilik nedeniyle anonimleştirilmiştir: sütun adları yalnızca ait oldukları grubu belirtir (örneğin `Product_Info_3`), sürekli değerler ise [0, 1] aralığına normalize edilmiştir.

**Hedef değişken:** `Response`, 1–8 arası sıralı bir risk puanıdır (1 en riskli). Bu puanlar, sigortacılıktaki kabul kararlarına karşılık gelen üç risk grubuna eşlenmiştir:

| Sınıf | Response | Başvuru | Oran |
|---|---|---|---|
| Yüksek risk | 1–2 | 12.759 | %21,5 |
| Orta risk | 3–6 | 19.106 | %32,2 |
| Düşük risk | 7–8 | 27.516 | %46,3 |

**Özellikler:** Veri sözlüğündeki ürün, demografi, iş, sigortalı, sigorta geçmişi, aile geçmişi ve tıbbi geçmiş gruplarından 31 özellik kullanılmıştır. Bunların 14'ü sayısal, 17'si kategoriktir.

| Grup | Kolon | Tür | Anlamı |
|---|---|---|---|
| Product_Info_1–7 | 7 | 6 kategorik, 1 sayısal (`_4`) | Başvurulan sigorta ürününe ait bilgiler |
| Ins_Age, Ht, Wt, BMI | 4 | sayısal | Yaş, boy, kilo, vücut kitle indeksi (normalize) |
| Employment_Info_1–6 | 6 | 3 kategorik, 3 sayısal (`_1, _4, _6`) | İş ve çalışma geçmişi |
| InsuredInfo_1–7 | 7 | kategorik | Sigortalı kişiye ait bilgiler |
| Family_Hist_1–5 | 5 | 1 kategorik, 4 sayısal (`_2…_5`) | Aile sağlık geçmişi |
| Insurance_History_5 | 1 | sayısal | Sigorta geçmişi |
| Medical_History_1 | 1 | sayısal (sayım) | Tıbbi geçmiş |

**Ödev şartları** (`cikti/tablolar/kisit_kontrol.json`): veri setinin ödevde istenen alt sınırların hepsini karşıladığı her çalıştırmada kodla doğrulanır.

| Şart | Alt sınır | Değer |
|---|---|---|
| Satır | ≥ 20.000 | 59.381 |
| Özellik | ≥ 20 | 31 |
| Kategorik oran | ≥ %30 | 17 / 31 = %54,8 |
| Eksik hücre oranı | ≥ %5 | %9,6 (veride doğal olarak var, eksiklik eklenmedi) |
| Sınıf | ≥ 3 | 3 (en büyük / en küçük = 2,16) |

## 3. Yöntem

**3.1 Ayrım ve sızıntı önlemi.** Veri, sınıf oranları korunarak (stratified) %80 eğitim (47.504) ve %20 test (11.877) olarak bölünür. Doldurma, kodlama ve ölçekleme yalnızca eğitim verisine fit edilir; test verisine yalnızca dönüşüm uygulanır. Test kümesi ne sentetik üreticilere ne de hiperparametre aramasına girer.

**3.2 Veri kalitesi.** Yinelenen satırlar, sabit kolonlar, IQR (1,5 kuralı) ile aykırı değerler ve [0, 1] aralığı dışındaki değerler denetlenir. Aykırı değerler (örneğin çok yüksek BMI) gerçek kişilere ait olabileceği için silinmez. Bunun yerine aykırı değerlerden az etkilenen RobustScaler kullanılır.

**3.3 Eksik veri doldurma.** Eksiklik yalnızca sayısal kolonlarda görülür. Üç yöntem karşılaştırılır: medyan (baz), KNNImputer (k = 5) [6] ve IterativeImputer (BayesianRidge ile MICE) [7]. İki ölçüt kullanılır:
1. Gözlenen değerlerin %10'u gizlenir ve her yöntemin bunları ne kadar doğru tahmin ettiği RMSE ve MAE ile ölçülür.
2. Her yöntemle doldurulmuş veriyle aynı XGBoost modeli eğitilir ve doğrulama başarısı ölçülür. Bu karşılaştırmaya doldurma yapılmamış "ham" veri de eklenir (XGBoost eksik değerle doğrudan çalışabilir).

**3.4 Kodlama ve ölçekleme.** İki seviyeli kategorik kolonlar 0/1 olarak bırakılır, diğerleri one-hot kodlanır. Sayısal kolonlar RobustScaler (medyan ve çeyrekler açıklığı) ile ölçeklenir. Kodlama sonrasında 31 özellikten 131 kolonluk bir model matrisi elde edilir.

**3.5 Sentetik veri.** Eğitim verisinden alınan 20.000 satırlık stratified bir örneklem üzerinde iki üretici çalıştırılır:
- **SMOTENC [8]:** Azınlık sınıftaki bir örnek ile en yakın komşuları arasında yeni örnek üretir. Sayısal kolonlarda iki örnek arasında bir ara değer alır, kategorik kolonlarda komşuların en sık değerini kullanır. Azınlık sınıflar çoğunluk sınıfı kadar çoğaltılır.
- **CTGAN [9]:** Tablo verisi için koşullu üretken çekişmeli ağ (GAN). Üretici ağ sahte satırlar üretir, ayırt edici ağ gerçek ile sahteyi ayırmaya çalışır. Model 100 epoch eğitilir ve örneklem büyüklüğünde (20.000) satır üretir.

Sadakat (fidelity), sayısal kolonlarda üç ölçütle değerlendirilir: Kolmogorov–Smirnov (KS) istatistiği, gerçek standart sapmaya bölünmüş Wasserstein mesafesi ve korelasyon farkı matrisi |Corr_gerçek − Corr_sentetik|. Fayda (utility) ise aynı gerçek test kümesinde üç deneyle ölçülür: TRTR (gerçekle eğit, gerçekte test et), TSTR (sentetikle eğit, gerçekte test et) ve gerçek + sentetik.

**3.6 Modeller.** Tüm ayarlamalarda 5 katlı stratified çapraz doğrulama (CV) ve macro-F1 ölçütü kullanılır.
- **Perceptron (baz model):** Öğrenme oranı (eta0) ızgarası {0,001; 0,01; 0,1; 1}, küçük bir L2 cezası ve dengeli sınıf ağırlıkları. Perceptron olasılık vermediği için ROC ve PR eğrilerinde karar skorları softmax ile olasılığa çevrilir.
- **XGBoost [2]:** Optuna (TPE) [10] ile 20 denemede max_depth, learning_rate, subsample, colsample_bytree, min_child_weight ve reg_lambda aranır. Ayarın etkisini görmek için varsayılan ayarlı XGBoost da aynı CV ile ölçülür. Son model, eğitimden ayrılan doğrulama kümesiyle erken durdurulur.
- **TabNet [5]:** (n_d = n_a, n_steps) ∈ {(8, 3), (16, 3), (16, 5)} ızgarası, sparsemax dikkat maskesi, dengeli örnekleme ve doğrulama kümesiyle erken durdurma (sabır 10 epoch).

**3.7 Metrikler.** Dört ana metrik kullanılır: macro-F1 (her sınıfa eşit ağırlık verir, ana ölçüt), weighted-F1, ROC-AUC (one-vs-rest, macro) ve PR-AUC (macro). Dengesiz veride yanıltıcı olabileceği için accuracy yalnızca bilgi amaçlı verilir.

## 4. Sonuçlar

**4.1 Veri kalitesi ve eksiklik.** Veride 34 yinelenen satır vardır, sabit kolon yoktur ve [0, 1] aralığı dışında değer bulunmaz. IQR'a göre en çok aykırı değer Employment_Info_4 (7.943), Medical_History_1 (4.456) ve Employment_Info_1 (3.535) kolonlarındadır.

Eksiklik dokuz sayısal kolonda görülür. En yüksek eksik oranlar Family_Hist_5'te (%70,4), Family_Hist_3'te (%57,7), Family_Hist_2'de (%48,3) ve Insurance_History_5'te (%42,8)'dir. Hücre bazında eksiklik oranı %9,6'dır. Satır bazında bakıldığında ise başvuruların tamamında en az bir eksik değer bulunur. Bunun nedeni yapısaldır: Family_Hist_2 ile Family_Hist_3, ve Family_Hist_4 ile Family_Hist_5 hiçbir başvuruda birlikte dolu değildir. Bu kolon çiftleri büyük olasılıkla aynı bilginin iki farklı formdaki karşılığıdır. Şekil 1'deki eksiklik dendrogramı bu ilişkiyi açıkça gösterir.

**4.2 Eksik veri doldurma.**

| Yöntem | RMSE | MAE | Doğrulama macro-F1 | Doğrulama ROC-AUC |
|---|---|---|---|---|
| Ham (doldurmasız) | – | – | 0,544 | 0,755 |
| Medyan | 1,028 | 0,691 | 0,540 | 0,755 |
| KNN | 0,931 | 0,610 | 0,550 | 0,757 |
| MICE | **0,753** | **0,438** | 0,543 | **0,759** |

RMSE ve MAE, 10.963 gizlenmiş hücre üzerinde ve z-ölçeğinde hesaplanmıştır. MICE, gizlenen değerleri en doğru tahmin eden yöntemdir: RMSE'yi medyana göre %27 azaltmıştır. Bu nedenle sonraki adımlarda MICE kullanılmıştır. Model başarısına etkisi ise sınırlıdır: dört seçenek arasındaki macro-F1 farkı 0,01'in altındadır.

**4.3 Sentetik veri.**

| Yöntem | Satır | Ort. KS ↓ | Ort. Wasserstein ↓ | Korelasyon benzerliği ↑ |
|---|---|---|---|---|
| SMOTENC | 7.804 | **0,064** | **0,074** | **0,979** |
| CTGAN | 20.000 | 0,151 | 0,145 | 0,882 |

| Deney | Eğitim satırı | macro-F1 | ROC-AUC |
|---|---|---|---|
| TRTR (gerçek) | 20.000 | 0,556 | 0,766 |
| TSTR (yalnızca CTGAN) | 20.000 | 0,405 | 0,610 |
| Gerçek + SMOTENC | 27.804 | **0,561** | 0,761 |
| Gerçek + CTGAN | 40.000 | 0,552 | **0,767** |

SMOTENC, gerçek dağılıma ve korelasyon yapısına CTGAN'dan belirgin biçimde daha yakındır (Şekil 2, Şekil 3). Bu beklenen bir sonuçtur, çünkü SMOTENC yalnızca gerçek örneklerin arasında değer üretir. CTGAN ise dağılımı sıfırdan öğrenmeye çalışır. Yalnızca CTGAN verisiyle eğitilen model (TSTR) gerçek veriyle eğitilene göre 0,15 macro-F1 kaybetmiştir. Yani CTGAN verisi gerçek verinin yerini tutamamaktadır. Gerçek veriye eklendiğinde ise iki yöntemin etkisi de küçüktür: SMOTENC macro-F1'i 0,006 artırmış, CTGAN 0,004 düşürmüştür.

**4.4 Hiperparametre ayarının etkisi.**

| XGBoost | CV macro-F1 (5 kat) | Test macro-F1 |
|---|---|---|
| Varsayılan | 0,560 ± 0,005 | 0,568 |
| Optuna ile ayarlı | **0,571 ± 0,005** | **0,574** |

En iyi parametreler: max_depth = 5, learning_rate = 0,071, subsample = 0,69, colsample_bytree = 0,99, min_child_weight = 4, reg_lambda = 9,2. Ayar, CV'de +0,011, testte +0,007 macro-F1 kazandırmıştır. Seçilen ayarlar (sığ ağaçlar, güçlü L2 cezası, satırların alt örneklenmesi) modelin karmaşıklığını sınırlayan, yani aşırı öğrenmeyi azaltan yöndedir.

Perceptron'da en iyi öğrenme oranı eta0 = 0,1 olmuştur (CV macro-F1 0,417 ± 0,022). TabNet'te en iyi mimari (n_d = 8, n_steps = 3) olmuştur (doğrulama macro-F1 0,581). Daha büyük mimariler daha düşük skor vermiştir: (16, 3) için 0,563, (16, 5) için 0,522. Bu, verinin büyüklüğüne göre küçük bir ağın yettiğini gösterir.

**4.5 Model karşılaştırması (test kümesi, 11.877 başvuru).**

| Model | macro-F1 | weighted-F1 | ROC-AUC | PR-AUC | Accuracy | Eğitim süresi |
|---|---|---|---|---|---|---|
| Perceptron | 0,383 | 0,433 | 0,712 | 0,528 | 0,526 | 6 sn |
| XGBoost | **0,574** | **0,607** | **0,776** | **0,631** | **0,611** | 258 sn |
| TabNet | 0,570 | 0,603 | 0,768 | 0,615 | 0,608 | 477 sn |

| Sınıf bazında F1 | Yüksek risk | Orta risk | Düşük risk |
|---|---|---|---|
| Perceptron | 0,308 | 0,161 | 0,681 |
| XGBoost | 0,474 | 0,516 | 0,733 |
| TabNet | 0,465 | 0,515 | 0,728 |

Şekil 5 ROC ve PR eğrilerini, Şekil 6 karışıklık matrislerini gösterir. XGBoost ve TabNet düşük risk sınıfının %76'sını doğru tanır. Yüksek risk sınıfında doğru oranı %51 (XGBoost) ve %48 (TabNet), orta risk sınıfında ise %46 ve %47'dir. Perceptron başvuruların büyük çoğunluğunu düşük risk olarak tahmin eder: gerçek yüksek risklilerin %68'ini ve orta risklilerin %82'sini bu sınıfa atar.

**4.6 Özellik önemi.** Şekil 4, TabNet'in dikkat maskelerini ve XGBoost'un özellik önemini (gain) gösterir. Aşağıdaki tabloda one-hot kolonların önemi ait oldukları özellik altında toplanmıştır.

| Sıra | XGBoost (gain) | TabNet (dikkat maskesi) |
|---|---|---|
| 1 | Product_Info_2 (0,24) | Product_Info_3 (0,41) |
| 2 | InsuredInfo_3 (0,09) | Employment_Info_2 (0,22) |
| 3 | Employment_Info_2 (0,08) | Family_Hist_1 (0,11) |
| 4 | BMI (0,06) | Product_Info_4 (0,11) |
| 5 | InsuredInfo_6 (0,06) | Product_Info_2 (0,07) |

İki model de ürün bilgisini (Product_Info_2, Product_Info_3) ve iş bilgisini (Employment_Info_2) önemli bulmuştur. Ancak önceliklendirmeleri farklıdır: XGBoost önemi BMI ve sigortalı bilgileri dahil birçok özelliğe yayar. TabNet ise sparsemax maskesi nedeniyle kararlarını az sayıda özelliğe dayandırır: 31 özellikten 21'inin toplam payı 0,001'in altındadır. TabNet'in örnek bazlı maskeleri, her başvuru için hangi özelliğe bakıldığını ayrı ayrı gösterir; bu da modeli tek tek kararlar düzeyinde açıklanabilir kılar.

## 5. Tartışma

**En iyi model.** XGBoost tüm metriklerde birinci olmuştur. TabNet farkı çok küçük (macro-F1'de 0,005) olsa da daha uzun sürede eğitilmiştir. Bu sonuç, tablo verisinde ağaç tabanlı modellerin derin öğrenmeyle başa baş ya da ondan iyi olduğunu gösteren çalışmalarla uyumludur [3], [4]. Ağaçlar kategorik ve sayısal özelliklerin karışımını, doğrusal olmayan ilişkileri ve eksik değerleri ek bir işlem gerektirmeden ele alabilir. Ölçeklemeden de etkilenmezler. Perceptron'un geride kalması, sınıfları ayıran sınırın doğrusal olmadığını gösterir. Sınıf ağırlıklarına rağmen Perceptron'un çoğunluk sınıfına kayması, doğrusal bir modelin bu veride yetersiz kaldığını doğrular.

**Hangi sınıflar karışıyor?** En zor sınıf orta risktir (F1 ≈ 0,52). Orta risk, iki komşu grubun arasında yer aldığı için hatalar her iki yöne de dağılır: XGBoost'ta orta risk başvurularının %25'i yüksek, %29'u düşük risk olarak tahmin edilmiştir. Yüksek risk sınıfı da zordur: bu başvuruların yaklaşık yarısı doğru tanınır, geri kalanı orta ve düşük risk arasında eşit dağılır. Düşük risk başvurularının ise yalnızca %13'ü yüksek risk olarak tahmin edilir. Yani model, gerçekten düşük riskli bir başvuruyu nadiren yüksek riskli sayar; asıl zorluk riskli başvuruları ayırt etmektir.

**Eksik veri.** MICE eksik değerleri en doğru dolduran yöntem olmuştur, ancak bu doğruluk farkı model başarısına yansımamıştır. Bunun iki nedeni vardır. Birincisi, en çok eksik değer içeren Family_Hist kolonları modellerin en önemli özellikleri arasında değildir. İkincisi, eksiklik yapısaldır: bir başvuruda bilgi, iki kolondan birinde bulunur. Sonuç olarak doldurma yöntemi, ağaç tabanlı modellerin başarısı için kritik bir karar değildir. Yine de doğrusal modeller ve TabNet eksik değerle çalışamadığı için doldurma gereklidir.

**Sentetik veri.** SMOTENC sadakatte, CTGAN çeşitlilikte öne çıkar. SMOTENC gerçek örneklerin arasında kaldığı için dağılımı iyi korur, ama yeni bilgi eklemez. CTGAN yeni örnekler üretebilir, ancak sınırlı eğitimle korelasyon yapısını tam öğrenememiştir. TSTR'daki düşüş de bunu gösterir. Zenginleştirmenin etkisinin küçük olması, 47.504 satırlık gerçek eğitim verisinin modeller için zaten yeterli olduğunu gösterir. Sentetik veri, gerçek verinin az olduğu ya da paylaşılamadığı durumlarda daha değerlidir.

**Hiperparametre ayarı.** Optuna küçük ama tutarlı bir kazanç sağlamıştır. CV'deki ve testteki iyileşmenin aynı yönde olması, kazancın rastgele olmadığını gösterir. Standart sapmanın (0,005) küçük olması, modelin farklı veri parçalarında kararlı çalıştığını gösterir.

**Sınırlar.** MVI maskeleme deneyi, eksikliğin rastgele (MCAR) olduğunu varsayar. Oysa Family_Hist kolonlarındaki eksiklik yapısaldır. CTGAN, CPU üzerinde sınırlı sayıda epoch ile eğitilmiştir. Daha uzun eğitim, sadakatini artırabilir. Son değerlendirme tek bir train/test bölünmesiyle yapılmıştır; ayar adımlarında ise 5 katlı CV kullanılmıştır.

## 6. Sonuç

Bu çalışmada hayat sigortası başvurularını üç risk grubuna ayıran, sızıntıya karşı korumalı ve uçtan uca tekrarlanabilir bir sınıflandırma hattı kurulmuştur. En iyi model Optuna ile ayarlanmış XGBoost olmuştur (test macro-F1 0,574, ROC-AUC 0,776). TabNet çok yakın bir başarı göstermiş ve dikkat maskeleriyle açıklanabilirlik sağlamıştır. MICE eksik değerleri en doğru dolduran yöntem olmuştur, ancak doldurma yönteminin model başarısına etkisi 0,01'in altında kalmıştır. SMOTENC, CTGAN'dan daha sadık sentetik veri üretmiştir. Gerçek veri yeterli olduğunda ise sentetik veriyle zenginleştirme belirgin bir kazanç sağlamamıştır. Orta risk grubu tüm modeller için en zor sınıftır. Bu nedenle böyle bir model, risk değerlendirmesini tek başına yapmak yerine, özellikle orta riskli başvuruları uzman incelemesine yönlendiren bir karar destek aracı olarak kullanılmalıdır.

## Kaynakça

1. Prudential Life Insurance Assessment, Kaggle, https://www.kaggle.com/c/prudential-life-insurance-assessment
2. T. Chen ve C. Guestrin, "XGBoost: A Scalable Tree Boosting System," KDD, 2016.
3. L. Grinsztajn, E. Oyallon ve G. Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?," NeurIPS Datasets and Benchmarks, 2022.
4. R. Shwartz-Ziv ve A. Armon, "Tabular data: Deep learning is not all you need," Information Fusion, c. 81, 2022.
5. S. Ö. Arık ve T. Pfister, "TabNet: Attentive Interpretable Tabular Learning," AAAI, 2021.
6. O. Troyanskaya vd., "Missing value estimation methods for DNA microarrays," Bioinformatics, 2001.
7. S. van Buuren ve K. Groothuis-Oudshoorn, "mice: Multivariate Imputation by Chained Equations in R," J. Stat. Softw., 2011.
8. N. V. Chawla vd., "SMOTE: Synthetic Minority Over-sampling Technique," JAIR, c. 16, 2002.
9. L. Xu vd., "Modeling Tabular Data using Conditional GAN," NeurIPS, 2019.
10. T. Akiba vd., "Optuna: A Next-generation Hyperparameter Optimization Framework," KDD, 2019.
11. F. Pedregosa vd., "Scikit-learn: Machine Learning in Python," JMLR, c. 12, 2011.
