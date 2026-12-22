# Prudential Life Insurance — Risk Sınıflandırması

Hayat sigortası başvurularını üç risk grubuna (yüksek / orta / düşük) ayıran uçtan uca bir makine öğrenmesi hattı: veri kalitesi denetimi, eksik veri doldurma (MVI), iki yöntemle sentetik veri üretimi ve Perceptron / XGBoost / TabNet karşılaştırması.

Veri: Kaggle [Prudential Life Insurance Assessment](https://www.kaggle.com/c/prudential-life-insurance-assessment) (`train.csv`, 59.381 başvuru). Veri lisansı gereği repoda **yoktur**; nasıl indirileceği aşağıda.

## Problem tanımı

- **Hedef:** `Response` 1–8 arası sıralı bir risk puanıdır (1 en riskli). Üç gruba toplanır:

  | Sınıf | Response | Başvuru |
  |---|---|---|
  | Yüksek risk | 1–2 | 12.759 |
  | Orta risk | 3–6 | 19.106 |
  | Düşük risk | 7–8 | 27.516 |

- **Özellikler:** Ürün, demografi, iş, sigortalı, sigorta geçmişi, aile geçmişi ve tıbbi geçmiş gruplarından **31** özellik (14 sayısal, 17 kategorik). Veri anonimleştirilmiştir: kolonların yalnızca grubu bilinir, sürekli değerler [0, 1] aralığına normalize edilmiştir.

  | Grup | Kolon | Tür | Anlamı |
  |---|---|---|---|
  | Product_Info_1–7 | 7 | 6 kategorik, 1 sayısal (`_4`) | Başvurulan sigorta ürünü |
  | Ins_Age, Ht, Wt, BMI | 4 | sayısal | Yaş, boy, kilo, vücut kitle indeksi |
  | Employment_Info_1–6 | 6 | 3 kategorik, 3 sayısal (`_1, _4, _6`) | İş / çalışma geçmişi |
  | InsuredInfo_1–7 | 7 | kategorik | Sigortalı kişiye ait bilgiler |
  | Family_Hist_1–5 | 5 | 1 kategorik, 4 sayısal (`_2…_5`) | Aile sağlık geçmişi |
  | Insurance_History_5 | 1 | sayısal | Sigorta geçmişi |
  | Medical_History_1 | 1 | sayısal | Tıbbi geçmiş |

## Ödev kısıtları

| Kısıt | Şart | Bu proje |
|---|---|---|
| Satır | ≥ 20.000 | 59.381 |
| Özellik | ≥ 20, en az %30 kategorik | 31, 17'si kategorik (%55) |
| Eksik veri | ≥ %5 NaN | doğal eksiklik (~%9) |
| Sınıf | ≥ 3 | 3 |

`scripts/02_veri_kesfi.py` bunları her çalıştırmada doğrular (`cikti/tablolar/kisit_kontrol.json`).

## Proje yapısı

```
├── src/prudential/          # yeniden kullanılabilir kod (Python paketi)
│   ├── config.py            # tüm ayarlar: özellik listesi, sınıf grupları, model ayarları
│   ├── veri.py              # yükleme, kolon türleri, kısıt ve kalite kontrolü
│   ├── onisleme.py          # MVI karşılaştırması, one-hot kodlama, ölçekleme
│   ├── sentetik.py          # SMOTENC, CTGAN, KS / Wasserstein / korelasyon, TSTR / TRTR
│   ├── modeller.py          # Perceptron, XGBoost + Optuna, TabNet
│   ├── metrikler.py         # macro/weighted F1, ROC-AUC, PR-AUC
│   └── grafikler.py         # ödevin 6 zorunlu grafiği
├── scripts/                 # hattı sırayla çalıştıran betikler (01 → 06)
├── notebooks/               # veri kalitesi: önce / sonra
├── cikti/
│   ├── tablolar/            # sayısal sonuçlar (csv / json / md)
│   └── grafikler/           # grafikler
├── rapor/                   # proje raporu
├── veri/                    # train.csv buraya (git'e girmez)
├── pyproject.toml           # paket tanımı + ruff (PEP-8) ayarları
└── requirements.txt
```

## Kurulum

Python 3.10–3.13 gerekir (3.12 ile denendi).

```powershell
# Windows (PowerShell)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

```bash
# macOS / Linux
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Veri

İki yoldan biri:

1. **Kaggle API:** Kaggle → Settings → API → *Create New Token* ile `kaggle.json` dosyasını `~/.kaggle/` klasörüne koyun, yarışma kurallarını kabul edin, sonra `python scripts/01_veri_indir.py` çalıştırın.
2. **Elle:** Yarışmanın *Data* sayfasından `train.csv`'yi indirip `veri/train.csv` olarak koyun.

`kaggle.json` kişisel bir anahtardır; asla commit etmeyin (`.gitignore` onu dışarıda tutar).

## Çalıştırma

Proje kökünden, sırayla:

| # | Betik | Ne yapar |
|---|---|---|
| 1 | `scripts/01_veri_indir.py` | Kaggle'dan `train.csv` indirir |
| 2 | `scripts/02_veri_kesfi.py` | Kısıt kontrolü, kalite denetimi, **Grafik 1** |
| 3 | `scripts/03_onisleme_mvi.py` | Train/test ayrımı, MVI karşılaştırması, kodlama, ölçekleme |
| 4 | `scripts/04_sentetik_veri.py` | SMOTENC + CTGAN, sadakat, TSTR/TRTR, **Grafik 2-3** |
| 5 | `scripts/05_modeller.py` | Perceptron, XGBoost + Optuna + CV, TabNet |
| 6 | `scripts/06_degerlendirme.py` | Metrik tablosu, **Grafik 4-5-6** |

Hızlı deneme (küçük örneklem, az epoch; sonuçlar rapora konmaz):

```powershell
$env:HIZLI_MOD = "1"
python scripts/02_veri_kesfi.py   # ... 06'ya kadar
```

Tüm ayarlar [src/prudential/config.py](src/prudential/config.py) içindedir.

## Yöntem özeti

- **Sızıntı yok:** Train/test ayrımı (%80/%20, stratified) her şeyden önce yapılır; doldurucu, kodlayıcı ve ölçekleyici yalnızca eğitime fit edilir. Test kümesi sentetik üreticilere ve hiperparametre aramasına girmez.
- **Veri kalitesi:** Yinelenen satır, sabit kolon, IQR aykırı değer ve [0, 1] aralık denetimi. Aykırı değerler silinmez; RobustScaler kullanılır.
- **Eksik veri:** Hücre, satır ve kolon bazında ölçülür. Medyan (baz), KNNImputer ve IterativeImputer (MICE) iki yolla karşılaştırılır: gözlenen değerlerin %10'u gizlenip RMSE/MAE ile, ve her yöntemle doldurulmuş veriyle eğitilen aynı XGBoost'un doğrulama başarısıyla (doldurmasız "ham" veri dahil).
- **Kodlama:** İkili kolonlar 0/1, diğer kategorikler one-hot, sayısallar RobustScaler.
- **Sentetik veri:** SMOTENC (azınlık sınıfları çoğaltır) ve CTGAN. Sadakat: KS testi, Wasserstein mesafesi, korelasyon farkı. Fayda: TRTR, TSTR ve gerçek + sentetik.
- **Modeller:** Perceptron (öğrenme oranı ızgarası), XGBoost (Optuna, ayar öncesi / sonrası karşılaştırmalı), TabNet (n_d = n_a ve n_steps ızgarası). Ayarlarda 5 katlı stratified CV kullanılır.
- **Metrikler:** macro-F1, weighted-F1, ROC-AUC (OvR macro), PR-AUC (macro). Accuracy yalnızca bilgi için.

## Sonuçlar

Tüm sayılar kodla üretilir ve [cikti/tablolar/](cikti/tablolar/) klasörüne yazılır; grafikler [cikti/grafikler/](cikti/grafikler/) klasöründedir. Ayrıntılı yorum: [rapor/rapor.md](rapor/rapor.md).

| Tablo | Üreten adım | İçerik |
|---|---|---|
| `kisit_kontrol.json` | 02 | Ödev kısıtları, sınıf dağılımı, hücre ve satır bazında eksiklik |
| `veri_kalitesi.json` | 02 | Yinelenen satır, sabit kolon, aykırı değer, aralık denetimi |
| `eksik_oranlari.csv` | 02 | Kolon bazında eksik oranı |
| `mvi_karsilastirma.csv` | 03 | Doldurma yöntemlerinin RMSE / MAE değeri |
| `mvi_model_etkisi.csv` | 03 | Doldurma yönteminin model başarısına etkisi |
| `fidelity_ozet.csv`, `fidelity_*.csv` | 04 | KS, Wasserstein, korelasyon benzerliği |
| `sentetik_fayda_tstr_trtr.csv` | 04 | TRTR / TSTR / gerçek + sentetik |
| `perceptron_arama.csv` | 05 | Öğrenme oranı araması |
| `optuna_denemeler.csv` | 05 | XGBoost Optuna denemeleri |
| `xgb_ayar_oncesi_sonrasi.csv` | 05 | Varsayılan ve ayarlı XGBoost |
| `tabnet_arama.csv` | 05 | TabNet (n_d, n_steps) araması |
| `model_karsilastirma.csv` | 06 | Üç modelin test metrikleri |
| `sinif_raporu_*.csv` | 06 | Sınıf bazında precision / recall / F1 |

## Kod stili

PEP-8, [ruff](https://docs.astral.sh/ruff/) ile denetlenir (satır uzunluğu 79):

```bash
ruff check .
ruff format --check .
```
