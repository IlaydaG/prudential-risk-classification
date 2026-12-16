# Prudential Life Insurance — Çok Sınıflı Tablosal Sınıflandırma

Hayat sigortası başvurularını 8 sıralı risk sınıfına (`Response` 1–8) ayıran uçtan uca bir makine öğrenmesi hattı: veri kalitesi denetimi, gelişmiş eksik veri doldurma (MVI), iki yöntemle sentetik veri üretimi ve Perceptron / XGBoost / TabNet karşılaştırması.

Veri: Kaggle [Prudential Life Insurance Assessment](https://www.kaggle.com/c/prudential-life-insurance-assessment) (`train.csv`, 59.381 satır, 126 özellik). Veri lisansı gereği repoda **yoktur**; nasıl indirileceği aşağıda.

## Sonuçlar (test kümesi, %20)

| Model | macro-F1 | QWK | ROC-AUC (OvR) | PR-AUC |
|---|---|---|---|---|
| Perceptron | 0,231 | 0,317 | 0,725 | 0,259 |
| **XGBoost** (Optuna) | **0,519** | **0,569** | **0,864** | **0,524** |
| TabNet | 0,437 | 0,517 | 0,820 | 0,425 |

- MVI: IterativeImputer (MICE), medyana göre RMSE'yi %21 azalttı.
- Sentetik veri: SMOTENC ve CTGAN dağılımları kısmen yakaladı (korelasyon benzerliği 0,97 / 0,96) ancak eğitim verisine eklenmeleri performansı artırmadı.

Ayrıntılar: [rapor/rapor_IEEE_v2.md](rapor/rapor_IEEE_v2.md), tüm tablolar [cikti/tablolar/](cikti/tablolar/), grafikler [cikti/grafikler/](cikti/grafikler/).

## Ödev kısıtları

| Kısıt | Şart | Bu veri |
|---|---|---|
| Satır | ≥ 20.000 | 59.381 |
| Özellik | ≥ 20, en az %30 kategorik | 126, %85,7 kategorik/ikili |
| Eksik veri | ≥ %5 NaN | %5,25 (doğal) |
| Sınıf | ≥ 3 sınıf | 8 sınıf, en büyük/en küçük = 19,2 |

`scripts/02_veri_kesfi.py` bunları her çalıştırmada yeniden doğrular (`cikti/tablolar/kisit_kontrol.json`).

## Proje yapısı

```
├── src/prudential/          # yeniden kullanılabilir kod (Python paketi)
│   ├── config.py            # tüm ayarlar ve sabitler
│   ├── veri.py              # yükleme, kolon türleri, kısıt ve kalite kontrolü
│   ├── onisleme.py          # MVI karşılaştırması, eksiklik bayrakları, kodlama, ölçekleme
│   ├── sentetik.py          # SMOTENC, CTGAN, KS / Wasserstein / korelasyon, TSTR / TRTR
│   ├── modeller.py          # Perceptron, XGBoost + Optuna, TabNet
│   ├── metrikler.py         # macro-F1, QWK, ROC-AUC, PR-AUC ve karşılaştırma tablosu
│   └── grafikler.py         # ödevin 6 zorunlu grafiği
├── scripts/                 # hattı sırayla çalıştıran betikler (01 → 06)
├── notebooks/               # veri kalitesi: önce / sonra (canlı gösterim)
├── cikti/
│   ├── tablolar/            # tüm sayısal sonuçlar (csv / json / md)
│   ├── grafikler/           # Türkçe grafikler
│   └── grafikler_en/        # İngilizce grafikler
├── rapor/                   # IEEE formatında rapor, gereksinim analizi, literatür özeti
├── sunum/                   # HTML sunum ve onu üreten kaynak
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

`pip install -e .` hem bağımlılıkları kurar hem de `prudential` paketini içe aktarılabilir yapar; betikler ve notebook bu sayede `from prudential import ...` ile çalışır.

## Veri

İki yoldan biri:

1. **Kaggle API:** Kaggle → Settings → API → *Create New Token* ile `kaggle.json` dosyasını indirip `~/.kaggle/` klasörüne koyun, yarışma kurallarını kabul edin, sonra `python scripts/01_veri_indir.py` çalıştırın.
2. **Elle:** Yarışmanın *Data* sayfasından `train.csv`'yi indirip `veri/train.csv` olarak koyun.

`kaggle.json` kişisel bir anahtardır; asla commit etmeyin (`.gitignore` onu dışarıda tutar).

## Çalıştırma

Proje kökünden, sırayla:

| # | Betik | Ne yapar | Üretir |
|---|---|---|---|
| 1 | `scripts/01_veri_indir.py` | Kaggle'dan `train.csv` indirir | `veri/train.csv` |
| 2 | `scripts/02_veri_kesfi.py` | Kısıt kontrolü, kalite denetimi, **Grafik 1** | `kisit_kontrol.json`, `veri_kalitesi.json` |
| 3 | `scripts/03_onisleme_mvi.py` | Train/test ayrımı, MVI karşılaştırması, kodlama, ölçekleme | `islenmis/islenmis.joblib` |
| 4 | `scripts/04_sentetik_veri.py` | SMOTENC + CTGAN, sadakat, TSTR/TRTR, **Grafik 2-3** | `fidelity_*.csv`, `sentetik_fayda_tstr_trtr.csv` |
| 5 | `scripts/05_modeller.py` | Perceptron, XGBoost + Optuna + CV, TabNet | `tahminler/tahminler.joblib` |
| 6 | `scripts/06_degerlendirme.py` | Metrik tablosu, **Grafik 4-5-6** | `model_karsilastirma.csv`, grafikler |

Hızlı deneme (küçük örneklem, az epoch; sonuçları rapora konmaz):

```powershell
$env:HIZLI_MOD = "1"
python scripts/02_veri_kesfi.py   # ... 06'ya kadar
```

Grafikleri kayıtlı çıktılardan yeniden çizmek (eğitim yapmaz): `python scripts/grafikleri_ciz.py`. İngilizce grafikler için önce `$env:GRAFIK_DIL = "en"`.

Tam modda 04 ve 05 uzun sürer (CTGAN ve TabNet CPU'da eğitilir). Tüm ayarlar [src/prudential/config.py](src/prudential/config.py) içindedir.

## Tasarım kararları

- **Sızıntı yok:** Train/test ayrımı (%80/%20, stratified) MVI, kodlama ve ölçeklemeden **önce** yapılır; hepsi yalnızca eğitime fit edilir. Test kümesi ne sentetik üreticilere ne hiperparametre aramasına girer; erken durdurma için eğitimden ayrılan doğrulama kümesi kullanılır.
- **MVI:** Medyan (baz), KNNImputer ve IterativeImputer, gözlenen değerlerin %10'u gizlenerek RMSE/MAE ile karşılaştırılır; en iyisi seçilir. ≥ %5 eksik kolonlara `<kolon>_eksik` bayrağı eklenir (eksikliğin kendisi bilgi taşıyabilir).
- **Kodlama:** 2 seviye → 0/1; ≤ 20 seviye → one-hot; daha fazla → frekans kodlama. Sayısallar RobustScaler ile ölçeklenir (aykırı değerler silinmedi).
- **Metrikler:** Dengesiz veri nedeniyle macro-F1, balanced accuracy, QWK, ROC-AUC (OvR macro) ve PR-AUC (macro); accuracy yalnızca bilgi için.
- **Perceptron** olasılık üretmez; ROC/PR için skorlar softmax'a çevrilir (kalibre değil).

## Ekip ve roller

| Rol | Sorumlu | Kod |
|---|---|---|
| Öğrenci 1 — Veri Mimarı ve Kalite Uzmanı | _[Ad Soyad]_ | `veri.py`, `onisleme.py`, `sentetik.py`, scripts 01-04, notebook |
| Öğrenci 2 — Klasik ve Ağaç Tabanlı Modeller | _[Ad Soyad]_ | `modeller.py` (Perceptron, XGBoost), script 05 |
| Öğrenci 3 — TabNet ve Karşılaştırmalı Analiz | _[Ad Soyad]_ | `modeller.py` (TabNet), `metrikler.py`, `grafikler.py`, script 06 |

## Kod stili

PEP-8, [ruff](https://docs.astral.sh/ruff/) ile denetlenir (satır uzunluğu 79):

```bash
ruff check .
ruff format --check .
```

## Bilinen sınırlar

- CTGAN yüksek kardinaliteli kolonlar olmadan, 20.000 satırlık örneklemde ve 60 epoch ile eğitildi (CPU süresi). Daha fazla epoch ile sonuç iyileşebilir.
- SMOTENC yalnızca azınlık sınıf satırı üretir; sadakat karşılaştırması bu sınıflara ait gerçek satırlarla yapılır.
- Tek bölünme / tek tohum kullanıldı; MVI değerlendirmesi MCAR varsayar.
