"""Proje ayarları. Tüm sabitler burada toplanır (sihirli sayı yok).

Hızlı deneme için (PowerShell):
    $env:HIZLI_MOD = "1"; python scripts/03_onisleme_mvi.py
(Küçük örnek / az epoch kullanır; sonuçlar rapora KONMAZ.)
"""

from __future__ import annotations

import os
from pathlib import Path

# src/prudential/config.py -> proje kökü iki üst klasörde
KOK = Path(__file__).resolve().parents[2]
VERI_DIR = KOK / "veri"
CIKTI_DIR = KOK / "cikti"
GRAFIK_DIR = CIKTI_DIR / "grafikler"
TABLO_DIR = CIKTI_DIR / "tablolar"
ISLENMIS_DIR = CIKTI_DIR / "islenmis"
SENTETIK_DIR = CIKTI_DIR / "sentetik"
TAHMIN_DIR = CIKTI_DIR / "tahminler"

HIZLI_MOD = os.environ.get("HIZLI_MOD", "0") == "1"

# --- Veri ---
KAGGLE_YARISMA = "prudential-life-insurance-assessment"
TRAIN_DOSYA = "train.csv"
HEDEF = "Response"
RASTGELE = 42
TEST_ORANI = 0.20
VAL_ORANI = 0.15

# Model girdisi: ürün, demografi, iş, sigortalı, sigorta geçmişi,
# aile geçmişi ve tıbbi geçmiş gruplarından 31 özellik.
OZELLIKLER = (
    [f"Product_Info_{i}" for i in range(1, 8)]
    + ["Ins_Age", "Ht", "Wt", "BMI"]
    + [f"Employment_Info_{i}" for i in range(1, 7)]
    + [f"InsuredInfo_{i}" for i in range(1, 8)]
    + [f"Family_Hist_{i}" for i in range(1, 6)]
    + ["Insurance_History_5", "Medical_History_1"]
)

# Response 1..8 (1 = en riskli) üç risk grubuna toplanır.
SINIF_GRUPLARI = {1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1, 7: 2, 8: 2}
SINIF_ETIKETLERI = ["Yüksek risk", "Orta risk", "Düşük risk"]
N_SINIF = len(SINIF_ETIKETLERI)

# --- Ödevin alt sınırları ---
MIN_SATIR = 20_000
MIN_OZELLIK = 20
MIN_KATEGORIK_ORAN = 0.30
MIN_NAN_ORANI = 0.05
MIN_SINIF = 3

# --- MVI ---
KNN_K = 5
MICE_ITER = 10
MVI_ORNEK = 3_000 if HIZLI_MOD else 10_000
MVI_MASKE_ORANI = 0.10
# Doldurma yönteminin model başarısına etkisi bu kadar satırda ölçülür
MVI_ETKI_ORNEK = 3_000 if HIZLI_MOD else 20_000

# --- Sentetik veri ---
SENT_ORNEK = 3_000 if HIZLI_MOD else 20_000
CTGAN_EPOCH = 3 if HIZLI_MOD else 100
SMOTE_HEDEF_ORAN = 1.0  # azınlık sınıflar çoğunluk sınıfı kadar çoğaltılır
GORSEL_OZELLIKLER = [
    "BMI",
    "Ins_Age",
    "Wt",
    "Ht",
    "Product_Info_4",
    "Employment_Info_6",
]

# --- Modeller ---
CV_KATLAR = 5
PERCEPTRON_ETA0 = [0.001, 0.01, 0.1, 1.0]  # öğrenme oranı ızgarası
# Cezasız Perceptron'da eta0 karar sınırını değiştirmez; küçük bir L2
# cezası eklenince öğrenme oranının etkisi görülebilir.
PERCEPTRON_ALPHA = 1e-4
PERCEPTRON_ITER = 200 if HIZLI_MOD else 1000
OPTUNA_DENEME = 3 if HIZLI_MOD else 20
OPTUNA_ORNEK = 5_000 if HIZLI_MOD else 20_000
XGB_ARAMA_AGAC = 50 if HIZLI_MOD else 400
XGB_FINAL_AGAC = 100 if HIZLI_MOD else 800
XGB_ERKEN_DURDUR = 30
TABNET_EPOCH = 5 if HIZLI_MOD else 50
TABNET_SABIR = 10
TABNET_GRID = [(8, 3), (16, 3), (16, 5)]  # (n_d = n_a, n_steps)
TABNET_BATCH = 1024
TABNET_VIRTUAL_BATCH = 128
MASK_ORNEK = 300 if HIZLI_MOD else 1_000


def klasorleri_olustur() -> None:
    for d in (
        VERI_DIR,
        GRAFIK_DIR,
        TABLO_DIR,
        ISLENMIS_DIR,
        SENTETIK_DIR,
        TAHMIN_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
