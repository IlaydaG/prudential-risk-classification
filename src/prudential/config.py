"""Proje ayarları. Tüm sabitler burada toplanır (sihirli sayı yok).

Hızlı duman testi için (PowerShell):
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
# Grafik dili: GRAFIK_DIL=en ile İngilizce grafikler ayrı klasöre çizilir.
GRAFIK_DIL = os.environ.get("GRAFIK_DIL", "tr")
GRAFIK_DIR = CIKTI_DIR / (
    "grafikler_en" if GRAFIK_DIL == "en" else "grafikler"
)
TABLO_DIR = CIKTI_DIR / "tablolar"
ISLENMIS_DIR = CIKTI_DIR / "islenmis"
SENTETIK_DIR = CIKTI_DIR / "sentetik"
MODEL_DIR = CIKTI_DIR / "modeller"
TAHMIN_DIR = CIKTI_DIR / "tahminler"

HIZLI_MOD = os.environ.get("HIZLI_MOD", "0") == "1"

# --- Veri ---
KAGGLE_YARISMA = "prudential-life-insurance-assessment"
TRAIN_DOSYA = "train.csv"
HEDEF = "Response"
ID_KOLON = "Id"
RASTGELE = 42
TEST_ORANI = 0.20
VAL_ORANI = 0.15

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
# Bu orandan çok eksik olan kolona "_eksik" bayrağı eklenir.
EKSIK_GOSTERGE_ESIGI = 0.05

# --- Kodlama ---
MAX_ONEHOT = 20  # bundan çok seviyeli kategorikler frekans kodlanır

# --- Sentetik veri ---
SENT_ORNEK = 3_000 if HIZLI_MOD else 20_000
CTGAN_EPOCH = 3 if HIZLI_MOD else 60
CTGAN_MAX_SEVIYE = 30
SMOTE_HEDEF_ORAN = 0.5  # azınlık sınıflar, çoğunluğun bu oranına yükseltilir
GORSEL_OZELLIKLER = [
    "BMI",
    "Ins_Age",
    "Wt",
    "Ht",
    "Product_Info_4",
    "Employment_Info_6",
]

# --- Modeller ---
PERCEPTRON_ETA0 = [0.01, 0.1, 1.0]
PERCEPTRON_CEZA = [
    {"penalty": None},
    {"penalty": "l2", "alpha": 1e-4},
    {"penalty": "l2", "alpha": 1e-3},
]
PERCEPTRON_ITER = 200 if HIZLI_MOD else 1000
CV_KATLAR = 3
OPTUNA_DENEME = 3 if HIZLI_MOD else 20
OPTUNA_ORNEK = 5_000 if HIZLI_MOD else 20_000
XGB_ARAMA_AGAC = 50 if HIZLI_MOD else 400
XGB_FINAL_AGAC = 100 if HIZLI_MOD else 800
XGB_ERKEN_DURDUR = 30
TABNET_EPOCH = 5 if HIZLI_MOD else 60
TABNET_SABIR = 10
# (n_d = n_a, n_steps)
TABNET_GRID = [(8, 3), (16, 3), (16, 5), (32, 3), (32, 5)]
TABNET_GRID_HIZLI = [(8, 3), (16, 3)]
TABNET_BATCH = 1024
TABNET_VIRTUAL_BATCH = 128
MASK_ORNEK = 300 if HIZLI_MOD else 1_000

SINIF_ETIKETLERI = [str(i) for i in range(1, 9)]  # Response 1..8
N_SINIF = len(SINIF_ETIKETLERI)


def klasorleri_olustur() -> None:
    for d in (
        VERI_DIR,
        GRAFIK_DIR,
        TABLO_DIR,
        ISLENMIS_DIR,
        SENTETIK_DIR,
        MODEL_DIR,
        TAHMIN_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
