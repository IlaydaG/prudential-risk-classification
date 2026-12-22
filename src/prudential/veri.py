"""Veri yükleme, kolon türleri, ödev kısıt kontrolü ve kalite denetimi."""

from __future__ import annotations

import pandas as pd

from prudential import config as cfg

# Prudential veri sözlüğüne göre sayısal kolonlar (sürekli veya sayım).
# Bunların dışındaki tüm özellikler kategorik (ya da ikili) kabul edilir.
SAYISAL = [
    "Product_Info_4",
    "Ins_Age",
    "Ht",
    "Wt",
    "BMI",
    "Employment_Info_1",
    "Employment_Info_4",
    "Employment_Info_6",
    "Insurance_History_5",
    "Family_Hist_2",
    "Family_Hist_3",
    "Family_Hist_4",
    "Family_Hist_5",
    "Medical_History_1",
]


def kolon_turleri(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(sayisal_kolonlar, kategorik_kolonlar) döndürür; hedef hariç."""
    ozellikler = [c for c in df.columns if c != cfg.HEDEF]
    sayisal = [c for c in ozellikler if c in SAYISAL]
    kategorik = [c for c in ozellikler if c not in SAYISAL]
    return sayisal, kategorik


def nan_orani(df: pd.DataFrame) -> float:
    return float(df.isna().to_numpy().mean())


def yukle() -> pd.DataFrame:
    """train.csv'yi okur, seçili 31 özelliği ve 3 sınıflı hedefi döndürür.

    - Response 1..8 -> 0 (yüksek risk), 1 (orta), 2 (düşük risk)
    - Product_Info_2 metin kodları (A1, D3, ...) tam sayıya çevrilir
    - Kategorik kolonlardaki eksikler -1 ile işaretlenir; sayısal
      kolonlardaki eksikler NaN kalır (MVI adımında doldurulur)
    """
    yol = cfg.VERI_DIR / cfg.TRAIN_DOSYA
    if not yol.exists():
        raise FileNotFoundError(
            f"{yol} yok. Önce `python scripts/01_veri_indir.py` çalıştırın."
        )
    ham = pd.read_csv(yol)
    df = ham[cfg.OZELLIKLER].copy()
    df[cfg.HEDEF] = ham[cfg.HEDEF].map(cfg.SINIF_GRUPLARI).astype("int64")

    seviyeler = sorted(df["Product_Info_2"].dropna().unique())
    kodlar = {v: i for i, v in enumerate(seviyeler)}
    df["Product_Info_2"] = df["Product_Info_2"].map(kodlar)

    _, kategorik = kolon_turleri(df)
    df[kategorik] = df[kategorik].fillna(-1).astype("int64")
    return df


def kisit_kontrol(df: pd.DataFrame) -> dict:
    """Ödevin alt sınırlarını hesaplar (PASS/FAIL)."""
    sayisal, kategorik = kolon_turleri(df)
    n_ozellik = len(sayisal) + len(kategorik)
    sayim = df[cfg.HEDEF].value_counts().sort_index()
    sonuc = {
        "satir": int(len(df)),
        "ozellik_sayisi": n_ozellik,
        "kategorik_sayisi": len(kategorik),
        "kategorik_oran": len(kategorik) / n_ozellik,
        "nan_orani": nan_orani(df.drop(columns=[cfg.HEDEF])),
        # en az bir sayısal değeri eksik olan başvuruların oranı
        "eksik_satir_orani": float(
            df.drop(columns=[cfg.HEDEF]).isna().any(axis=1).mean()
        ),
        "sinif_sayisi": int(sayim.size),
        "sinif_dagilimi": {
            cfg.SINIF_ETIKETLERI[k]: int(v) for k, v in sayim.items()
        },
        "dengesizlik_orani_max_min": float(sayim.max() / sayim.min()),
    }
    sonuc["kontrol"] = {
        f"satir>={cfg.MIN_SATIR}": sonuc["satir"] >= cfg.MIN_SATIR,
        f"ozellik>={cfg.MIN_OZELLIK}": n_ozellik >= cfg.MIN_OZELLIK,
        f"kategorik_oran>={cfg.MIN_KATEGORIK_ORAN}": (
            sonuc["kategorik_oran"] >= cfg.MIN_KATEGORIK_ORAN
        ),
        f"nan_orani>={cfg.MIN_NAN_ORANI}": (
            sonuc["nan_orani"] >= cfg.MIN_NAN_ORANI
        ),
        f"sinif>={cfg.MIN_SINIF}": sonuc["sinif_sayisi"] >= cfg.MIN_SINIF,
    }
    return sonuc


def kalite_tablosu(df: pd.DataFrame, sayisal: list[str]) -> dict:
    """Yinelenen satır, sabit kolon, IQR aykırı değer ve aralık denetimi.

    Prudential'da sürekli kolonlar [0, 1] aralığına normalize verilmiştir;
    bu aralığın dışındaki değerler geçersiz kabul edilir.
    """
    aykiri, aralik_disi = {}, {}
    for c in sayisal:
        s = df[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        alt, ust = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        aykiri[c] = int(((s < alt) | (s > ust)).sum())
        if c != "Medical_History_1":  # sayım kolonu, normalize değil
            aralik_disi[c] = int(((s < 0) | (s > 1)).sum())
    return {
        "yinelenen_satir": int(df.duplicated().sum()),
        "sabit_kolonlar": [
            c for c in df.columns if df[c].nunique(dropna=False) <= 1
        ],
        "aykiri_deger_sayisi": aykiri,
        "aralik_disi_0_1": aralik_disi,
    }
