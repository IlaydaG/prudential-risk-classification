"""Veri yükleme, kolon türleri, ödev kısıt kontrolü ve kalite denetimi."""

from __future__ import annotations

import numpy as np
import pandas as pd

from prudential import config as cfg

# Prudential veri sözlüğüne göre sürekli / sayısal-kesikli kolonlar.
# Bunların dışındaki tüm özellikler kategorik (ya da ikili) kabul edilir.
SUREKLI = [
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
]
KESIKLI_SAYISAL = [
    "Medical_History_1",
    "Medical_History_10",
    "Medical_History_15",
    "Medical_History_24",
    "Medical_History_32",
]


def kolon_turleri(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(sayisal_kolonlar, kategorik_kolonlar) döndürür; hedef ve Id hariç."""
    ozellikler = [c for c in df.columns if c not in (cfg.HEDEF, cfg.ID_KOLON)]
    sayisal = [c for c in ozellikler if c in SUREKLI or c in KESIKLI_SAYISAL]
    kategorik = [c for c in ozellikler if c not in sayisal]
    return sayisal, kategorik


def nan_orani(df: pd.DataFrame) -> float:
    return float(df.isna().to_numpy().mean())


def yukle(enjekte: bool = True) -> pd.DataFrame:
    """train.csv'yi okur. Kategorikleri int koda çevirir (eksik = -1).

    Doğal eksiklik %5'in altındaysa, ödevin alt sınırı için sayısal
    kolonlara MCAR eksiklik enjekte edilir ve bu `df.attrs['nan_bilgi']`
    içinde kaydedilir.
    """
    yol = cfg.VERI_DIR / cfg.TRAIN_DOSYA
    if not yol.exists():
        raise FileNotFoundError(
            f"{yol} yok. Önce `python scripts/01_veri_indir.py` çalıştırın."
        )
    df = pd.read_csv(yol)
    if cfg.ID_KOLON in df.columns:
        df = df.drop(columns=[cfg.ID_KOLON])

    seviyeler = sorted(df["Product_Info_2"].dropna().unique())
    kodlar = {v: i for i, v in enumerate(seviyeler)}
    df["Product_Info_2"] = df["Product_Info_2"].map(kodlar)  # metin -> int

    sayisal, kategorik = kolon_turleri(df)
    df[kategorik] = df[kategorik].fillna(-1).astype("int64")
    df[cfg.HEDEF] = df[cfg.HEDEF].astype("int64")

    ozellikler = df.drop(columns=[cfg.HEDEF])
    dogal = nan_orani(ozellikler)
    bilgi = {
        "dogal_nan_orani": dogal,
        "enjekte_edildi": False,
        "enjekte_hucre": 0,
    }
    if enjekte and dogal < cfg.MIN_NAN_ORANI:
        rng = np.random.default_rng(cfg.RASTGELE)
        hedef = cfg.MIN_NAN_ORANI + 0.005
        gerekli = int(round((hedef - dogal) * ozellikler.size))
        deger = df[sayisal].to_numpy(dtype=float)
        adaylar = np.argwhere(~np.isnan(deger))
        secim = adaylar[rng.choice(len(adaylar), size=gerekli, replace=False)]
        deger[secim[:, 0], secim[:, 1]] = np.nan
        df[sayisal] = deger
        bilgi.update(enjekte_edildi=True, enjekte_hucre=gerekli)
    bilgi["son_nan_orani"] = nan_orani(df.drop(columns=[cfg.HEDEF]))
    df.attrs["nan_bilgi"] = bilgi
    return df


def kisit_kontrol(df: pd.DataFrame) -> dict:
    """Ödevin alt sınırlarını hesaplar (PASS/FAIL)."""
    sayisal, kategorik = kolon_turleri(df)
    n_ozellik = len(sayisal) + len(kategorik)
    sayim = df[cfg.HEDEF].value_counts()
    sonuc = {
        "satir": int(len(df)),
        "ozellik_sayisi": n_ozellik,
        "kategorik_sayisi": len(kategorik),
        "kategorik_oran": len(kategorik) / n_ozellik,
        "nan_orani": nan_orani(df.drop(columns=[cfg.HEDEF])),
        "nan_bilgi": df.attrs.get("nan_bilgi", {}),
        "sinif_sayisi": int(sayim.size),
        "sinif_dagilimi": {
            int(k): int(v) for k, v in sayim.sort_index().items()
        },
        "dengesizlik_orani_max_min": float(sayim.max() / sayim.min()),
    }
    sonuc["kontrol"] = {
        f"satir>={cfg.MIN_SATIR}": sonuc["satir"] >= cfg.MIN_SATIR,
        f"ozellik>={cfg.MIN_OZELLIK}": n_ozellik >= cfg.MIN_OZELLIK,
        f"kategorik_oran>={cfg.MIN_KATEGORIK_ORAN}": sonuc["kategorik_oran"]
        >= cfg.MIN_KATEGORIK_ORAN,
        f"nan_orani>={cfg.MIN_NAN_ORANI}": sonuc["nan_orani"]
        >= cfg.MIN_NAN_ORANI,
        f"sinif>={cfg.MIN_SINIF}": sonuc["sinif_sayisi"] >= cfg.MIN_SINIF,
    }
    return sonuc


def kalite_tablosu(df: pd.DataFrame, sayisal: list[str]) -> dict:
    """Yinelenen satır, IQR aykırı değer, aralık ihlali."""
    aykiri = {}
    for c in sayisal:
        s = df[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        alt, ust = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        aykiri[c] = {
            "aykiri_sayisi": int(((s < alt) | (s > ust)).sum()),
            "min": float(s.min()),
            "max": float(s.max()),
            # sürekli kolonlar [0, 1] aralığına normalize bekleniyor
            "aralik_disi_0_1": int(((s < 0) | (s > 1)).sum()),
        }
    return {
        "yinelenen_satir": int(df.duplicated().sum()),
        "sabit_kolonlar": [
            c for c in df.columns if df[c].nunique(dropna=False) <= 1
        ],
        "aykiri_degerler": aykiri,
    }
