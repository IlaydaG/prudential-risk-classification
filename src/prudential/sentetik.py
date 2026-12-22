"""Sentetik veri: SMOTENC (interpolasyon) ve CTGAN (koşullu GAN).

Sadakat: KS testi, Wasserstein mesafesi ve korelasyon benzerliği.
Fayda: TRTR, TSTR ve gerçek + sentetik deneyleri.
Tüm sentetik satırlar gerçek eğitim verisinden fit edilen üreticilerden
gelir. Test kümesi üreticilere ASLA verilmez.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.model_selection import train_test_split

from prudential import config as cfg
from prudential.metrikler import metrikler
from prudential.modeller import hizli_xgb
from prudential.onisleme import Donusturucu


# --------------------------------------------------------------------------
# Girdi hazırlığı
# --------------------------------------------------------------------------
def ham_ve_test_yukle() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """islenmis.joblib'den hedefli (doldurulmuş) eğitim ve test tabloları."""
    v = joblib.load(cfg.ISLENMIS_DIR / "islenmis.joblib")
    ham = v["ham_train"].copy()
    ham[cfg.HEDEF] = v["y_train"].to_numpy()
    test = v["ham_test"].copy()
    test[cfg.HEDEF] = v["y_test"].to_numpy()
    return v, ham, test


def uretici_ornegi(ham: pd.DataFrame) -> pd.DataFrame:
    """Üreticilerin eğitileceği stratified örneklem (sabit tohum)."""
    n = min(cfg.SENT_ORNEK, len(ham))
    ornek, _ = train_test_split(
        ham, train_size=n, stratify=ham[cfg.HEDEF], random_state=cfg.RASTGELE
    )
    return ornek


# --------------------------------------------------------------------------
# Üretim
# --------------------------------------------------------------------------
def smotenc_uret(
    ornek: pd.DataFrame, kategorik: list[str]
) -> tuple[pd.DataFrame, list[int]]:
    """Yalnızca YENİ sentetik satırları ve çoğaltılan sınıfları döndürür."""
    x, y = ornek.drop(columns=[cfg.HEDEF]), ornek[cfg.HEDEF]
    sayim = y.value_counts()
    hedef_adet = int(sayim.max() * cfg.SMOTE_HEDEF_ORAN)
    strateji = {int(c): hedef_adet for c, n in sayim.items() if n < hedef_adet}
    sm = SMOTENC(
        categorical_features=[c in kategorik for c in x.columns],
        sampling_strategy=strateji,
        random_state=cfg.RASTGELE,
    )
    x_res, y_res = sm.fit_resample(x, y)
    # imblearn orijinal satırları başa, sentetikleri sona koyar
    yeni = pd.DataFrame(x_res, columns=x.columns).iloc[len(x) :].copy()
    yeni[cfg.HEDEF] = np.asarray(y_res)[len(x) :]
    return yeni, list(strateji)


def ctgan_uret(ornek: pd.DataFrame, kategorik: list[str]) -> pd.DataFrame:
    """CTGAN'ı örneklem üzerinde eğitir ve aynı sayıda satır üretir."""
    from ctgan import CTGAN

    model = CTGAN(epochs=cfg.CTGAN_EPOCH, batch_size=500, verbose=True)
    model.fit(ornek, discrete_columns=kategorik + [cfg.HEDEF])
    sent = model.sample(len(ornek))
    sent[cfg.HEDEF] = sent[cfg.HEDEF].astype("int64")
    return sent


# --------------------------------------------------------------------------
# İstatistiksel sadakat
# --------------------------------------------------------------------------
def sayisal_fidelity(
    gercek: pd.DataFrame, sent: pd.DataFrame, kolonlar: list[str]
) -> pd.DataFrame:
    """Kolon bazında KS istatistiği/p-değeri ve normalize Wasserstein."""
    satirlar = []
    for c in kolonlar:
        g, s = gercek[c].to_numpy(float), sent[c].to_numpy(float)
        sd = g.std() or 1.0  # sabit kolonda sıfıra bölme olmasın
        ks = ks_2samp(g, s)
        satirlar.append(
            {
                "kolon": c,
                "ks_stat": ks.statistic,
                "ks_p": ks.pvalue,
                "wasserstein_norm": wasserstein_distance(g / sd, s / sd),
            }
        )
    return pd.DataFrame(satirlar)


def korelasyon_farki(
    gercek: pd.DataFrame, sent: pd.DataFrame, kolonlar: list[str]
) -> tuple[pd.DataFrame, float]:
    """|Corr_gerçek - Corr_sentetik| matrisi ve 1 - ortalama fark skoru."""
    fark = (gercek[kolonlar].corr() - sent[kolonlar].corr()).abs().fillna(0)
    ust = fark.to_numpy()[np.triu_indices(len(kolonlar), k=1)]
    return fark, float(1.0 - ust.mean())


# --------------------------------------------------------------------------
# Makine öğrenmesi faydası (TRTR / TSTR)
# --------------------------------------------------------------------------
def fayda_deneyleri(
    ornek: pd.DataFrame,
    sent_ct: pd.DataFrame,
    sent_sm: pd.DataFrame,
    sayisal: list[str],
    kategorik: list[str],
    test: pd.DataFrame,
) -> pd.DataFrame:
    """TRTR / TSTR / gerçek + sentetik; hepsi aynı gerçek test kümesinde.

    Dönüştürücü yalnızca gerçek örnekleme fit edilir.
    """
    don = Donusturucu(sayisal, kategorik).fit(ornek)
    x_te = don.transform(test)
    y_te = test[cfg.HEDEF].to_numpy()
    kume = {
        "TRTR (gerçek -> gerçek)": ornek,
        "TSTR (CTGAN -> gerçek)": sent_ct,
        "Gerçek + SMOTENC -> gerçek": pd.concat([ornek, sent_sm]),
        "Gerçek + CTGAN -> gerçek": pd.concat([ornek, sent_ct]),
    }
    satirlar = []
    for ad, d in kume.items():
        proba = hizli_xgb(don.transform(d), d[cfg.HEDEF], x_te)
        satirlar.append(
            {"deney": ad, "egitim_satiri": len(d), **metrikler(y_te, proba)}
        )
    return pd.DataFrame(satirlar)
