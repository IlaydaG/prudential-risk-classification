"""Sentetik veri: SMOTENC (interpolasyon) ve CTGAN (koşullu GAN).

Sadakat: KS testi, Wasserstein mesafesi, kategorik TVD, korelasyon
benzerliği. Fayda: TRTR, TSTR ve gerçek + sentetik deneyleri.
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
from xgboost import XGBClassifier

from prudential import config as cfg
from prudential.metrikler import metrikler
from prudential.onisleme import Donusturucu


# --------------------------------------------------------------------------
# Girdi hazırlığı (04 ve grafikleri_ciz aynı örneklemi kullanır)
# --------------------------------------------------------------------------
def ham_ve_test_yukle() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """islenmis.joblib'den hedefli ham eğitim ve test tablolarını kurar."""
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


def korelasyon_kolonlari(
    ornek: pd.DataFrame,
    kolonlar: list[str],
    sayisal: list[str],
    kategorik: list[str],
) -> list[str]:
    """Korelasyon karşılaştırması için sayısal + ikili kategorik kolonlar."""
    ikili = [c for c in kolonlar if c in kategorik and ornek[c].nunique() == 2]
    return [c for c in kolonlar if c in sayisal] + ikili


# --------------------------------------------------------------------------
# Üretim
# --------------------------------------------------------------------------
def ctgan_kolonlari(
    ham: pd.DataFrame, sayisal: list[str], kategorik: list[str]
) -> list[str]:
    """CTGAN'a verilecek kolonlar.

    Çok yüksek kardinaliteli kategorikler CTGAN'ı yavaşlattığı için
    dışarıda bırakılır.
    """
    uygun_kat = [
        c for c in kategorik if ham[c].nunique() <= cfg.CTGAN_MAX_SEVIYE
    ]
    return sayisal + uygun_kat


def smotenc_uret(
    ornek: pd.DataFrame, kategorik: list[str]
) -> tuple[pd.DataFrame, list[int]]:
    """Yalnızca YENİ sentetik satırları ve çoğaltılan sınıfları döndürür."""
    x, y = ornek.drop(columns=[cfg.HEDEF]), ornek[cfg.HEDEF]
    sayim = y.value_counts()
    hedef_adet = int(sayim.max() * cfg.SMOTE_HEDEF_ORAN)
    strateji = {int(c): hedef_adet for c, n in sayim.items() if n < hedef_adet}
    maske = [c in kategorik for c in x.columns]
    sm = SMOTENC(
        categorical_features=maske,
        sampling_strategy=strateji,
        k_neighbors=5,
        random_state=cfg.RASTGELE,
    )
    x_res, y_res = sm.fit_resample(x, y)
    x_res = pd.DataFrame(x_res, columns=x.columns)
    # imblearn orijinal satırları başa, sentetikleri sona koyar
    yeni = x_res.iloc[len(x) :].copy()
    yeni[cfg.HEDEF] = np.asarray(y_res)[len(x) :]
    for c in kategorik:
        yeni[c] = yeni[c].round().astype("int64")
    return yeni, list(strateji)


def ctgan_uret(
    ornek: pd.DataFrame, kolonlar: list[str], kategorik: list[str]
) -> pd.DataFrame:
    """CTGAN'ı örneklem üzerinde eğitir ve aynı sayıda satır üretir."""
    from ctgan import CTGAN

    kat = [c for c in kolonlar if c in kategorik] + [cfg.HEDEF]
    model = CTGAN(epochs=cfg.CTGAN_EPOCH, batch_size=500, verbose=True)
    model.fit(ornek[kolonlar + [cfg.HEDEF]], discrete_columns=kat)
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


def kategorik_tvd(
    gercek: pd.DataFrame, sent: pd.DataFrame, kolonlar: list[str]
) -> float:
    """Ortalama toplam varyasyon mesafesi (0 = aynı dağılım)."""
    mesafe = []
    for c in kolonlar:
        p = gercek[c].value_counts(normalize=True)
        q = sent[c].value_counts(normalize=True)
        mesafe.append(0.5 * p.sub(q, fill_value=0).abs().sum())
    return float(np.mean(mesafe))


def korelasyon_farki(
    gercek: pd.DataFrame, sent: pd.DataFrame, kolonlar: list[str]
) -> tuple[pd.DataFrame, float]:
    """|Corr_gerçek - Corr_sentetik| matrisi ve 1 - ortalama fark skoru."""
    corr_g = gercek[kolonlar].corr().fillna(0)
    corr_s = sent[kolonlar].corr().fillna(0)
    fark = (corr_g - corr_s).abs()
    ust = fark.to_numpy()[np.triu_indices(len(kolonlar), k=1)]
    return fark, float(1.0 - ust.mean())


# --------------------------------------------------------------------------
# Makine öğrenmesi faydası (TRTR / TSTR)
# --------------------------------------------------------------------------
def hizli_xgb(
    x_tr: pd.DataFrame, y_tr: pd.Series, x_te: pd.DataFrame
) -> np.ndarray:
    """Eğitimde eksik sınıf olsa bile (n, N_SINIF) olasılık döndürür."""
    sinif = np.sort(y_tr.unique())
    harita = {c: i for i, c in enumerate(sinif)}
    m = XGBClassifier(
        n_estimators=100 if cfg.HIZLI_MOD else 300,
        max_depth=6,
        learning_rate=0.1,
        tree_method="hist",
        objective="multi:softprob",
        n_jobs=-1,
        random_state=cfg.RASTGELE,
    )
    m.fit(x_tr, y_tr.map(harita))
    tam = np.zeros((len(x_te), cfg.N_SINIF))
    tam[:, sinif] = m.predict_proba(x_te)
    return tam


def fayda_deneyleri(
    ornek: pd.DataFrame,
    sent_ct: pd.DataFrame,
    sent_sm: pd.DataFrame,
    kolonlar: list[str],
    kategorik: list[str],
    sayisal: list[str],
    test: pd.DataFrame,
) -> pd.DataFrame:
    """TRTR / TSTR / augmentation; dönüştürücü yalnızca gerçeğe fit edilir."""
    kat = [c for c in kolonlar if c in kategorik]
    sayi = [c for c in kolonlar if c in sayisal]
    don = Donusturucu(sayi, kat).fit(ornek[kolonlar])
    x_te = don.transform(test[kolonlar])
    y_te = test[cfg.HEDEF].to_numpy()

    hepsi = kolonlar + [cfg.HEDEF]
    gercek = ornek[hepsi]
    kume = {
        "TRTR (gerçek -> gerçek)": gercek,
        "TSTR (CTGAN -> gerçek)": sent_ct[hepsi],
        "Gerçek + SMOTENC -> gerçek": pd.concat([gercek, sent_sm[hepsi]]),
        "Gerçek + CTGAN -> gerçek": pd.concat([gercek, sent_ct[hepsi]]),
    }
    satirlar = []
    for ad, d in kume.items():
        proba = hizli_xgb(don.transform(d[kolonlar]), d[cfg.HEDEF], x_te)
        satirlar.append(
            {"deney": ad, "egitim_satiri": len(d), **metrikler(y_te, proba)}
        )
    return pd.DataFrame(satirlar)
