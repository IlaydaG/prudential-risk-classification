"""Eksik veri doldurma (MVI), eksiklik bayrakları, kodlama ve ölçekleme.

Sızıntı önlemi: imputer, kodlayıcı ve ölçekleyici yalnızca eğitim verisine
fit edilir; test verisine yalnızca transform uygulanır.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import RobustScaler

from prudential import config as cfg


# --------------------------------------------------------------------------
# Eksik veri doldurma: medyan (baz) vs KNN vs IterativeImputer (MICE)
# --------------------------------------------------------------------------
class MviModeli:
    """Standartlaştırılmış uzayda çalışan imputer sarmalayıcısı.

    KNN mesafesi ölçeğe duyarlı olduğu için doldurma z-puanı uzayında
    yapılır, sonra özgün ölçeğe geri dönülür.
    """

    YONTEMLER = ("medyan", "knn", "iterative")

    def __init__(self, yontem: str) -> None:
        if yontem not in self.YONTEMLER:
            raise ValueError(f"Bilinmeyen yöntem: {yontem}")
        self.yontem = yontem
        if yontem == "medyan":
            self.imp = SimpleImputer(
                strategy="median", keep_empty_features=True
            )
        elif yontem == "knn":
            self.imp = KNNImputer(
                n_neighbors=cfg.KNN_K, keep_empty_features=True
            )
        else:
            self.imp = IterativeImputer(
                estimator=BayesianRidge(),
                max_iter=cfg.MICE_ITER,
                random_state=cfg.RASTGELE,
                keep_empty_features=True,
            )

    def fit(self, df: pd.DataFrame) -> MviModeli:
        self.kolonlar_ = list(df.columns)
        self.mu_ = df.mean().fillna(0.0)
        self.sd_ = df.std().replace(0, 1.0).fillna(1.0)
        self.imp.fit(((df - self.mu_) / self.sd_).to_numpy())
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        z = (df[self.kolonlar_] - self.mu_) / self.sd_
        dolu = self.imp.transform(z.to_numpy())
        return pd.DataFrame(
            dolu * self.sd_.to_numpy() + self.mu_.to_numpy(),
            columns=self.kolonlar_,
            index=df.index,
        )


def mvi_karsilastir(df_sayisal: pd.DataFrame) -> pd.DataFrame:
    """Gözlenen değerlerin %10'unu gizleyip her yöntemin hatasını ölçer.

    RMSE ve MAE standart birimde (z-puanı) raporlanır.
    """
    rng = np.random.default_rng(cfg.RASTGELE)
    ornek = df_sayisal.sample(
        min(cfg.MVI_ORNEK, len(df_sayisal)), random_state=cfg.RASTGELE
    )
    mu = ornek.mean().fillna(0.0)
    sd = ornek.std().replace(0, 1.0).fillna(1.0)
    z = (ornek - mu) / sd
    gozlenen = z.notna().to_numpy()
    maske = (rng.random(z.shape) < cfg.MVI_MASKE_ORANI) & gozlenen
    gercek = z.to_numpy()[maske]
    maskeli = pd.DataFrame(
        np.where(maske, np.nan, z.to_numpy()), columns=z.columns
    )

    satirlar = []
    for yontem in MviModeli.YONTEMLER:
        t0 = time.time()
        m = MviModeli(yontem).fit(maskeli)
        dolu = m.transform(maskeli)
        tahmin = dolu.to_numpy()[maske]
        satirlar.append(
            {
                "yontem": yontem,
                "rmse_std_birim": float(
                    np.sqrt(np.mean((tahmin - gercek) ** 2))
                ),
                "mae_std_birim": float(np.mean(np.abs(tahmin - gercek))),
                "maskelenen_hucre": int(maske.sum()),
                "sure_sn": round(time.time() - t0, 1),
            }
        )
    return pd.DataFrame(satirlar).set_index("yontem")


def ham_hazirla(
    x: pd.DataFrame, mvi: MviModeli, sayisal: list[str], gosterge: list[str]
) -> pd.DataFrame:
    """MVI uygular ve '<kolon>_eksik' bayrak kolonlarını ekler.

    Bayraklar doldurma ÖNCESİ NaN'lardan üretilir.
    """
    out = x.copy()
    for g in gosterge:
        out[f"{g}_eksik"] = x[g].isna().astype("int64")
    out[sayisal] = mvi.transform(x[sayisal])
    return out


# --------------------------------------------------------------------------
# Kategorik kodlama + ölçekleme
# --------------------------------------------------------------------------
class Donusturucu:
    """Kategorik kodlama + ölçekleme. Yalnızca eğitim verisine fit edilir.

    - 2 seviyeli kolon: olduğu gibi (0/1)
    - <= MAX_ONEHOT seviye: one-hot
    - daha fazla seviye: frekans kodlama (eğitimdeki göreli sıklık)
    - sayısal + frekans kolonları: RobustScaler
    """

    def __init__(
        self,
        sayisal: list[str],
        kategorik: list[str],
        max_onehot: int = cfg.MAX_ONEHOT,
    ) -> None:
        self.sayisal = sayisal
        self.kategorik = kategorik
        self.max_onehot = max_onehot

    def _sayisal_blok(self, df: pd.DataFrame) -> pd.DataFrame:
        blok = df[self.sayisal_].astype(float).copy()
        for c, harita in self.frekans_.items():
            blok[f"{c}__frek"] = df[c].map(harita).fillna(0.0)
        return blok

    def fit(self, df: pd.DataFrame) -> Donusturucu:
        self.sayisal_ = [c for c in self.sayisal if c in df.columns]
        self.ikili_: list[str] = []
        self.onehot_: dict[str, list[int]] = {}
        self.frekans_: dict[str, dict[int, float]] = {}
        for c in (k for k in self.kategorik if k in df.columns):
            sayim = df[c].value_counts()
            if len(sayim) <= 2:
                self.ikili_.append(c)
            elif len(sayim) <= self.max_onehot:
                self.onehot_[c] = sorted(sayim.index.tolist())
            else:
                self.frekans_[c] = (sayim / len(df)).to_dict()
        self.scaler_ = RobustScaler().fit(self._sayisal_blok(df))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        blok = self._sayisal_blok(df)
        olcekli = pd.DataFrame(
            self.scaler_.transform(blok), columns=blok.columns, index=df.index
        )
        parcalar = [olcekli, df[self.ikili_].astype(float)]
        for c, seviyeler in self.onehot_.items():
            for s in seviyeler:
                parcalar.append((df[c] == s).astype(float).rename(f"{c}={s}"))
        return pd.concat(parcalar, axis=1).astype("float32")
