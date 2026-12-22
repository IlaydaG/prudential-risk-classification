"""Eksik veri doldurma (MVI), kategorik kodlama ve ölçekleme.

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
from sklearn.model_selection import train_test_split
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


def doldur(
    x: pd.DataFrame, mvi: MviModeli, sayisal: list[str]
) -> pd.DataFrame:
    """Sayısal kolonlardaki eksikleri fit edilmiş MVI modeliyle doldurur."""
    out = x.copy()
    out[sayisal] = mvi.transform(x[sayisal])
    return out


def mvi_model_etkisi(
    x_tr: pd.DataFrame,
    y_tr: pd.Series,
    sayisal: list[str],
    kategorik: list[str],
) -> pd.DataFrame:
    """Doldurma yönteminin model başarısına etkisi.

    Eğitim verisinden bir örneklem alınır, içinden doğrulama kümesi
    ayrılır; her yöntemle doldurulmuş veriyle aynı hızlı XGBoost eğitilip
    doğrulama kümesinde ölçülür. "ham" satırında eksikler doldurulmaz
    (XGBoost NaN değerleri kendisi işleyebilir). Test kümesi kullanılmaz.
    """
    from prudential.metrikler import metrikler
    from prudential.modeller import hizli_xgb

    n = min(cfg.MVI_ETKI_ORNEK, len(x_tr))
    xs, _, ys, _ = (
        train_test_split(
            x_tr, y_tr, train_size=n, stratify=y_tr, random_state=cfg.RASTGELE
        )
        if n < len(x_tr)
        else (x_tr, None, y_tr, None)
    )
    x_a, x_v, y_a, y_v = train_test_split(
        xs,
        ys,
        test_size=cfg.VAL_ORANI,
        stratify=ys,
        random_state=cfg.RASTGELE,
    )
    satirlar = []
    for yontem in ("ham",) + MviModeli.YONTEMLER:
        if yontem == "ham":
            a, v = x_a, x_v
        else:
            mvi = MviModeli(yontem).fit(x_a[sayisal])
            a, v = doldur(x_a, mvi, sayisal), doldur(x_v, mvi, sayisal)
        don = Donusturucu(sayisal, kategorik).fit(a)
        proba = hizli_xgb(don.transform(a), y_a, don.transform(v))
        satirlar.append({"yontem": yontem, **metrikler(y_v.to_numpy(), proba)})
    return pd.DataFrame(satirlar).set_index("yontem")


# --------------------------------------------------------------------------
# Kategorik kodlama + ölçekleme
# --------------------------------------------------------------------------
class Donusturucu:
    """Kategorik kodlama + ölçekleme. Yalnızca eğitim verisine fit edilir.

    - 2 seviyeli kategorik kolon: olduğu gibi (0/1)
    - daha çok seviyeli kategorik kolon: one-hot
    - sayısal kolonlar: RobustScaler (aykırı değerlere dayanıklı)
    """

    def __init__(self, sayisal: list[str], kategorik: list[str]) -> None:
        self.sayisal = sayisal
        self.kategorik = kategorik

    def fit(self, df: pd.DataFrame) -> Donusturucu:
        self.ikili_: list[str] = []
        self.onehot_: dict[str, list[int]] = {}
        for c in self.kategorik:
            seviyeler = sorted(df[c].unique().tolist())
            if len(seviyeler) <= 2:
                self.ikili_.append(c)
            else:
                self.onehot_[c] = seviyeler
        self.scaler_ = RobustScaler().fit(df[self.sayisal])
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        olcekli = pd.DataFrame(
            self.scaler_.transform(df[self.sayisal]),
            columns=self.sayisal,
            index=df.index,
        )
        parcalar = [olcekli, df[self.ikili_].astype(float)]
        for c, seviyeler in self.onehot_.items():
            for s in seviyeler:
                parcalar.append((df[c] == s).astype(float).rename(f"{c}={s}"))
        return pd.concat(parcalar, axis=1).astype("float32")
