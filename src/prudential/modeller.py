"""Modeller: Perceptron (baseline), XGBoost (Optuna + CV), TabNet.

Üç eğitim fonksiyonu da aynı arayüze sahiptir:
    *_egit(x_tr, y_tr, x_te) -> (test_olasiliklari, bilgi_sozlugu)
Test kümesi yalnızca en sonda tahmin için kullanılır; ayar ve erken
durdurma için eğitim içinden ayrılan doğrulama kümesi kullanılır.
"""

from __future__ import annotations

import time

import numpy as np
import optuna
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from scipy.special import softmax
from sklearn.linear_model import Perceptron
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from prudential import config as cfg

optuna.logging.set_verbosity(optuna.logging.WARNING)

ACIKLAMA_ORNEK = 60  # Grafik 4'te gösterilen örnek bazlı açıklama satırı


def _cv() -> StratifiedKFold:
    return StratifiedKFold(
        cfg.CV_KATLAR, shuffle=True, random_state=cfg.RASTGELE
    )


def _dogrulama_ayir(x: pd.DataFrame, y: pd.Series):
    """Eğitim verisinden stratified doğrulama kümesi ayırır."""
    return train_test_split(
        x, y, test_size=cfg.VAL_ORANI, stratify=y, random_state=cfg.RASTGELE
    )


# --------------------------------------------------------------------------
# Model 1: Perceptron (baseline)
# --------------------------------------------------------------------------
def _perceptron(eta0: float) -> Perceptron:
    return Perceptron(
        eta0=eta0,
        penalty="l2",
        alpha=cfg.PERCEPTRON_ALPHA,
        max_iter=cfg.PERCEPTRON_ITER,
        tol=1e-4,
        class_weight="balanced",
        random_state=cfg.RASTGELE,
    )


def perceptron_egit(
    x_tr: pd.DataFrame, y_tr: pd.Series, x_te: pd.DataFrame
) -> tuple[np.ndarray, dict]:
    """Öğrenme oranı (eta0) ızgarası, 3-kat CV, ölçüt: macro-F1."""
    xa, ya = x_tr.to_numpy(), y_tr.to_numpy()
    kayit = []
    for eta0 in cfg.PERCEPTRON_ETA0:
        skor = []
        for tr, va in _cv().split(xa, ya):
            m = _perceptron(eta0).fit(xa[tr], ya[tr])
            skor.append(f1_score(ya[va], m.predict(xa[va]), average="macro"))
        kayit.append(
            {
                "eta0": eta0,
                "cv_f1_macro": np.mean(skor),
                "cv_std": np.std(skor),
            }
        )
    tablo = pd.DataFrame(kayit).sort_values("cv_f1_macro", ascending=False)
    tablo.to_csv(cfg.TABLO_DIR / "perceptron_arama.csv", index=False)

    en_eta0 = float(tablo.iloc[0]["eta0"])
    m = _perceptron(en_eta0).fit(xa, ya)
    skor = m.decision_function(x_te.to_numpy())
    # Perceptron olasılık vermez: ROC/PR için skorlar softmax ile
    # (kalibre OLMAYAN) olasılığa çevrilir.
    proba = softmax(skor / (skor.std() or 1.0), axis=1)
    return proba, {"en_iyi_eta0": en_eta0}


# --------------------------------------------------------------------------
# Model 2: XGBoost + Optuna (TPE) + stratified CV
# --------------------------------------------------------------------------
def _xgb(parametreler: dict, n_agac: int) -> XGBClassifier:
    return XGBClassifier(
        **parametreler,
        n_estimators=n_agac,
        early_stopping_rounds=cfg.XGB_ERKEN_DURDUR,
        tree_method="hist",
        objective="multi:softprob",
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=cfg.RASTGELE,
    )


def _xgb_arama_alani(trial: optuna.Trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 9),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.03, 0.3, log=True
        ),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
    }


def _xgb_cv(xs: pd.DataFrame, ys: pd.Series, p: dict) -> list[float]:
    """Verilen parametrelerle stratified K-kat CV macro-F1 skorları."""
    skor = []
    for tr, va in _cv().split(xs, ys):
        m = _xgb(p, cfg.XGB_ARAMA_AGAC)
        m.fit(
            xs.iloc[tr],
            ys.iloc[tr],
            sample_weight=compute_sample_weight("balanced", ys.iloc[tr]),
            eval_set=[(xs.iloc[va], ys.iloc[va])],
            verbose=False,
        )
        skor.append(
            f1_score(ys.iloc[va], m.predict(xs.iloc[va]), average="macro")
        )
    return skor


def _xgb_son_model(
    x_tr: pd.DataFrame, y_tr: pd.Series, p: dict
) -> XGBClassifier:
    """Tüm eğitim verisiyle (doğrulama ile erken durdurarak) son model."""
    x_a, x_v, y_a, y_v = _dogrulama_ayir(x_tr, y_tr)
    m = _xgb(p, cfg.XGB_FINAL_AGAC)
    m.fit(
        x_a,
        y_a,
        sample_weight=compute_sample_weight("balanced", y_a),
        eval_set=[(x_v, y_v)],
        verbose=False,
    )
    return m


def xgb_egit(
    x_tr: pd.DataFrame, y_tr: pd.Series, x_te: pd.DataFrame, y_te=None
) -> tuple[np.ndarray, dict]:
    """Optuna ile CV macro-F1'i en büyükleyen parametreleri bulur.

    Karşılaştırma için aynı CV ile varsayılan (ayarsız) XGBoost da
    değerlendirilir; y_te verilirse iki modelin test skoru da yazılır.
    """
    if len(x_tr) > cfg.OPTUNA_ORNEK:
        xs, _, ys, _ = train_test_split(
            x_tr,
            y_tr,
            train_size=cfg.OPTUNA_ORNEK,
            stratify=y_tr,
            random_state=cfg.RASTGELE,
        )
    else:  # veri zaten küçükse tamamı kullanılır (train_size=n hata verir)
        xs, ys = x_tr, y_tr

    def hedef(trial: optuna.Trial) -> float:
        skor = _xgb_cv(xs, ys, _xgb_arama_alani(trial))
        trial.set_user_attr("cv_std", float(np.std(skor)))
        return float(np.mean(skor))

    calisma = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg.RASTGELE),
    )
    calisma.optimize(hedef, n_trials=cfg.OPTUNA_DENEME)
    calisma.trials_dataframe().to_csv(
        cfg.TABLO_DIR / "optuna_denemeler.csv", index=False
    )

    # Ayar öncesi / sonrası karşılaştırması
    varsayilan_cv = _xgb_cv(xs, ys, {})
    m = _xgb_son_model(x_tr, y_tr, calisma.best_params)
    karsilastirma = [
        {
            "model": "XGBoost varsayılan (ayarsız)",
            "cv_f1_macro": np.mean(varsayilan_cv),
            "cv_std": np.std(varsayilan_cv),
        },
        {
            "model": "XGBoost Optuna ile ayarlı",
            "cv_f1_macro": calisma.best_value,
            "cv_std": calisma.best_trial.user_attrs["cv_std"],
        },
    ]
    if y_te is not None:
        m0 = _xgb_son_model(x_tr, y_tr, {})
        for satir, model in zip(karsilastirma, (m0, m)):
            satir["test_f1_macro"] = f1_score(
                y_te, model.predict(x_te), average="macro"
            )
    pd.DataFrame(karsilastirma).to_csv(
        cfg.TABLO_DIR / "xgb_ayar_oncesi_sonrasi.csv", index=False
    )

    bilgi = {
        "en_iyi_parametreler": calisma.best_params,
        "cv_f1_macro": calisma.best_value,
        "cv_std": calisma.best_trial.user_attrs["cv_std"],
        "onem_gain": m.get_booster().get_score(importance_type="gain"),
    }
    return m.predict_proba(x_te), bilgi


def hizli_xgb(
    x_tr: pd.DataFrame, y_tr: pd.Series, x_te: pd.DataFrame
) -> np.ndarray:
    """Sabit ayarlı hızlı XGBoost (MVI ve sentetik veri karşılaştırmaları
    için). Eğitimde eksik sınıf olsa bile (n, N_SINIF) olasılık döndürür."""
    sinif = np.sort(y_tr.unique())
    m = XGBClassifier(
        n_estimators=100 if cfg.HIZLI_MOD else 300,
        max_depth=6,
        learning_rate=0.1,
        n_jobs=-1,
        random_state=cfg.RASTGELE,
    )
    m.fit(x_tr, y_tr.map({c: i for i, c in enumerate(sinif)}))
    tam = np.zeros((len(x_te), cfg.N_SINIF))
    tam[:, sinif] = m.predict_proba(x_te)
    return tam


# --------------------------------------------------------------------------
# Model 3: TabNet (pytorch-tabnet), (n_d = n_a, n_steps) ızgarası
# --------------------------------------------------------------------------
def _tabnet(n_d: int, n_steps: int) -> TabNetClassifier:
    return TabNetClassifier(
        n_d=n_d,
        n_a=n_d,
        n_steps=n_steps,
        gamma=1.3,
        lambda_sparse=1e-3,
        optimizer_fn=torch.optim.Adam,
        optimizer_params={"lr": 2e-2},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        scheduler_params={"step_size": 10, "gamma": 0.9},
        mask_type="sparsemax",
        seed=cfg.RASTGELE,
        verbose=0,
    )


def tabnet_egit(
    x_tr: pd.DataFrame, y_tr: pd.Series, x_te: pd.DataFrame
) -> tuple[np.ndarray, dict]:
    """Izgaradaki her yapıyı eğitir; doğrulama macro-F1'i en iyi olanı seçer.

    Dönen bilgi: arama tablosu, kayıp geçmişleri, global önem ve dikkat
    (attention) maskeleri.
    """
    x_a, x_v, y_a, y_v = _dogrulama_ayir(x_tr, y_tr)
    xa, xv = x_a.to_numpy(np.float32), x_v.to_numpy(np.float32)
    ya, yv = y_a.to_numpy(np.int64), y_v.to_numpy(np.int64)
    izgara = cfg.TABNET_GRID[:2] if cfg.HIZLI_MOD else cfg.TABNET_GRID

    en_f1, en_clf, kayit, gecmisler = -1.0, None, [], {}
    for n_d, n_steps in izgara:
        t0 = time.time()
        clf = _tabnet(n_d, n_steps)
        clf.fit(
            xa,
            ya,
            eval_set=[(xv, yv)],
            eval_name=["val"],
            eval_metric=["balanced_accuracy"],
            max_epochs=cfg.TABNET_EPOCH,
            patience=cfg.TABNET_SABIR,
            batch_size=cfg.TABNET_BATCH,
            virtual_batch_size=cfg.TABNET_VIRTUAL_BATCH,
            weights=1,
            drop_last=False,
        )
        f1 = f1_score(yv, clf.predict(xv), average="macro")
        kayit.append(
            {
                "n_d=n_a": n_d,
                "n_steps": n_steps,
                "val_f1_macro": f1,
                "epoch": len(clf.history["loss"]),
                "sure_sn": round(time.time() - t0, 1),
            }
        )
        gecmisler[f"nd{n_d}_ns{n_steps}"] = {
            "loss": list(clf.history["loss"]),
            "val_bal_acc": list(clf.history["val_balanced_accuracy"]),
        }
        if f1 > en_f1:
            en_f1, en_clf = f1, clf
    pd.DataFrame(kayit).to_csv(cfg.TABLO_DIR / "tabnet_arama.csv", index=False)

    proba = en_clf.predict_proba(x_te.to_numpy(np.float32))
    alt = x_te.iloc[: cfg.MASK_ORNEK].to_numpy(np.float32)
    aciklama, maskeler = en_clf.explain(alt)
    bilgi = {
        "arama": kayit,
        "gecmisler": gecmisler,
        "global_onem": dict(zip(x_tr.columns, en_clf.feature_importances_)),
        "aciklama_ornek": aciklama[:ACIKLAMA_ORNEK],
        "adim_maske_ortalama": {
            int(k): v.mean(axis=0) for k, v in maskeler.items()
        },
    }
    return proba, bilgi
