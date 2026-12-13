"""Dengesiz çok sınıflı veri için metrik seti ve model karşılaştırma tablosu.

Öncelik: macro-F1, balanced accuracy, QWK, ROC-AUC (OvR macro),
PR-AUC (macro). Accuracy yalnızca bilgi için raporlanır.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from prudential import config as cfg


def metrikler(y: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """proba satırları 1'e toplanmalı, şekli (n, sınıf_sayısı)."""
    tahmin = proba.argmax(axis=1)
    y_bin = label_binarize(y, classes=np.arange(proba.shape[1]))
    return {
        "accuracy": accuracy_score(y, tahmin),
        "balanced_accuracy": balanced_accuracy_score(y, tahmin),
        "f1_macro": f1_score(y, tahmin, average="macro"),
        "f1_weighted": f1_score(y, tahmin, average="weighted"),
        "qwk": cohen_kappa_score(y, tahmin, weights="quadratic"),
        "roc_auc_ovr_macro": roc_auc_score(
            y, proba, multi_class="ovr", average="macro"
        ),
        "pr_auc_macro": average_precision_score(y_bin, proba, average="macro"),
    }


def metrik_tablosu(s: dict) -> pd.DataFrame:
    """tahminler.joblib içeriğinden karşılaştırma ve sınıf raporlarını
    yazar."""
    satirlar = []
    for ad, proba in s["proba"].items():
        satirlar.append(
            {
                "model": ad,
                **metrikler(s["y_test"], proba),
                "sure_sn": s["sure_sn"][ad],
            }
        )
    tablo = pd.DataFrame(satirlar).set_index("model")
    tablo.to_csv(cfg.TABLO_DIR / "model_karsilastirma.csv")
    (cfg.TABLO_DIR / "model_karsilastirma.md").write_text(
        tablo.round(4).to_markdown(), encoding="utf-8"
    )
    for ad, proba in s["proba"].items():
        rapor = classification_report(
            s["y_test"], proba.argmax(1), output_dict=True, zero_division=0
        )
        pd.DataFrame(rapor).T.to_csv(cfg.TABLO_DIR / f"sinif_raporu_{ad}.csv")
    return tablo
