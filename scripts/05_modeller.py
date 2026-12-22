"""Adım 5: Perceptron, XGBoost (Optuna + CV) ve TabNet eğitimi.

Üretir: tablolar/{perceptron_arama,optuna_denemeler,tabnet_arama}.csv,
        tablolar/xgb_ayar_oncesi_sonrasi.csv,
        tahminler/tahminler.joblib
"""

from __future__ import annotations

import time

import joblib
import torch

from prudential import config as cfg
from prudential import metrikler, modeller

MODELLER = {
    "Perceptron": modeller.perceptron_egit,
    "XGBoost": modeller.xgb_egit,
    "TabNet": modeller.tabnet_egit,
}


def main() -> None:
    cfg.klasorleri_olustur()
    torch.manual_seed(cfg.RASTGELE)
    v = joblib.load(cfg.ISLENMIS_DIR / "islenmis.joblib")
    x_tr, x_te = v["x_train"], v["x_test"]
    y_tr, y_te = v["y_train"], v["y_test"]

    sonuc: dict = {
        "y_test": y_te.to_numpy(),
        "kolonlar": list(x_tr.columns),
        "proba": {},
        "bilgi": {},
        "sure_sn": {},
    }
    for ad, egit in MODELLER.items():
        t0 = time.time()
        print(f"== {ad} eğitiliyor ==")
        ek = {"y_te": y_te} if ad == "XGBoost" else {}  # ayar öncesi/sonrası
        sonuc["proba"][ad], sonuc["bilgi"][ad] = egit(x_tr, y_tr, x_te, **ek)
        sonuc["sure_sn"][ad] = round(time.time() - t0, 1)
        print(ad, metrikler.metrikler(sonuc["y_test"], sonuc["proba"][ad]))

    yol = cfg.TAHMIN_DIR / "tahminler.joblib"
    joblib.dump(sonuc, yol)
    print("Kaydedildi:", yol)


if __name__ == "__main__":
    main()
