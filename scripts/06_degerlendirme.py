"""Adım 6: metrik tablosu ve Grafik 4 (maske + önem), 5 (ROC/PR), 6 (CM).

Üretir: tablolar/model_karsilastirma.{csv,md}, tablolar/sinif_raporu_*.csv,
        grafik4_*, grafik5_*, grafik6_*, tabnet_kayip_egrisi.png
"""

from __future__ import annotations

import joblib

from prudential import config as cfg
from prudential import grafikler, metrikler


def main() -> None:
    cfg.klasorleri_olustur()
    grafikler.grafik_ayarla()
    s = joblib.load(cfg.TAHMIN_DIR / "tahminler.joblib")
    print(metrikler.metrik_tablosu(s).round(4).T)
    grafikler.grafik_maske_onem(s)
    grafikler.grafik_roc_pr(s)
    grafikler.grafik_karisiklik(s)
    print("Grafikler:", cfg.GRAFIK_DIR)


if __name__ == "__main__":
    main()
