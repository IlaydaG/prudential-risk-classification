"""6 zorunlu grafiği KAYITLI çıktılardan yeniden çizer.

Model eğitmez, CTGAN'ı yeniden çalıştırmaz. 02-06 adımları en az bir kez
çalışmış olmalıdır.

İngilizce grafikler için (PowerShell):
    $env:GRAFIK_DIL = "en"; python scripts/grafikleri_ciz.py
(çıktı: cikti/grafikler_en/)
"""

from __future__ import annotations

import joblib
import pandas as pd

from prudential import config as cfg
from prudential import grafikler, sentetik, veri


def sentetik_grafikleri() -> None:
    """04'teki örneklemi aynı tohumla kurar, kayıtlı sentetik satırlarla
    Grafik 2-3'ü çizer."""
    v, ham, _ = sentetik.ham_ve_test_yukle()
    ornek = sentetik.uretici_ornegi(ham)
    sent_sm = pd.read_csv(cfg.SENTETIK_DIR / "smotenc_yeni.csv.gz")
    sent_ct = pd.read_csv(cfg.SENTETIK_DIR / "ctgan.csv.gz")
    kolonlar = sentetik.ctgan_kolonlari(ham, v["sayisal"], v["kategorik"])
    corr_k = sentetik.korelasyon_kolonlari(
        ornek, kolonlar, v["sayisal"], v["kategorik"]
    )
    ref_sm = ornek[ornek[cfg.HEDEF].isin(sent_sm[cfg.HEDEF].unique())]
    farklar = {}
    for ad, sent, ref in (
        ("SMOTENC", sent_sm, ref_sm),
        ("CTGAN", sent_ct, ornek),
    ):
        fark, skor = sentetik.korelasyon_farki(ref, sent, corr_k)
        etiket = grafikler.y("benzerlik", "similarity")
        farklar[f"{ad}: |ΔCorr| ({etiket}={skor:.3f})"] = fark
    grafikler.grafik_kde(ornek, sent_ct, sent_sm)
    grafikler.grafik_korelasyon(farklar)


def main() -> None:
    cfg.klasorleri_olustur()
    grafikler.grafik_ayarla()
    grafikler.eksiklik_grafikleri(veri.yukle())
    sentetik_grafikleri()
    s = joblib.load(cfg.TAHMIN_DIR / "tahminler.joblib")
    grafikler.grafik_maske_onem(s)
    grafikler.grafik_roc_pr(s)
    grafikler.grafik_karisiklik(s)
    print("Grafikler:", cfg.GRAFIK_DIR)


if __name__ == "__main__":
    main()
