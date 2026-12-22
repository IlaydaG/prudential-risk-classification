"""Adım 4: SMOTENC + CTGAN, sadakat ölçümü, TSTR/TRTR, Grafik 2-3.

Üretir: sentetik/*.csv.gz, tablolar/fidelity_*.csv,
        tablolar/sentetik_fayda_tstr_trtr.csv, grafik2_*, grafik3_*
"""

from __future__ import annotations

import pandas as pd

from prudential import config as cfg
from prudential import grafikler, sentetik


def main() -> None:
    cfg.klasorleri_olustur()
    grafikler.grafik_ayarla()
    v, ham, test = sentetik.ham_ve_test_yukle()
    sayisal, kategorik = v["sayisal"], v["kategorik"]

    ornek = sentetik.uretici_ornegi(ham)
    print(f"Üreticiler için gerçek eğitim örneklemi: {len(ornek)} satır")

    sent_sm, yukseltilen = sentetik.smotenc_uret(ornek, kategorik)
    sent_ct = sentetik.ctgan_uret(ornek, kategorik)
    sent_sm.to_csv(cfg.SENTETIK_DIR / "smotenc.csv.gz", index=False)
    sent_ct.to_csv(cfg.SENTETIK_DIR / "ctgan.csv.gz", index=False)

    # --- Sadakat (sayısal kolonlarda) ---
    # SMOTENC yalnızca çoğaltılan sınıfları üretir; referans da onlar
    ref_sm = ornek[ornek[cfg.HEDEF].isin(yukseltilen)]
    ozet, farklar = [], {}
    for ad, sent, ref in (
        ("SMOTENC", sent_sm, ref_sm),
        ("CTGAN", sent_ct, ornek),
    ):
        tablo = sentetik.sayisal_fidelity(ref, sent, sayisal)
        tablo.to_csv(cfg.TABLO_DIR / f"fidelity_{ad.lower()}.csv", index=False)
        fark, skor = sentetik.korelasyon_farki(ref, sent, sayisal)
        farklar[f"{ad} (korelasyon benzerliği = {skor:.3f})"] = fark
        ozet.append(
            {
                "yontem": ad,
                "sentetik_satir": len(sent),
                "ks_ortalama": tablo["ks_stat"].mean(),
                "wasserstein_ortalama": tablo["wasserstein_norm"].mean(),
                "korelasyon_benzerlik": skor,
            }
        )
    ozet = pd.DataFrame(ozet)
    ozet.to_csv(cfg.TABLO_DIR / "fidelity_ozet.csv", index=False)
    print(ozet)

    # --- Fayda (TSTR / TRTR) ---
    fayda = sentetik.fayda_deneyleri(
        ornek, sent_ct, sent_sm, sayisal, kategorik, test
    )
    fayda.to_csv(cfg.TABLO_DIR / "sentetik_fayda_tstr_trtr.csv", index=False)
    print(fayda[["deney", "f1_macro", "roc_auc_ovr_macro"]])

    grafikler.grafik_kde(ornek, sent_ct, sent_sm)
    grafikler.grafik_korelasyon(farklar)


if __name__ == "__main__":
    main()
