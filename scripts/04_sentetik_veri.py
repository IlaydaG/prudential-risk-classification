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

    kolonlar = sentetik.ctgan_kolonlari(ham, sayisal, kategorik)
    sent_sm, yukseltilen = sentetik.smotenc_uret(ornek, kategorik)
    sent_ct = sentetik.ctgan_uret(ornek, kolonlar, kategorik)
    sent_sm.to_csv(cfg.SENTETIK_DIR / "smotenc_yeni.csv.gz", index=False)
    sent_ct.to_csv(cfg.SENTETIK_DIR / "ctgan.csv.gz", index=False)

    # --- Sadakat ---
    sayisal_k = [c for c in kolonlar if c in sayisal]
    kat_k = [c for c in kolonlar if c in kategorik]
    corr_k = sentetik.korelasyon_kolonlari(ornek, kolonlar, sayisal, kategorik)
    # SMOTENC yalnızca çoğaltılan sınıfları üretir; referans da onlar
    ref_sm = ornek[ornek[cfg.HEDEF].isin(yukseltilen)]
    ozet, farklar = [], {}
    for ad, sent, ref in (
        ("SMOTENC", sent_sm, ref_sm),
        ("CTGAN", sent_ct, ornek),
    ):
        s_tablo = sentetik.sayisal_fidelity(ref, sent, sayisal_k)
        s_tablo.to_csv(
            cfg.TABLO_DIR / f"fidelity_{ad.lower()}_sayisal.csv", index=False
        )
        fark, skor = sentetik.korelasyon_farki(ref, sent, corr_k)
        etiket = grafikler.y("benzerlik", "similarity")
        farklar[f"{ad}: |ΔCorr| ({etiket}={skor:.3f})"] = fark
        ozet.append(
            {
                "yontem": ad,
                "referans_satir": len(ref),
                "sentetik_satir": len(sent),
                "ks_ortalama": s_tablo["ks_stat"].mean(),
                "ks_anlamsiz_orani(p>0.05)": float(
                    (s_tablo["ks_p"] > 0.05).mean()
                ),
                "wasserstein_ortalama": s_tablo["wasserstein_norm"].mean(),
                "kategorik_tvd_ortalama": sentetik.kategorik_tvd(
                    ref, sent, kat_k
                ),
                "korelasyon_benzerlik": skor,
            }
        )
    pd.DataFrame(ozet).to_csv(cfg.TABLO_DIR / "fidelity_ozet.csv", index=False)
    print(pd.DataFrame(ozet).T)

    # --- Fayda (TSTR / TRTR) ---
    fayda = sentetik.fayda_deneyleri(
        ornek, sent_ct, sent_sm, kolonlar, kategorik, sayisal, test
    )
    fayda.to_csv(cfg.TABLO_DIR / "sentetik_fayda_tstr_trtr.csv", index=False)
    print(fayda[["deney", "f1_macro", "qwk", "accuracy"]])

    grafikler.grafik_kde(ornek, sent_ct, sent_sm)
    grafikler.grafik_korelasyon(farklar)


if __name__ == "__main__":
    main()
