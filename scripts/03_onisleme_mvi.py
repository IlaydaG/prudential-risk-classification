"""Adım 3: train/test ayrımı, MVI karşılaştırması, kodlama ve ölçekleme.

Sızıntı önlemi: ayrım EN BAŞTA yapılır; imputer, kodlayıcı ve ölçekleyici
yalnızca eğitim kısmına fit edilir, test kısmına yalnızca transform
uygulanır.

Üretir: tablolar/mvi_karsilastirma.csv, tablolar/mvi_model_etkisi.csv,
        islenmis/islenmis.joblib
"""

from __future__ import annotations

import joblib
from sklearn.model_selection import train_test_split

from prudential import config as cfg
from prudential import onisleme, veri


def main() -> None:
    cfg.klasorleri_olustur()
    df = veri.yukle()
    sayisal, kategorik = veri.kolon_turleri(df)
    x, y = df.drop(columns=[cfg.HEDEF]), df[cfg.HEDEF]

    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=cfg.TEST_ORANI, stratify=y, random_state=cfg.RASTGELE
    )
    print(f"Eğitim: {x_tr.shape}, test: {x_te.shape}")

    # 1) MVI karşılaştırması (yalnızca eğitim verisi üzerinde)
    tablo = onisleme.mvi_karsilastir(x_tr[sayisal])
    tablo.to_csv(cfg.TABLO_DIR / "mvi_karsilastirma.csv")
    print(tablo)
    secilen = tablo.loc[["knn", "iterative"], "rmse_std_birim"].idxmin()
    print(f"Seçilen gelişmiş MVI: {secilen}")
    etki = onisleme.mvi_model_etkisi(x_tr, y_tr, sayisal, kategorik)
    etki.to_csv(cfg.TABLO_DIR / "mvi_model_etkisi.csv")
    print(etki[["f1_macro", "roc_auc_ovr_macro"]])

    # 2) Seçilen yöntemle doldurma (eğitime fit)
    mvi = onisleme.MviModeli(secilen).fit(x_tr[sayisal])
    ham_tr = onisleme.doldur(x_tr, mvi, sayisal)
    ham_te = onisleme.doldur(x_te, mvi, sayisal)

    # 3) Kodlama + ölçekleme (eğitime fit)
    don = onisleme.Donusturucu(sayisal, kategorik).fit(ham_tr)
    xm_tr, xm_te = don.transform(ham_tr), don.transform(ham_te)
    print(f"Model matrisi: {xm_tr.shape[1]} kolon (ham özellik: {x.shape[1]})")

    yol = cfg.ISLENMIS_DIR / "islenmis.joblib"
    joblib.dump(
        {
            "x_train": xm_tr,
            "x_test": xm_te,
            "y_train": y_tr,
            "y_test": y_te,
            "ham_train": ham_tr,
            "ham_test": ham_te,
            "sayisal": sayisal,
            "kategorik": kategorik,
            "mvi_yontemi": secilen,
        },
        yol,
    )
    print("Kaydedildi:", yol)


if __name__ == "__main__":
    main()
