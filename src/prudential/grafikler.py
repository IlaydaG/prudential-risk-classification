"""Ödevin 6 zorunlu grafiği (+ sınıf dağılımı).

    Grafik 1  eksiklik heatmap / dendrogram     -> eksiklik_grafigi
    Grafik 2  gerçek vs sentetik KDE            -> grafik_kde
    Grafik 3  korelasyon farkı matrisi          -> grafik_korelasyon
    Grafik 4  TabNet maskeleri + GBDT önemi     -> grafik_maske_onem
    Grafik 5  ROC ve Precision-Recall eğrileri  -> grafik_roc_pr
    Grafik 6  karışıklık matrisi ızgarası       -> grafik_karisiklik

Grafik 4-6 fonksiyonları `tahminler.joblib` içeriğini (sözlük `s`) alır.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from prudential import config as cfg

ILK_N = 20  # Grafik 4'te gösterilen en önemli özellik sayısı


def grafik_ayarla() -> None:
    """Ekransız (dosyaya) çizim için Agg arka ucunu seçer.

    Betiklerden çağrılır; notebook'ta çağrılmaz (satır içi grafik bozulur).
    """
    plt.switch_backend("Agg")


def _kaydet(fig, ad: str) -> None:
    fig.tight_layout()
    fig.savefig(cfg.GRAFIK_DIR / ad, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Grafik 1: eksiklik örüntüsü (+ sınıf dağılımı)
# --------------------------------------------------------------------------
def eksiklik_grafigi(df: pd.DataFrame) -> None:
    """Eksik değer içeren kolonlar için missingno heatmap ve dendrogram."""
    import missingno as msno

    ozellik = df.drop(columns=[cfg.HEDEF])
    oran = ozellik.isna().mean()
    eksikli = oran[oran > 0].index.tolist()

    fig, eksen = plt.subplots(1, 2, figsize=(16, 7))
    msno.heatmap(ozellik[eksikli], ax=eksen[0], fontsize=9)
    eksen[0].set_title("Eksiklik korelasyonu (heatmap)")
    msno.dendrogram(ozellik[eksikli], ax=eksen[1], fontsize=9)
    eksen[1].set_title("Eksiklik kümeleme (dendrogram)")
    _kaydet(fig, "grafik1_eksiklik_heatmap_dendrogram.png")
    oran[eksikli].sort_values(ascending=False).to_csv(
        cfg.TABLO_DIR / "eksik_oranlari.csv", header=["eksik_orani"]
    )


def sinif_grafigi(df: pd.DataFrame) -> None:
    """Hedef değişkenin (3 risk grubu) sınıf dağılımı."""
    sayim = df[cfg.HEDEF].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([cfg.SINIF_ETIKETLERI[i] for i in sayim.index], sayim.values)
    ax.set_ylabel("Başvuru sayısı")
    ax.set_title("Sınıf dağılımı")
    _kaydet(fig, "sinif_dagilimi.png")


# --------------------------------------------------------------------------
# Grafik 2-3: gerçek vs sentetik
# --------------------------------------------------------------------------
def grafik_kde(
    gercek: pd.DataFrame, sent_ct: pd.DataFrame, sent_sm: pd.DataFrame
) -> None:
    """Seçili özelliklerde gerçek, CTGAN ve SMOTENC dağılımları üst üste."""
    fig, eksenler = plt.subplots(2, 3, figsize=(15, 8))
    for ax, c in zip(eksenler.ravel(), cfg.GORSEL_OZELLIKLER):
        sns.kdeplot(gercek[c], ax=ax, label="Gerçek", color="black")
        sns.kdeplot(sent_ct[c], ax=ax, label="CTGAN", color="#c44e52")
        sns.kdeplot(sent_sm[c], ax=ax, label="SMOTENC", color="#4c72b0")
        ax.set_title(c)
    eksenler.ravel()[0].legend()
    fig.suptitle("Gerçek vs sentetik özellik dağılımları (KDE)")
    _kaydet(fig, "grafik2_gercek_vs_sentetik_kde.png")


def grafik_korelasyon(farklar: dict[str, pd.DataFrame]) -> None:
    """Her yöntem için |Corr_gerçek - Corr_sentetik| ısı haritası."""
    fig, eksenler = plt.subplots(
        1, len(farklar), figsize=(8 * len(farklar), 7)
    )
    vmax = max(f.to_numpy().max() for f in farklar.values())
    for ax, (ad, f) in zip(np.atleast_1d(eksenler), farklar.items()):
        sns.heatmap(
            f,
            ax=ax,
            vmin=0,
            vmax=vmax,
            cmap="magma",
            cbar_kws={"label": "|Corr_gerçek - Corr_sentetik|"},
        )
        ax.set_title(ad)
    _kaydet(fig, "grafik3_korelasyon_farki.png")


# --------------------------------------------------------------------------
# Grafik 4-6: modeller
# --------------------------------------------------------------------------
def grafik_maske_onem(s: dict) -> None:
    """Grafik 4 (TabNet maskeleri + XGBoost önemi) ve TabNet kayıp eğrisi."""
    kol = s["kolonlar"]
    tb, xg = s["bilgi"]["TabNet"], s["bilgi"]["XGBoost"]
    ust = (
        pd.Series(tb["global_onem"])
        .sort_values(ascending=False)
        .index[:ILK_N]
        .tolist()
    )
    idx = [kol.index(c) for c in ust]
    adim = pd.DataFrame(
        {
            f"adım {k + 1}": v[idx]
            for k, v in sorted(tb["adim_maske_ortalama"].items())
        },
        index=ust,
    ).T
    ornek = pd.DataFrame(tb["aciklama_ornek"][:, idx], columns=ust)
    gbdt = (
        pd.Series(xg["onem_gain"])
        .sort_values(ascending=False)
        .head(ILK_N)[::-1]
    )

    fig, ax = plt.subplots(
        1, 3, figsize=(24, 8), gridspec_kw={"width_ratios": [1.2, 1.2, 1]}
    )
    sns.heatmap(adim, ax=ax[0], cmap="viridis")
    ax[0].set_title(f"TabNet adım maskeleri (ilk {ILK_N} özellik)")
    sns.heatmap(ornek, ax=ax[1], cmap="viridis", yticklabels=False)
    ax[1].set_title(f"TabNet örnek bazlı maske ({len(ornek)} test örneği)")
    gbdt.plot.barh(ax=ax[2], color="#4c72b0")
    ax[2].set_title(f"XGBoost özellik önemi (gain, ilk {ILK_N})")
    _kaydet(fig, "grafik4_tabnet_maske_ve_gbdt_onem.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for ad, g in tb["gecmisler"].items():
        ax.plot(g["loss"], label=ad)
    ax.set(xlabel="epoch", ylabel="eğitim kaybı")
    ax.set_title("TabNet kayıp eğrileri (n_d=n_a, n_steps)")
    ax.legend()
    _kaydet(fig, "tabnet_kayip_egrisi.png")


def grafik_roc_pr(s: dict) -> None:
    """Grafik 5: tüm modellerin micro-ortalama ROC ve PR eğrileri."""
    y_bin = label_binarize(s["y_test"], classes=np.arange(cfg.N_SINIF))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for ad, proba in s["proba"].items():
        fpr, tpr, _ = roc_curve(y_bin.ravel(), proba.ravel())
        auc = roc_auc_score(y_bin, proba, average="micro")
        ax[0].plot(fpr, tpr, label=f"{ad} (AUC={auc:.3f})")
        p, r, _ = precision_recall_curve(y_bin.ravel(), proba.ravel())
        ap = average_precision_score(y_bin, proba, average="micro")
        ax[1].plot(r, p, label=f"{ad} (AP={ap:.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(xlabel="FPR", ylabel="TPR", title="ROC (micro-ortalama)")
    ax[1].set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision-Recall (micro-ortalama)",
    )
    ax[0].legend(loc="lower right")
    ax[1].legend(loc="upper right")
    _kaydet(fig, "grafik5_roc_pr.png")


def grafik_karisiklik(s: dict) -> None:
    """Grafik 6: modellerin normalize karışıklık matrisleri yan yana."""
    modeller = list(s["proba"])
    fig, ax = plt.subplots(1, len(modeller), figsize=(6 * len(modeller), 5))
    for a, ad in zip(np.atleast_1d(ax), modeller):
        cm = confusion_matrix(
            s["y_test"],
            s["proba"][ad].argmax(1),
            labels=np.arange(cfg.N_SINIF),
            normalize="true",
        )
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmin=0,
            vmax=1,
            cbar=False,
            xticklabels=cfg.SINIF_ETIKETLERI,
            yticklabels=cfg.SINIF_ETIKETLERI,
            ax=a,
        )
        a.set(title=ad, xlabel="Tahmin", ylabel="Gerçek")
    _kaydet(fig, "grafik6_karisiklik_matrisi_grid.png")
