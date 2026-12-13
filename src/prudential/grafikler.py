"""Ödevin 6 zorunlu grafiği.

    Grafik 1  eksiklik heatmap / dendrogram     -> eksiklik_grafikleri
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

ILK_N = 25  # Grafik 4'te gösterilen en önemli özellik sayısı


# --------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------
def y(tr: str, en: str) -> str:
    """Grafik yazısını GRAFIK_DIL ayarına göre seçer."""
    return en if cfg.GRAFIK_DIL == "en" else tr


def grafik_ayarla() -> None:
    """Ekransız (dosyaya) çizim için Agg arka ucunu seçer.

    Betiklerden çağrılır; notebook'ta çağrılmaz (satır içi grafik bozulur).
    """
    plt.switch_backend("Agg")


def _kaydet(fig, ad: str) -> None:
    fig.savefig(cfg.GRAFIK_DIR / ad, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Grafik 1: eksiklik örüntüsü (+ sınıf dağılımı)
# --------------------------------------------------------------------------
def eksiklik_grafikleri(df: pd.DataFrame) -> None:
    """Heatmap + dendrogram, eksiklik matrisi ve eksik oran çubuk grafiği."""
    import missingno as msno

    ozellik = df.drop(columns=[cfg.HEDEF])
    oran = ozellik.isna().mean()
    eksikli = oran[(oran > 0) & (oran < 1)].index.tolist()

    fig, eksenler = plt.subplots(1, 2, figsize=(18, 8))
    msno.heatmap(ozellik[eksikli], ax=eksenler[0], fontsize=8)
    eksenler[0].set_title(
        y("Eksiklik korelasyonu (heatmap)", "Nullity correlation (heatmap)")
    )
    msno.dendrogram(ozellik[eksikli], ax=eksenler[1], fontsize=8)
    eksenler[1].set_title(
        y("Eksiklik kümeleme (dendrogram)", "Nullity clustering (dendrogram)")
    )
    fig.tight_layout()
    _kaydet(fig, "grafik1_eksiklik_heatmap_dendrogram.png")

    ornek = ozellik[eksikli].sample(
        min(1000, len(ozellik)), random_state=cfg.RASTGELE
    )
    ax = msno.matrix(ornek, figsize=(14, 6), fontsize=8, sparkline=False)
    _kaydet(ax.figure, "grafik1b_eksiklik_matrix.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    oran[eksikli].sort_values().plot.barh(ax=ax)
    ax.set_xlabel(y("Eksik oranı", "Missing ratio"))
    ax.set_title(
        y("Eksik veri içeren özellikler", "Features with missing values")
    )
    fig.tight_layout()
    _kaydet(fig, "eksik_oran_bar.png")
    oran[eksikli].sort_values(ascending=False).to_csv(
        cfg.TABLO_DIR / "eksik_oranlari.csv", header=["eksik_orani"]
    )


def sinif_grafigi(df: pd.DataFrame) -> None:
    """Hedef değişkenin (Response) sınıf dağılımı."""
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x=df[cfg.HEDEF], ax=ax, color="#4c72b0")
    ax.set_xlabel(y("Response (risk sınıfı)", "Response (risk class)"))
    ax.set_ylabel(y("Adet", "Count"))
    fig.tight_layout()
    _kaydet(fig, "sinif_dagilimi.png")


# --------------------------------------------------------------------------
# Grafik 2-3: gerçek vs sentetik
# --------------------------------------------------------------------------
def grafik_kde(
    gercek: pd.DataFrame, sent_ct: pd.DataFrame, sent_sm: pd.DataFrame
) -> None:
    """Seçili özelliklerde gerçek, CTGAN ve SMOTENC dağılımlarını üst üste
    çizer."""
    ozellikler = [c for c in cfg.GORSEL_OZELLIKLER if c in gercek.columns]
    fig, eksenler = plt.subplots(2, 3, figsize=(15, 8))
    for ax, c in zip(eksenler.ravel(), ozellikler):
        sns.kdeplot(
            gercek[c],
            ax=ax,
            label=y("Gerçek", "Real"),
            color="black",
            warn_singular=False,
        )
        sns.kdeplot(
            sent_ct[c],
            ax=ax,
            label="CTGAN",
            color="#c44e52",
            warn_singular=False,
        )
        sns.kdeplot(
            sent_sm[c],
            ax=ax,
            label=y("SMOTENC (yeni)", "SMOTENC (new)"),
            color="#4c72b0",
            warn_singular=False,
        )
        ax.set_title(c)
    eksenler.ravel()[0].legend()
    fig.suptitle(
        y(
            "Gerçek vs Sentetik özellik dağılımları (KDE)",
            "Real vs synthetic feature distributions (KDE)",
        )
    )
    fig.tight_layout()
    _kaydet(fig, "grafik2_gercek_vs_sentetik_kde.png")


def grafik_korelasyon(farklar: dict[str, pd.DataFrame]) -> None:
    """Her yöntem için |Corr_gerçek - Corr_sentetik| ısı haritası."""
    fig, eksenler = plt.subplots(
        1, len(farklar), figsize=(7 * len(farklar), 6)
    )
    vmax = max(f.to_numpy().max() for f in farklar.values())
    etiket = y("|Corr_gerçek - Corr_sentetik|", "|Corr_real - Corr_synthetic|")
    for ax, (ad, f) in zip(np.atleast_1d(eksenler), farklar.items()):
        sns.heatmap(
            f,
            ax=ax,
            vmin=0,
            vmax=vmax,
            cmap="magma",
            xticklabels=False,
            yticklabels=False,
            cbar_kws={"label": etiket},
        )
        ax.set_title(ad)
    fig.tight_layout()
    _kaydet(fig, "grafik3_korelasyon_farki.png")


# --------------------------------------------------------------------------
# Grafik 4-6: modeller
# --------------------------------------------------------------------------
def grafik_maske_onem(s: dict) -> None:
    """Grafik 4 (TabNet maskeleri + XGBoost önemi) ve TabNet kayıp eğrisi."""
    kol = s["kolonlar"]
    tb, xg = s["bilgi"]["TabNet"], s["bilgi"]["XGBoost"]
    glob = pd.Series(tb["global_onem"]).sort_values(ascending=False)
    ust = glob.index[:ILK_N].tolist()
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
    n_ornek = len(ornek)

    fig, ax = plt.subplots(
        1, 3, figsize=(24, 8), gridspec_kw={"width_ratios": [1.2, 1.2, 1]}
    )
    sns.heatmap(
        adim,
        ax=ax[0],
        cmap="viridis",
        cbar_kws={"label": y("ort. maske ağırlığı", "mean mask weight")},
    )
    ax[0].set_title(
        y(
            f"TabNet adım maskeleri (ilk {ILK_N} özellik)",
            f"TabNet step masks (top {ILK_N} features)",
        )
    )
    sns.heatmap(
        ornek,
        ax=ax[1],
        cmap="viridis",
        yticklabels=False,
        cbar_kws={"label": y("örnek bazlı önem", "instance-wise importance")},
    )
    ax[1].set_title(
        y(
            f"TabNet örnek-bazlı açıklama ({n_ornek} örnek)",
            f"TabNet instance-wise explanation ({n_ornek} samples)",
        )
    )
    ax[1].set_ylabel(y("test örnekleri", "test samples"))
    gbdt.plot.barh(ax=ax[2], color="#4c72b0")
    ax[2].set_title(
        y(
            f"XGBoost önemi (gain, ilk {ILK_N})",
            f"XGBoost importance (gain, top {ILK_N})",
        )
    )
    fig.tight_layout()
    _kaydet(fig, "grafik4_tabnet_maske_ve_gbdt_onem.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for ad, g in tb["gecmisler"].items():
        ax.plot(g["loss"], label=ad)
    ax.set_xlabel("epoch")
    ax.set_ylabel(y("eğitim kaybı", "training loss"))
    ax.set_title(
        y(
            "TabNet kayıp eğrileri (n_d=n_a, n_steps)",
            "TabNet loss curves (n_d=n_a, n_steps)",
        )
    )
    ax.legend()
    fig.tight_layout()
    _kaydet(fig, "tabnet_kayip_egrisi.png")


def grafik_roc_pr(s: dict) -> None:
    """Grafik 5: tüm modellerin micro-ortalama ROC ve PR eğrileri."""
    y_bin = label_binarize(s["y_test"], classes=np.arange(cfg.N_SINIF))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for ad, proba in s["proba"].items():
        fpr, tpr, _ = roc_curve(y_bin.ravel(), proba.ravel())
        auc = roc_auc_score(y_bin, proba, average="micro")
        ax[0].plot(fpr, tpr, label=f"{ad} (micro AUC={auc:.3f})")
        p, r, _ = precision_recall_curve(y_bin.ravel(), proba.ravel())
        ap = average_precision_score(y_bin, proba, average="micro")
        ax[1].plot(r, p, label=f"{ad} (micro AP={ap:.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(
        xlabel="FPR",
        ylabel="TPR",
        title=y(
            "ROC (one-vs-rest, micro-ortalama)",
            "ROC (one-vs-rest, micro-average)",
        ),
    )
    ax[1].set(
        xlabel="Recall",
        ylabel="Precision",
        title=y(
            "Precision-Recall (micro-ortalama)",
            "Precision-Recall (micro-average)",
        ),
    )
    ax[0].legend(loc="lower right")
    ax[1].legend(loc="upper right")
    fig.tight_layout()
    _kaydet(fig, "grafik5_roc_pr.png")


def grafik_karisiklik(s: dict) -> None:
    """Grafik 6: modellerin normalize karışıklık matrisleri yan yana."""
    modeller = list(s["proba"])
    fig, ax = plt.subplots(
        1, len(modeller), figsize=(6.5 * len(modeller), 5.5)
    )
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
        a.set(
            title=ad,
            xlabel=y("Tahmin", "Predicted"),
            ylabel=y("Gerçek", "True"),
        )
    fig.tight_layout()
    _kaydet(fig, "grafik6_karisiklik_matrisi_grid.png")
