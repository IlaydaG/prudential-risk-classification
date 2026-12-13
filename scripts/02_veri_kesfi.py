"""Adım 2: ödev kısıtlarının doğrulanması, kalite kontrolü ve Grafik 1.

Üretir: tablolar/kisit_kontrol.json, tablolar/veri_kalitesi.json,
        tablolar/eksik_oranlari.csv, grafik1_*, sinif_dagilimi.png
"""

from __future__ import annotations

import json

from prudential import config as cfg
from prudential import grafikler, veri


def json_yaz(ad: str, icerik: dict) -> None:
    (cfg.TABLO_DIR / ad).write_text(
        json.dumps(icerik, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    cfg.klasorleri_olustur()
    grafikler.grafik_ayarla()
    df = veri.yukle()
    sayisal, _ = veri.kolon_turleri(df)

    kisit = veri.kisit_kontrol(df)
    json_yaz("kisit_kontrol.json", kisit)
    for ad, gecti in kisit["kontrol"].items():
        print(f"[{'PASS' if gecti else 'FAIL'}] {ad}")
    ozet = {k: v for k, v in kisit.items() if k != "kontrol"}
    print(json.dumps(ozet, indent=2, ensure_ascii=False))

    kalite = veri.kalite_tablosu(df, sayisal)
    json_yaz("veri_kalitesi.json", kalite)
    print(
        "Yinelenen satır:",
        kalite["yinelenen_satir"],
        "| sabit kolon:",
        kalite["sabit_kolonlar"],
    )

    grafikler.eksiklik_grafikleri(df)
    grafikler.sinif_grafigi(df)
    print(f"Çıktılar: {cfg.CIKTI_DIR}")


if __name__ == "__main__":
    main()
