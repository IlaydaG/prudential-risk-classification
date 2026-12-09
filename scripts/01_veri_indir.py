"""Adım 1: Prudential veri setini indirir (yalnızca train.csv gerekir).

Yol 1 (otomatik): Kaggle CLI. Gereken: Kaggle hesabı, ~/.kaggle/kaggle.json
                  (API token) ve yarışma sayfasında kuralların kabulü.
Yol 2 (elle):     Tarayıcıdan indirip veri/train.csv olarak koyun.
Sentetik/uydurma veri ÜRETİLMEZ. Kimlik bilgisi koda yazılmaz; kaggle CLI
kendi dosyasından okur.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from prudential import config as cfg

BEKLENEN = cfg.TRAIN_DOSYA


def zip_den_cikar(zip_yolu: Path, hedef_dir: Path) -> None:
    """Yalnızca beklenen dosya adlarını, sabit adla çıkarır (yol gezinmesi
    yok)."""
    with zipfile.ZipFile(zip_yolu) as z:
        for ad in z.namelist():
            if Path(ad).name in (BEKLENEN, BEKLENEN + ".zip"):
                hedef = hedef_dir / Path(ad).name
                with z.open(ad) as kaynak, open(hedef, "wb") as cikis:
                    shutil.copyfileobj(kaynak, cikis)


def elle_notu() -> None:
    print(f"""
ELLE İNDİRME:
  1. https://www.kaggle.com/c/{cfg.KAGGLE_YARISMA}/data adresine girin
     (giriş + kural kabulü gerekir).
  2. train.csv.zip dosyasını indirip açın.
  3. Dosyayı şu yola koyun: {cfg.VERI_DIR / BEKLENEN}

ALTERNATİF KAYNAK (doğrulanmamış, erişilebilirlik kontrol edilmeli):
  - Kaggle'da kullanıcıların yüklediği 'Prudential Life Insurance' ayna
    veri setleri (sütun adları Product_Info_1 ... Medical_Keyword_48 ve
    Response olmalı; satır sayısı 59.381 olmalı).
  - OpenML'de 'Prudential' araması (varlığı doğrulanmadı).
  Alternatif kullanılırsa kısıt kontrolü (02_veri_kesfi.py) yeniden
  çalıştırılmalıdır.
""")


def main() -> int:
    cfg.klasorleri_olustur()
    hedef = cfg.VERI_DIR / BEKLENEN
    if hedef.exists():
        print(f"[OK] {hedef} zaten var, indirme atlandı.")
        return 0

    if shutil.which("kaggle") is None:
        print(
            "[!] 'kaggle' komutu yok. `pip install kaggle` ve API token "
            "kurun, ya da elle indirin:"
        )
        elle_notu()
        return 1

    komut = [
        "kaggle",
        "competitions",
        "download",
        "-c",
        cfg.KAGGLE_YARISMA,
        "-p",
        str(cfg.VERI_DIR),
    ]
    print("Çalıştırılıyor:", " ".join(komut))
    if subprocess.run(komut, check=False).returncode != 0:
        print(
            "[!] İndirme başarısız (token yok mu / yarışma kuralları "
            "kabul edilmedi mi?)."
        )
        elle_notu()
        return 1

    zip_yolu = cfg.VERI_DIR / f"{cfg.KAGGLE_YARISMA}.zip"
    if zip_yolu.exists():
        zip_den_cikar(zip_yolu, cfg.VERI_DIR)
    ic_zip = cfg.VERI_DIR / (BEKLENEN + ".zip")
    if ic_zip.exists() and not hedef.exists():
        zip_den_cikar(ic_zip, cfg.VERI_DIR)

    if not hedef.exists():
        print(f"[!] {BEKLENEN} çıkarılamadı. Elle kontrol edin.")
        return 1
    print(f"[OK] {hedef} hazır.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
