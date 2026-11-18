"""Nyilvános kutatási adatok letöltése, az eredeti ellenőrzőösszeg vizsgálatával."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "raw" / "Nazario_5.csv"
RECORD_URL = "https://zenodo.org/records/8339691"
DOWNLOAD_URL = "https://zenodo.org/api/records/8339691/files/Nazario_5.csv/content"
EXPECTED_MD5 = "45db8330ea4aabbf72f5199949ae03e5"


def checksum(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_FILE.exists() or checksum(DATA_FILE, "md5") != EXPECTED_MD5:
        temporary = DATA_FILE.with_suffix(".csv.part")
        print("A Nazario_5.csv kutatási adathalmaz letöltése...")
        request = Request(DOWNLOAD_URL, headers={"User-Agent": "BSc-phishing-prototype/1.0"})
        try:
            with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
                size = 0
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    size += len(chunk)
                    if size > 50 * 1024 * 1024:
                        raise ValueError("A letöltött fájl váratlanul nagy.")
                    output.write(chunk)
            if checksum(temporary, "md5") != EXPECTED_MD5:
                raise ValueError("Eltérő ellenőrzőösszeg: a letöltés nem az elvárt adathalmaz.")
            temporary.replace(DATA_FILE)
        finally:
            temporary.unlink(missing_ok=True)
    metadata = {
        "title": "Phishing Email Curated Datasets",
        "creator_as_listed_on_zenodo": "Arifa Islam, Champa",
        "record_url": RECORD_URL,
        "doi": "10.5281/zenodo.8339691",
        "download_url": DOWNLOAD_URL,
        "filename": DATA_FILE.name,
        "license": "CC-BY-4.0",
        "license_verified_from": "https://zenodo.org/api/records/8339691",
        "expected_md5": EXPECTED_MD5,
        "actual_md5": checksum(DATA_FILE, "md5"),
        "sha256": checksum(DATA_FILE),
        "size_bytes": DATA_FILE.stat().st_size,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (ROOT / "data" / "source.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Az adathalmaz elérhető, az ellenőrzőösszege megfelelő: {DATA_FILE.name}")


if __name__ == "__main__":
    main()
