"""Download official Keras timeseries examples and datasets idempotently."""

from __future__ import annotations

import argparse
from pathlib import Path
import urllib.request
import zipfile


ROOT_DIR = Path(__file__).resolve().parent.parent

KERAS_FILES: dict[str, str] = {
    "reference/keras_official/timeseries_classification_transformer.py": (
        "https://raw.githubusercontent.com/keras-team/keras-io/master/"
        "examples/timeseries/timeseries_classification_transformer.py"
    ),
    "reference/keras_official/timeseries_classification_transformer.ipynb": (
        "https://raw.githubusercontent.com/keras-team/keras-io/master/"
        "examples/timeseries/ipynb/timeseries_classification_transformer.ipynb"
    ),
    "reference/keras_official/timeseries_weather_forecasting.py": (
        "https://raw.githubusercontent.com/keras-team/keras-io/master/"
        "examples/timeseries/timeseries_weather_forecasting.py"
    ),
    "reference/keras_official/timeseries_weather_forecasting.ipynb": (
        "https://raw.githubusercontent.com/keras-team/keras-io/master/"
        "examples/timeseries/ipynb/timeseries_weather_forecasting.ipynb"
    ),
}

FORDA_FILES: dict[str, str] = {
    "data/ford_a/FordA_TRAIN.tsv": (
        "https://raw.githubusercontent.com/hfawaz/cd-diagram/master/"
        "FordA/FordA_TRAIN.tsv"
    ),
    "data/ford_a/FordA_TEST.tsv": (
        "https://raw.githubusercontent.com/hfawaz/cd-diagram/master/"
        "FordA/FordA_TEST.tsv"
    ),
}

JENA_ZIP_URL = (
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
    "jena_climate_2009_2016.csv.zip"
)
JENA_DIR = ROOT_DIR / "data/jena_climate"
JENA_CSV = JENA_DIR / "jena_climate_2009_2016.csv"
JENA_ZIP = JENA_DIR / "jena_climate_2009_2016.csv.zip"


def download_file(url: str, dest: Path, force: bool = False) -> None:
    """Download ``url`` to ``dest`` unless it already exists and is non-empty."""
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[skip] {dest.relative_to(ROOT_DIR)} ({dest.stat().st_size:,} bytes)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    print(f"[fetch] {url} -> {dest.relative_to(ROOT_DIR)}")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "cmpe401-resource-fetcher/1.0"},
    )
    with urllib.request.urlopen(request, timeout=120) as response, tmp_path.open("wb") as out:
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    tmp_path.replace(dest)
    print(f"[ok]   {dest.relative_to(ROOT_DIR)} ({dest.stat().st_size:,} bytes)")


def fetch_jena(force: bool = False) -> None:
    """Download and extract the Jena Climate CSV, removing the archive afterward."""
    if JENA_CSV.exists() and JENA_CSV.stat().st_size > 0 and not force:
        print(f"[skip] {JENA_CSV.relative_to(ROOT_DIR)} ({JENA_CSV.stat().st_size:,} bytes)")
        return

    download_file(JENA_ZIP_URL, JENA_ZIP, force=force)
    print(f"[unzip] {JENA_ZIP.relative_to(ROOT_DIR)} -> {JENA_DIR.relative_to(ROOT_DIR)}")
    with zipfile.ZipFile(JENA_ZIP, "r") as zf:
        zf.extractall(JENA_DIR)
    if JENA_ZIP.exists():
        JENA_ZIP.unlink()
    if not JENA_CSV.exists() or JENA_CSV.stat().st_size == 0:
        raise FileNotFoundError(f"Expected extracted CSV missing: {JENA_CSV}")
    print(f"[ok]   {JENA_CSV.relative_to(ROOT_DIR)} ({JENA_CSV.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch official Keras examples and benchmark datasets."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    args = parser.parse_args()

    for rel_path, url in {**KERAS_FILES, **FORDA_FILES}.items():
        download_file(url, ROOT_DIR / rel_path, force=args.force)

    fetch_jena(force=args.force)
    print("All resources verified.")


if __name__ == "__main__":
    main()
