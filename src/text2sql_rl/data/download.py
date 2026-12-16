"""Download + extract Spider / BIRD into ${paths.data}.

Strategy (per dataset):
  1. If already extracted (marker files found) -> skip.
  2. If a zip exists in ${paths.data}/raw/ (manually uploaded to Drive) -> extract it.
  3. Otherwise try the URLs / Google-Drive ids listed in configs/base.yaml (data.sources).
Nested zips (BIRD ships dev_databases.zip inside dev.zip) are extracted recursively.

Usage:
    python -m text2sql_rl.data.download --config configs/base.yaml --datasets spider bird_dev
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

from text2sql_rl.utils.config import load_config
from text2sql_rl.utils.logging import get_logger

log = get_logger("download")

# marker file -> must exist somewhere under the extracted tree
MARKERS = {
    "spider": "train_spider.json",
    "bird_dev": "dev_tied_append.json|dev.json",
    "bird_train": "train.json",
}


def find_dir_with(root: Path, marker: str, require_subdir: str | None = None) -> Path | None:
    """Return the first directory under root containing any of the `|`-separated marker files."""
    if not root.exists():
        return None
    for name in marker.split("|"):
        for p in sorted(root.rglob(name)):
            if "__MACOSX" in p.parts:
                continue
            if require_subdir is None or (p.parent / require_subdir).exists():
                return p.parent
    return None


def extract_recursive(zip_path: Path, dest: Path) -> None:
    log.info(f"extracting {zip_path.name} -> {dest}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    for inner in list(dest.rglob("*.zip")):
        if "__MACOSX" in inner.parts:
            continue
        target = inner.parent
        with zipfile.ZipFile(inner) as zf:
            zf.extractall(target)
        inner.unlink()


def _download_url(url: str, out: Path) -> bool:
    try:
        log.info(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=60) as r, open(out, "wb") as f:
            shutil.copyfileobj(r, f)
        return zipfile.is_zipfile(out)
    except Exception as e:  # noqa: BLE001
        log.warning(f"  failed: {e}")
        return False


def _download_gdrive(file_id: str, out: Path) -> bool:
    try:
        import gdown  # preinstalled on Colab
    except ImportError:
        log.warning("gdown not installed; skip google-drive source")
        return False
    try:
        gdown.download(id=file_id, output=str(out), quiet=False)
        return out.exists() and zipfile.is_zipfile(out)
    except Exception as e:  # noqa: BLE001
        log.warning(f"  gdown failed: {e}")
        return False


def prepare(name: str, cfg: dict) -> Path:
    data_root = Path(cfg["paths"]["data"])
    target = data_root / name
    sub = "database" if name == "spider" else None
    found = find_dir_with(target, MARKERS[name], sub)
    if found:
        log.info(f"[{name}] already prepared at {found}")
        return found

    raw_dir = data_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    src = cfg["data"]["sources"][name]
    zip_path = raw_dir / src["filename"]

    if not (zip_path.exists() and zipfile.is_zipfile(zip_path)):
        ok = False
        for url in src.get("urls", []):
            if ok := _download_url(url, zip_path):
                break
        if not ok and src.get("gdrive_id"):
            ok = _download_gdrive(src["gdrive_id"], zip_path)
        if not ok:
            raise FileNotFoundError(
                f"[{name}] automatic download failed. Please download it manually and place the zip at "
                f"{zip_path} (see README 'Data' section), then rerun."
            )

    target.mkdir(parents=True, exist_ok=True)
    extract_recursive(zip_path, target)
    found = find_dir_with(target, MARKERS[name], sub)
    if not found:
        raise RuntimeError(f"[{name}] extracted but marker {MARKERS[name]} not found under {target}")
    log.info(f"[{name}] ready at {found}")
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--datasets", nargs="+", default=["spider", "bird_dev"], choices=list(MARKERS))
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    for name in args.datasets:
        prepare(name, cfg)


if __name__ == "__main__":
    main()
