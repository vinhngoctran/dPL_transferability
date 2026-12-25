"""Download the large files that are stored as release assets instead of in Git.

Example: python src/download_data.py                  (all files, about 2.6 GB)
         python src/download_data.py SC_A3 SC_base    (selected files)
         python src/download_data.py --list
"""

import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

from common import ROOT, sha256

MANIFEST = ROOT / "input/large_files.json"


def is_complete(entry):
    """Check whether the files of one asset are in place with the expected hashes."""
    return all(
        (ROOT / name).is_file() and sha256(ROOT / name) == digest
        for name, digest in entry["files"].items()
    )


def fetch(url, target, local_folder=None):
    """Copy an asset from a local folder or download it."""
    if local_folder:
        shutil.copyfile(Path(local_folder) / target.name, target)
        return
    with urllib.request.urlopen(url) as response, target.open("wb") as stream:
        shutil.copyfileobj(response, stream, length=8 * 1024 * 1024)


def install(entry, base_url, local_folder=None):
    """Fetch one asset, check it and move its files into place."""
    temporary = ROOT / "input" / ".download"
    temporary.mkdir(exist_ok=True)
    asset = temporary / entry["asset"]
    fetch(f"{base_url}/{entry['asset']}", asset, local_folder)
    if sha256(asset) != entry["sha256"]:
        raise RuntimeError(f"{entry['asset']} is incomplete or changed; run the download again")
    names = list(entry["files"])
    for name in names:
        (ROOT / name).parent.mkdir(parents=True, exist_ok=True)
    if asset.suffix == ".zip":
        with zipfile.ZipFile(asset) as archive:
            for name in names:  # only the listed files are extracted
                with archive.open(name) as source, (ROOT / name).open("wb") as target:
                    shutil.copyfileobj(source, target)
        asset.unlink()
    else:
        asset.replace(ROOT / names[0])
    temporary.rmdir()
    if not is_complete(entry):
        raise RuntimeError(f"Hash check failed for {entry['asset']}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", help="asset names without extension; default: all")
    parser.add_argument("--list", action="store_true", help="show the assets and exit")
    parser.add_argument("--from-folder", type=Path, help="copy assets from a local folder instead")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    assets = {Path(entry["asset"]).stem: entry for entry in manifest["assets"]}
    unknown = set(args.names) - set(assets)
    if unknown:
        parser.error(f"Unknown asset: {', '.join(sorted(unknown))}. Use --list.")
    for name in args.names or assets:
        entry = assets[name]
        size = f"{entry['bytes'] / 1e6:,.0f} MB"
        if args.list:
            print(f"{name:28s}{size:>10s}  {entry['use']}")
        elif is_complete(entry):
            print(f"{name}: already in place")
        else:
            print(f"{name}: fetching {size}", flush=True)
            install(entry, manifest["base_url"], args.from_folder)


if __name__ == "__main__":
    main()
