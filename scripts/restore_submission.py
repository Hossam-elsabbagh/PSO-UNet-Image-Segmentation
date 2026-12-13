"""Download or locally join the SHA-256 verified parts of the v1.0.0 submission."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

BASE = "https://github.com/Hossam-elsabbagh/PSO-UNet-Image-Segmentation/releases/download/v1.0.0/"
MANIFEST = Path(__file__).resolve().parents[1] / "releases/v1.0.0/NIC_Final_Submission.parts.json"
BLOCK = 1024 * 1024


def matches(path, record):
    if not path.is_file() or path.stat().st_size != record["size"]:
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == record["sha256"]


def download(path, record):
    for attempt in range(3):
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                temp = Path(out.name)
                with urlopen(BASE + record["name"], timeout=120) as response:
                    shutil.copyfileobj(response, out, BLOCK)
            if not matches(temp, record):
                raise ValueError("Unexpected part length or digest")
            if path.exists():
                raise FileExistsError(path)
            temp.replace(path)
            return
        except (URLError, TimeoutError, ConnectionError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


def restore(folder, online):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    archive = manifest["archive"]
    if archive["name"] != "NIC_Final_Submission.zip":
        raise ValueError("Unexpected archive name")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / archive["name"]
    if target.exists():
        if matches(target, archive):
            print(f"Already verified {target}")
            return
        raise FileExistsError(f"An unrelated or incomplete file exists at {target}")
    parts = manifest["parts"]
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as output:
            temp = Path(output.name)
            for i, record in enumerate(parts, 1):
                if record["name"] != f"{target.name}.{i:03d}":
                    raise ValueError(f"Unexpected part at index {i}")
                path = folder / record["name"]
                if not path.exists() and online:
                    print(f"Downloading {path.name}", flush=True)
                    download(path, record)
                if not matches(path, record):
                    raise SystemExit(f"Missing or damaged part {path}. Supply a valid copy or move it aside and use --download.")
                with path.open("rb") as part:
                    shutil.copyfileobj(part, output, BLOCK)
                print(f"Verified and joined {i}/{len(parts)}", flush=True)
        if not matches(temp, archive):
            raise ValueError("Combined archive failed SHA-256 verification")
        if target.exists():
            raise FileExistsError(target)
        os.replace(temp, target)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    print(f"Verified {target}  SHA-256 {archive['sha256']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory for numbered parts and the assembled ZIP")
    parser.add_argument("--download", action="store_true", help="Fetch missing parts from GitHub Releases")
    args = parser.parse_args()
    restore(args.folder, args.download)
