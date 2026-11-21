"""Download the extra image sets of the sandbox profile (BSDS500, COCO128, Urban100) from GitHub and check every
file against the SHA-256 values in configs/more_data_manifest.json.  scripts/get_data.py fetches the rest
(Kodak, CBSD68, McMaster, Set14, the validation set and the DnCNN-3 weights).

    python scripts/get_more_data.py                  # all three (~80 MB)
    python scripts/get_more_data.py urban100         # one set
Files go to <project>/data (or SMARTQOS_DATA if set).  Existing files with the right checksum are kept."""
import hashlib
import io
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smartqos_dl import config as C  # noqa: E402
from get_data import _fetch  # noqa: E402  (same downloader: system certificates, then certifi)


def ok(path: Path, digest: str) -> bool:
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest


def get_files(name: str, spec: dict, dest: Path):
    todo = {f: h for f, h in spec["files"].items() if not ok(dest / f, h)}
    if not todo:
        print(f"{name}: all {len(spec['files'])} files present")
        return
    print(f"{name}: downloading {len(todo)} files from {spec['source']}")
    if "zip" in spec:
        z = zipfile.ZipFile(io.BytesIO(_fetch(spec["zip"])))
        for f in todo:
            (dest / f).parent.mkdir(parents=True, exist_ok=True)
            (dest / f).write_bytes(z.read(spec["member"].format(name=f)))
    else:
        def one(f):
            (dest / f).parent.mkdir(parents=True, exist_ok=True)
            (dest / f).write_bytes(_fetch(spec["url"].format(name=f)))
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, todo))
    bad = [f for f, h in todo.items() if not ok(dest / f, h)]
    if bad:
        sys.exit(f"{name}: {len(bad)} files failed the checksum (first: {bad[0]}); delete them and run again")
    print(f"{name}: {len(todo)} files downloaded and verified")


def main():
    manifest = json.load(open(ROOT / "configs" / "more_data_manifest.json"))
    names = sys.argv[1:] or [k for k in manifest if k != "note"]
    for name in names:
        spec = manifest[name]
        get_files(name, spec, Path(C.DATA) / spec["dir"])
    print("next: python scripts/prepare_data.py   (rebuilds the image manifest and splits)")


if __name__ == "__main__":
    main()
