"""Download every dataset and the DnCNN-3 weights (no git needed) and verify each file's SHA-256
against data_manifest.json.  Files go to <project>/data and <project>/pretrained (or to
SMARTQOS_DATA / SMARTQOS_PRETRAINED if set).

    python scripts/get_data.py            # everything (~100 MB)
    python scripts/get_data.py kodak      # only what tests, demo and figures need (~15 MB)
"""
import hashlib
import json
import ssl
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smartqos_dl import config as C  # noqa: E402


def _fetch(url: str) -> bytes:
    """System certificate store first, then certifi's bundle (fixes the usual macOS python error)."""
    contexts = [ssl.create_default_context()]
    try:
        import certifi
        contexts.append(ssl.create_default_context(cafile=certifi.where()))
    except ImportError:
        pass
    err = None
    for ctx in contexts:
        try:
            with urllib.request.urlopen(url, timeout=60, context=ctx) as r:
                return r.read()
        except Exception as ex:
            err = ex
    raise err


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    only = set(sys.argv[1:])
    man = json.load(open(ROOT / "data_manifest.json"))["files"]
    ok, bad = 0, []
    for e in man:
        if only and e["folder"] not in only:
            continue
        dest = (C.PRETRAINED if e["folder"] == "pretrained" else C.DATA / e["folder"]) / e["name"]
        if dest.exists() and sha256(dest) == e["sha256"]:
            ok += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            dest.write_bytes(_fetch(e["url"]))
        except Exception as ex:  # network / certificate problems
            bad.append(f"{e['name']}: {ex}")
            continue
        if sha256(dest) != e["sha256"]:
            bad.append(f"{e['name']}: checksum mismatch")
        else:
            ok += 1
        print(f"\r{ok} files verified", end="", flush=True)
    print(f"\n{ok} files ready in {C.DATA} and {C.PRETRAINED}")
    if bad:
        print("Problems:\n  " + "\n  ".join(bad[:10]))
        print("On macOS a certificate error is fixed by:  pip install certifi   (then run this again)")
        sys.exit(1)


if __name__ == "__main__":
    main()
