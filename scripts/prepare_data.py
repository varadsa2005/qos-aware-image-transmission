"""Scan the image sets, apply the hygiene rules, remove near-duplicates and draw the splits.

    python scripts/prepare_data.py                    # sandbox profile (sets fetched by get_more_data.py)
    python scripts/prepare_data.py --profile full     # the large-scale plan (COCO, DIV2K, Flickr2K, CLIC, LSDIR)
Writes outputs/data/manifest_<profile>.csv and summary_<profile>.json."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartqos_dl import datasets as D  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="sandbox")
    a = ap.parse_args()
    _, summary = D.build_manifest(a.profile)
    print(json.dumps(summary, indent=1))
