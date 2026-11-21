"""Image sets, data hygiene and leak-free splits (research plan, Section 9).

    build_manifest(profile)   scan the sources of configs/datasets_<profile>.json, estimate the quality of
                              JPEG-origin files, find near-duplicates across sources, draw stratified splits
    images(split, ...)        rows of the saved manifest
    load(row)                 RGB image, with the hygiene step applied

Hygiene: a JPEG-origin image (COCO, BSDS, Flickr) is used as it is only if its quantisation tables correspond to
quality >= 90; otherwise it is reduced by 2 (INTER_AREA), which averages its 8 x 8 blocking away.
Duplicates: two images are the same picture when their 16 x 16 normalised luma thumbnails correlate above 0.95
(re-encodings and resized copies; CBSD68 inside BSDS500 is found this way).  A duplicate group is used once,
by the first split in the profile that asks for it, so no picture is shared between splits.
"""
from __future__ import annotations

import glob
import io
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from . import config as C, pipeline as P

DIR = C.OUT / "data"
MIN_JPEG_QUALITY = 90
DUP_CORR = 0.95


def _features(path: Path, origin: str) -> dict:
    raw = path.read_bytes()
    im = Image.open(io.BytesIO(raw))
    est_q = int(P.estimate_quality(raw)) if origin == "jpeg" and im.format == "JPEG" else -1
    half = origin == "jpeg" and est_q < MIN_JPEG_QUALITY
    rgb = np.asarray(im.convert("RGB"))
    if half:
        rgb = cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA)
    H, W = rgb.shape[:2]
    s = 512.0 / max(H, W)
    red = rgb if s >= 1 else cv2.resize(rgb, (max(8, round(W * s)), max(8, round(H * s))), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(red).save(buf, format="JPEG", quality=75, subsampling=2)
    f = red.astype(np.float32)
    rg, yb = f[..., 0] - f[..., 1], 0.5 * (f[..., 0] + f[..., 1]) - f[..., 2]
    colour = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))   # Hasler & Suesstrunk
    y = cv2.resize(cv2.cvtColor(red, cv2.COLOR_RGB2GRAY), (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    y = (y - y.mean()) / (y.std() + 1e-6)
    return dict(width=W, height=H, est_q=est_q, half=bool(half), mp=W * H / 1e6,
                complexity=buf.tell() * 8.0 / (red.shape[0] * red.shape[1]), colourfulness=colour, thumb=y)


def _groups(thumbs: np.ndarray, thr: float) -> np.ndarray:
    """Connected components of the 'correlation >= thr' graph (union-find); chunked so that 50,000 images fit."""
    n = len(thumbs)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    T = thumbs / np.sqrt(thumbs.shape[1])
    for a in range(0, n, 2000):
        c = T[a:a + 2000] @ T.T
        ii, jj = np.where(c >= thr)
        for i, j in zip(ii + a, jj):
            if i < j:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    return np.array([find(i) for i in range(n)])


def _stratified(df: pd.DataFrame, count: int, rng) -> list:
    """Sample `count` rows spread over megapixel and complexity terciles."""
    if count >= len(df):
        return list(df.index)
    t = lambda v: pd.qcut(v.rank(method="first"), 3, labels=False) if len(v) >= 3 else pd.Series(0, index=v.index)  # noqa: E731
    strata = (t(df["mp"]) * 3 + t(df["complexity"])).astype(int)
    share = strata.value_counts().sort_index() * count / len(df)
    take = np.floor(share).astype(int)
    for s in (share - take).sort_values(ascending=False).index[:count - int(take.sum())]:
        take[s] += 1
    out = []
    for s, k in take.items():
        idx = df.index[strata == s].to_numpy()
        out += list(rng.choice(idx, size=int(k), replace=False))
    return out


def build_manifest(profile: str = "sandbox", seed: int = C.MASTER_SEED, verbose: bool = True):
    spec = json.load(open(C.ROOT / "configs" / f"datasets_{profile}.json"))
    rows, missing = [], []
    for source, s in spec["sources"].items():
        files = sorted(glob.glob(str(C.DATA / s["glob"]), recursive=True))
        if not files:
            missing.append(source)
        for f in files:
            p = Path(f)
            try:
                rows.append(dict(id=f"{source}/{p.stem}", source=source, path=str(p.relative_to(C.DATA)),
                                 origin=s["origin"], **_features(p, s["origin"])))
            except Exception as e:                                   # unreadable file: reported, not used
                print(f"skipped {f}: {e}")
        if verbose:
            print(f"{source}: {len(files)} files", flush=True)
    df = pd.DataFrame(rows)
    df["group"] = _groups(np.stack(df.pop("thumb").to_list()), DUP_CORR)
    df["split"], df["stage"], df["dup_of"] = "", 0, ""
    used = {}                                                      # duplicate group -> id of the image that keeps it
    kodak = {"KODAK_OPT": C.KODAK_OPT, "KODAK_HELD_OUT": C.KODAK_TEST + C.KODAK_EXTRA}
    rng = np.random.default_rng(seed)
    for k, sp in enumerate(spec["splits"]):
        cand = df[(df.source == sp["source"]) & (df.split == "")]
        if "ids" in sp:
            cand = cand[cand.id.isin({f"kodak/kodim{i:02d}" for i in kodak[sp["ids"]]})]
        free = cand[~cand.group.isin(used.keys())]
        free = free[~free.group.duplicated()]                      # one image per duplicate group
        for i, r in cand[~cand.index.isin(free.index)].iterrows():
            if r.group in used:
                df.loc[i, "dup_of"] = used[r.group]
        chosen = _stratified(free, int(sp.get("count", len(free))), rng)
        df.loc[chosen, "split"] = sp["split"]
        df.loc[chosen, "stage"] = int(sp.get("stage", 0))
        for i in chosen:
            used[df.loc[i, "group"]] = df.loc[i, "id"]
        if "count" in sp and len(chosen) < sp["count"] and verbose:
            print(f"warning: {sp['split']}/{sp['source']} wanted {sp['count']}, found {len(chosen)}")
    for i, r in df[(df.split == "") & (df.dup_of == "")].iterrows():   # same picture twice inside one source
        if r.group in used and used[r.group] != r.id:
            df.loc[i, "dup_of"] = used[r.group]
    DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DIR / f"manifest_{profile}.csv", index=False)
    a = df[df.split != ""]
    summary = dict(profile=profile, files=int(len(df)), assigned=int(len(a)), missing_sources=missing,
                   duplicates_removed=int((df.dup_of != "").sum()),
                   duplicate_groups=int((df.group.value_counts() > 1).sum()),
                   jpeg_origin=int((df.origin == "jpeg").sum()), jpeg_reduced_by_2=int(df.half.sum()),
                   per_split={s: int(n) for s, n in a.split.value_counts().items()},
                   per_split_source={f"{s}/{src}": int(n) for (s, src), n in a.groupby(["split", "source"]).size().items()},
                   megapixels=dict(min=float(a.mp.min()), median=float(a.mp.median()), max=float(a.mp.max())),
                   shared_groups_between_splits=int((a.groupby("group").split.nunique() > 1).sum()))
    json.dump(summary, open(DIR / f"summary_{profile}.json", "w"), indent=1)
    return df, summary


@lru_cache(maxsize=4)
def manifest(profile: str = "sandbox") -> pd.DataFrame:
    path = DIR / f"manifest_{profile}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run  python scripts/prepare_data.py --profile {profile}")
    return pd.read_csv(path, keep_default_na=False)


def images(split: str, profile: str = "sandbox", stage: int | None = None, source: str | None = None) -> pd.DataFrame:
    df = manifest(profile)
    df = df[df.split == split]
    if stage is not None:
        df = df[df.stage <= stage]
    if source is not None:
        df = df[df.source == source]
    return df.reset_index(drop=True)


def load(row) -> np.ndarray:
    rgb = P.load_rgb(C.DATA / row["path"])
    if bool(row["half"]):
        rgb = cv2.resize(rgb, (rgb.shape[1] // 2, rgb.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb)
