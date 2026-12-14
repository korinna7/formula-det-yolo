#!/usr/bin/env python3
"""Build a mixed YOLO dataset out of existing ones, using relative symlinks.

Each source is a dataset folder under `datasets/` with `images/{train,val}` and
`labels/{train,val}`. Spec: `name[:repeat[:limit]]`. Train images can be
repeated (oversampled) per source, or capped to `limit` images drawn with a
fixed seed (subsampling large negative sets); val images are always used once.
Images listed in the source's `exclude.txt` (paths relative to the source
folder, e.g. reviewed crops that show real formulas) are skipped. Nothing is copied or modified: the new
dataset holds symlinks only, so it is cheap and the sources stay untouched.
Ultralytics then keeps its `*.cache` files inside the new dataset too.

    python builders/build_mix.py --name mix_formula \
        --src ibem_crops --src ibem_supplement \
        --src ibem_text_neg --src desktop_tiles:1:2000

Writes `datasets/<name>/dataset.yaml` (no `path:` key) and `mix.json` (spec and
counts). Refuses to touch an existing output folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.dataset import read_exclude, write_dataset_yaml  # noqa: E402
from common.link_data import shared_data_root  # noqa: E402
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_src(spec: str) -> tuple[str, int, int | None]:
    name, _, rest = spec.partition(":")
    rep, _, limit = rest.partition(":")
    return name, int(rep) if rep else 1, int(limit) if limit else None


def link(src: Path, dst: Path) -> None:
    dst.symlink_to(os.path.relpath(src, dst.parent))


def safe_stem(stem: str, limit: int = 200) -> str:
    """Keep file names under the 255-byte limit: long stems (e.g. CJK titles) become a
    UTF-8-safe prefix plus a hash of the full stem."""
    if len(stem.encode("utf-8")) <= limit:
        return stem
    head = stem.encode("utf-8")[: limit - 17].decode("utf-8", "ignore")
    return f"{head}_{hashlib.sha1(stem.encode('utf-8')).hexdigest()[:16]}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True, help="output folder under datasets/")
    ap.add_argument("--src", action="append", required=True,
                    help="source dataset folder under datasets/, optionally ':<train repeat>'")
    ap.add_argument("--seed", type=int, default=42, help="seed for ':limit' subsampling")
    ap.add_argument("--data-root", default=str(shared_data_root()),
                    help="default: datasets/ of the repo (of the main checkout when run in a git worktree)")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out = data_root / args.name
    if out.exists() or out.is_symlink():
        print(f"{out} already exists; pick a new name", file=sys.stderr)
        return 1

    plan = []
    for spec in args.src:
        name, rep, limit = parse_src(spec)
        base = data_root / name
        # A missing val split counts as empty: sets with a held-out test split (OmniDocBench) add train only.
        if not (base / "images" / "train").is_dir():
            print(f"missing {base}/images/train", file=sys.stderr)
            return 1
        plan.append((name, rep, limit, base))

    counts: dict[str, dict[str, int]] = {}
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
    for name, rep, limit, base in plan:
        excl = read_exclude(base)
        counts[name] = {"repeat": rep, "limit": limit, "excluded": 0}
        tag = name.replace("/", "_")
        for split in ("train", "val"):
            n_rep = rep if split == "train" else 1
            src_dir = base / "images" / split
            imgs = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in IMG_EXT) if src_dir.is_dir() else []
            kept = [p for p in imgs if p.resolve() not in excl]
            counts[name]["excluded"] += len(imgs) - len(kept)
            imgs = kept
            if split == "train" and limit is not None and len(imgs) > limit:
                imgs = sorted(random.Random(f"{args.seed}:{name}").sample(imgs, limit))
            n = 0
            for k in range(n_rep):
                prefix = f"{tag}__" if n_rep == 1 else f"{tag}__r{k}__"
                for img in imgs:
                    stem = safe_stem(prefix + img.stem)
                    link(img, out / "images" / split / (stem + img.suffix))
                    lab = base / "labels" / split / (img.stem + ".txt")
                    if lab.exists():
                        link(lab, out / "labels" / split / (stem + ".txt"))
                    n += 1
            counts[name][split] = n

    # Match historical dataset.yaml formatting (no test: key, no blank line before names:).
    write_dataset_yaml(
        out,
        test=None,
        comment="mixed dataset of symlinks, built by builders/build_mix.py (see mix.json)",
        blank_before_names=False,
    )
    (out / "mix.json").write_text(json.dumps({"seed": args.seed, "sources": counts}, indent=2) + "\n", encoding="utf-8")
    for name, c in counts.items():
        print(f"{name:28s} x{c['repeat']}  train {c['train']:6d}  val {c['val']:5d}  excluded {c['excluded']}")
    print(f"total train {sum(c['train'] for c in counts.values())}, "
          f"val {sum(c['val'] for c in counts.values())} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
