#!/usr/bin/env python3
"""Cut full screenshots into snip-sized crops, labelled as formula-free.

For external screenshot sets (e.g. ScreenSpot-v2, OS-Atlas desktop)
whose own boxes are UI elements, not formulas. Every crop gets an empty label
file, so the result is a negative set: a held-out benchmark for false positives
or, after review, training negatives. A few source screenshots may show real
formulas; review the crops a model fires on before trusting the labels.

Crop shapes follow standard snip aspect ratios (strip, small, block, wide, tall),
in native pixels, seeded. Near-blank crops are skipped.

    python builders/build_screenshot_tiles.py --name screenshot_tiles \
        --images path/to/screenshots \
        --groups path/to/screenspot_{desktop,web,mobile}_v2.json \
        --per-image 3 --split val

`--groups` takes ScreenSpot-style JSON files (list of {"img_filename": ...});
the group name is the word after `screenspot_` in the file name. Images not in
any group file go to group `other`.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.dataset import write_dataset_yaml  # noqa: E402
from common.link_data import shared_data_root  # noqa: E402
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# (name, (min_w, max_w), (min_h, max_h))
SHAPES = [
    ("strip", (300, 1600), (30, 80)),
    ("small", (150, 500), (40, 200)),
    ("block", (400, 1000), (150, 500)),
    ("wide", (800, 1600), (100, 300)),
    ("tall", (300, 700), (500, 1000)),
]


def group_map(files: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for f in files:
        m = re.search(r"screenspot_([a-z]+)", Path(f).name)
        g = m.group(1) if m else Path(f).stem
        for row in json.loads(Path(f).read_text(encoding="utf-8")):
            out.setdefault(row["img_filename"], g)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True, help="output folder under datasets/")
    ap.add_argument("--images", required=True, help="folder of full screenshots (searched recursively)")
    ap.add_argument("--groups", nargs="*", default=[], help="ScreenSpot-style JSON files naming each image's group")
    ap.add_argument("--per-image", type=int, default=3)
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-std", type=float, default=8.0, help="skip crops whose grey std is below this")
    ap.add_argument("--data-root", default=str(shared_data_root()),
                    help="default: datasets/ of the repo (of the main checkout when run in a git worktree)")
    args = ap.parse_args()

    import cv2

    out = Path(args.data_root) / args.name
    if out.exists():
        print(f"{out} already exists; pick a new name", file=sys.stderr)
        return 1
    groups = group_map(args.groups)
    srcs = sorted(p for p in Path(args.images).rglob("*") if p.suffix.lower() in IMG_EXT)
    if not srcs:
        print("no images found", file=sys.stderr)
        return 1
    (out / "images" / args.split).mkdir(parents=True)
    (out / "labels" / args.split).mkdir(parents=True)
    rng = random.Random(args.seed)
    rows, skipped = [], 0
    for src in srcs:
        im = cv2.imread(str(src))
        if im is None:
            skipped += 1
            continue
        H, W = im.shape[:2]
        g = groups.get(src.name, "other")
        made, tries = 0, 0
        while made < args.per_image and tries < args.per_image * 6:
            tries += 1
            shape, (w0, w1), (h0, h1) = rng.choice(SHAPES)
            w = min(rng.randint(w0, w1), W)
            h = min(rng.randint(h0, h1), H)
            x = rng.randint(0, W - w)
            y = rng.randint(0, H - h)
            crop = im[y:y + h, x:x + w]
            grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if grey.std() < args.min_std:
                continue
            stem = f"{g}_{src.stem}_{made:02d}"
            rel_img = f"images/{args.split}/{stem}.png"
            rel_lab = f"labels/{args.split}/{stem}.txt"
            cv2.imwrite(str(out / rel_img), crop)
            (out / rel_lab).write_text("", encoding="utf-8")
            lum = float(grey.mean())
            rows.append({"image": rel_img, "label": rel_lab, "split": args.split, "source_group": g,
                         "theme": "dark" if lum < 100 else "light", "source_image": src.name,
                         "crop": {"x": x, "y": y, "w": w, "h": h, "shape": shape}, "seed": args.seed})
            made += 1
    with (out / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    # Match historical dataset.yaml formatting (no test: key, no blank line before names:).
    write_dataset_yaml(
        out,
        train=f"images/{args.split}",
        val=f"images/{args.split}",
        test=None,
        comment="formula-free screenshot crops, built by builders/build_screenshot_tiles.py",
        blank_before_names=False,
    )
    by_g: dict[str, int] = {}
    for r in rows:
        by_g[r["source_group"]] = by_g.get(r["source_group"], 0) + 1
    print(f"{len(srcs)} screenshots ({skipped} unreadable) -> {len(rows)} crops in {out}: {by_g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
