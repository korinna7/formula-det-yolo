#!/usr/bin/env python3
"""Convert CnMFD_Dataset (4-point normalized boxes) into a 2-class YOLO dataset.

Reads raw CnMFD images and labels (`0` inline, `1` isolated), converts 4-point
polygons to clipped axis-aligned YOLO boxes (dropping degenerate boxes), links
images with relative symlinks, and writes a seeded split (stratified by font
subfolders when present, else random by page).
"""
from __future__ import annotations

import argparse
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

from PIL import Image
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.dataset import (  # noqa: E402
    NAMES,
    format_yolo_line,
    resolve_out_dir,
    write_dataset_yaml,
    write_readme,
)
from common.link_data import shared_data_root  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def canonical_argv(argv: list[str] | None = None) -> list[str]:
    """Strip path-varying output/overlay flags so README.md is deterministic across dirs."""
    raw = list(sys.argv if argv is None else argv)
    out = [Path(raw[0]).as_posix()]
    skip_next = False
    for tok in raw[1:]:
        if skip_next:
            skip_next = False
            continue
        if tok in ("--out-dir", "--overlays-dir"):
            skip_next = True
            continue
        if tok.startswith("--out-dir=") or tok.startswith("--overlays-dir="):
            continue
        out.append(tok)
    return out


def slugify_font(font: str) -> str:
    """Turn a font folder name into a filesystem-safe stem prefix."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", font).strip("_")
    return slug or "font"


def collect_pages(input_dir: Path) -> tuple[dict[str, list[tuple[Path, Path, str]]], bool]:
    """Discover (image, label, out_stem) tuples grouped by font or flat fallback."""
    images_dir = input_dir / "images"
    labels_dir = input_dir / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        print(
            f"error: expected images/ and labels/ under {input_dir}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    font_dirs = sorted(p for p in images_dir.iterdir() if p.is_dir())
    groups: dict[str, list[tuple[Path, Path, str]]] = {}

    if font_dirs:
        for fdir in font_dirs:
            font = fdir.name
            lbl_sub = labels_dir / font
            if not lbl_sub.is_dir():
                print(f"error: missing label folder for font {font}: {lbl_sub}", file=sys.stderr)
                raise SystemExit(1)
            slug = slugify_font(font)
            items: list[tuple[Path, Path, str]] = []
            for img_path in sorted(fdir.iterdir()):
                if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXT:
                    continue
                lbl_path = lbl_sub / f"{img_path.stem}.txt"
                if not lbl_path.exists():
                    print(f"error: missing label file: {lbl_path}", file=sys.stderr)
                    raise SystemExit(1)
                items.append((img_path, lbl_path, f"{slug}__{img_path.stem}"))
            if items:
                groups[font] = items
        stratified = True
    else:
        items = []
        for img_path in sorted(images_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXT:
                continue
            lbl_path = labels_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                print(f"error: missing label file: {lbl_path}", file=sys.stderr)
                raise SystemExit(1)
            items.append((img_path, lbl_path, img_path.stem))
        if items:
            groups["_all"] = items
        stratified = False

    if not groups:
        print(f"error: no images found under {images_dir}", file=sys.stderr)
        raise SystemExit(1)

    return groups, stratified


def convert_label_file(lbl_path: Path, img_w: int, img_h: int) -> tuple[list[str], Counter, int]:
    """Convert one CnMFD 4-point label file into YOLO lines, class counts, and dropped count."""
    yolo_lines: list[str] = []
    cls_counts: Counter = Counter()
    dropped = 0

    text = lbl_path.read_text(encoding="utf-8")
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 9:
            raise ValueError(f"{lbl_path}:{line_no}: expected 9 columns, got {len(parts)}")
        cls_id = int(parts[0])
        if cls_id not in NAMES:
            raise ValueError(f"{lbl_path}:{line_no}: invalid class id {cls_id}")
        coords = [float(v) for v in parts[1:]]
        xs = coords[0::2]
        ys = coords[1::2]

        x0 = max(0.0, min(float(img_w), min(xs) * img_w))
        y0 = max(0.0, min(float(img_h), min(ys) * img_h))
        x1 = max(0.0, min(float(img_w), max(xs) * img_w))
        y1 = max(0.0, min(float(img_h), max(ys) * img_h))

        if x1 <= x0 or y1 <= y0:
            dropped += 1
            continue
        formatted = format_yolo_line(cls_id, [x0, y0, x1, y1], img_w, img_h)
        if formatted is None:
            dropped += 1
            continue
        yolo_lines.append(formatted)
        cls_counts[cls_id] += 1

    return yolo_lines, cls_counts, dropped


def draw_overlays(out_dir: Path, overlays_dir: Path, n_per_split: int, seed: int) -> None:
    """Draw YOLO boxes (red=inline, magenta=isolated) for a random sample per split."""
    import cv2

    rng = random.Random(seed + 100)
    colors = {0: (0, 0, 255), 1: (255, 0, 255)}

    for split in ("train", "val"):
        imgs = sorted(
            p for p in (out_dir / "images" / split).iterdir()
            if p.suffix.lower() in IMG_EXT
        )
        sample = rng.sample(imgs, min(n_per_split, len(imgs)))
        dst_dir = overlays_dir / split
        dst_dir.mkdir(parents=True, exist_ok=True)
        for img_path in sample:
            im = cv2.imread(str(img_path))
            if im is None:
                continue
            h, w = im.shape[:2]
            thick = max(2, round(max(h, w) / 600))
            lbl_path = out_dir / "labels" / split / f"{img_path.stem}.txt"
            for row in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = row.split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
                x0 = int(round((xc - bw / 2.0) * w))
                y0 = int(round((yc - bh / 2.0) * h))
                x1 = int(round((xc + bw / 2.0) * w))
                y1 = int(round((yc + bh / 2.0) * h))
                cv2.rectangle(im, (x0, y0), (x1, y1), colors.get(cid, (0, 255, 0)), thick)
            cv2.imwrite(
                str(dst_dir / f"{img_path.stem}.jpg"),
                im,
                [int(cv2.IMWRITE_JPEG_QUALITY), 90],
            )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", default="cnmfd", help="output dataset folder name")
    ap.add_argument(
        "--out-dir",
        default=None,
        help="explicit output directory (default: <shared_data_root>/<name>)",
    )
    ap.add_argument(
        "--input",
        default=str(shared_data_root() / "external" / "CnMFD" / "data"),
        help="path to raw CnMFD data directory (containing images/ and labels/)",
    )
    ap.add_argument("--val-ratio", type=float, default=0.05, help="validation fraction per stratum")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--overlays-dir",
        default=None,
        help="optional output folder for visual check overlays (refuses to overwrite)",
    )
    ap.add_argument("--overlays-n", type=int, default=12, help="random overlay pages per split")
    args = ap.parse_args()

    out_dir = resolve_out_dir(args.name, args.out_dir)
    overlays_dir = Path(args.overlays_dir) if args.overlays_dir else None
    if overlays_dir is not None and (overlays_dir.exists() or overlays_dir.is_symlink()):
        print(f"error: overlays directory already exists: {overlays_dir}", file=sys.stderr)
        return 1

    groups, stratified = collect_pages(Path(args.input))
    rng = random.Random(args.seed)

    splits: dict[str, list[tuple[str, Path, Path, str]]] = {"train": [], "val": []}
    font_counts: dict[str, dict[str, int]] = {}

    for font in sorted(groups):
        items = list(groups[font])
        rng.shuffle(items)
        if args.val_ratio > 0.0 and len(items) >= 2:
            n_val = max(1, round(len(items) * args.val_ratio))
            n_val = min(n_val, len(items) - 1)
        else:
            n_val = 0
        val_items = sorted(items[:n_val], key=lambda x: x[2])
        train_items = sorted(items[n_val:], key=lambda x: x[2])
        font_counts[font] = {"train": len(train_items), "val": len(val_items)}
        for img_path, lbl_path, out_stem in train_items:
            splits["train"].append((font, img_path, lbl_path, out_stem))
        for img_path, lbl_path, out_stem in val_items:
            splits["val"].append((font, img_path, lbl_path, out_stem))

    for split in ("train", "val"):
        splits[split].sort(key=lambda x: x[3])
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    write_dataset_yaml(out_dir)

    page_counts: dict[str, int] = {}
    box_counts: dict[str, Counter] = {"train": Counter(), "val": Counter()}
    dropped_counts: dict[str, int] = {"train": 0, "val": 0}

    for split in ("train", "val"):
        entries = splits[split]
        page_counts[split] = len(entries)
        for _font, img_path, lbl_path, out_stem in tqdm(entries, desc=f"Building {split}"):
            with Image.open(img_path) as im:
                w, h = im.size
            yolo_lines, cls_cnt, dropped = convert_label_file(lbl_path, w, h)
            box_counts[split].update(cls_cnt)
            dropped_counts[split] += dropped

            dst_img = out_dir / "images" / split / f"{out_stem}{img_path.suffix.lower()}"
            dst_img.symlink_to(os.path.relpath(img_path.resolve(), dst_img.parent))
            dst_lbl = out_dir / "labels" / split / f"{out_stem}.txt"
            dst_lbl.write_text("".join(yolo_lines), encoding="utf-8")

    tot_dropped = dropped_counts["train"] + dropped_counts["val"]
    split_mode = (
        f"stratified by font ({len(font_counts)} fonts, val_ratio={args.val_ratio})"
        if stratified
        else f"random by page (val_ratio={args.val_ratio})"
    )

    summary_lines = [
        "Source: CnMFD_Dataset (synthetic Chinese Wikipedia pages + IBEM formulas, CC BY 4.0).",
        "",
        f"Split: {split_mode}, seed={args.seed}.",
        "",
        f"- train: {page_counts['train']} pages, "
        f"{box_counts['train'][0]} inline_formula, {box_counts['train'][1]} isolated_formula "
        f"(dropped degenerate: {dropped_counts['train']})",
        f"- val: {page_counts['val']} pages, "
        f"{box_counts['val'][0]} inline_formula, {box_counts['val'][1]} isolated_formula "
        f"(dropped degenerate: {dropped_counts['val']})",
        f"- total: {page_counts['train'] + page_counts['val']} pages, "
        f"{box_counts['train'][0] + box_counts['val'][0]} inline_formula, "
        f"{box_counts['train'][1] + box_counts['val'][1]} isolated_formula, "
        f"{tot_dropped} dropped boxes",
    ]
    if stratified:
        summary_lines.extend(["", "Per-font pages (train / val):", ""])
        for font in sorted(font_counts):
            fc = font_counts[font]
            summary_lines.append(f"- `{font}`: {fc['train']} / {fc['val']}")

    write_readme(
        out_dir,
        args.name,
        "builders/build_cnmfd.py",
        summary_lines,
        argv=canonical_argv(),
    )

    for line in summary_lines:
        print(line)

    if overlays_dir is not None:
        draw_overlays(out_dir, overlays_dir, args.overlays_n, args.seed)
        print(f"overlays written -> {overlays_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
