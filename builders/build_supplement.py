#!/usr/bin/env python3
"""Build a 2-class supplement dataset (wide bands + inverted dark copies) from IBEM.

Part 1 samples horizontal wide-band crops centered on formulas from IBEM pages
(with 25% dark-mode inversion). Band edges are pushed out until no formula box
straddles an edge, up to --max-band-height (default 600 px). Any formula that
still straddles after the cap is painted out with the median of the band's
border pixels so the crop never shows unlabelled formula ink.
Part 2 creates dark-mode (inverted) copies of a fraction (default 25%) of the
positive crops in `--base` (a `build_ibem.py` output).
Part 3 applies reduction (`--train-target`, `--val-target`): keeps all dark
copies and subsamples the wide bands down to the target count (0 = keep all).
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.dataset import (  # noqa: E402
    NAMES,
    add_ibem_args,
    find_ibem_txt,
    format_yolo_line,
    parse_ibem_boxes,
    resolve_out_dir,
    write_dataset_yaml,
    write_readme,
)

IMG_EXT = {".jpg", ".jpeg", ".png"}
EDGE_PAD_PX = 10
MIN_BAND_H = 50


def parse_ibem(txt_path: Path, img_w: int, img_h: int) -> list[dict]:
    """Parse IBEM relative coordinates into clamped float pixel boxes (0=inline, 1=isolated)."""
    formulas: list[dict] = []
    for cls_id, x0_f, y0_f, x1_f, y1_f in parse_ibem_boxes(txt_path, img_w, img_h):
        x0 = max(0.0, min(float(img_w), x0_f))
        y0 = max(0.0, min(float(img_h), y0_f))
        x1 = max(0.0, min(float(img_w), x1_f))
        y1 = max(0.0, min(float(img_h), y1_f))
        formulas.append({"cls": cls_id, "box": [x0, y0, x1, y1]})
    return formulas


def formula_straddles_edge(box: list[float], y0: int, y1: int) -> bool:
    """True if a formula box is cut by the band's top or bottom edge."""
    return (box[1] < y0 < box[3]) or (box[1] < y1 < box[3])


def push_band_edges(
    y0: int,
    y1: int,
    formulas: list[dict],
    page_h: int,
    max_band_h: int,
    pad: int = EDGE_PAD_PX,
) -> tuple[int, int, bool, bool]:
    """Push y0/y1 until no formula straddles an edge, without exceeding max_band_h.

    Returns (y0, y1, pushed, capped). `pushed` is True if either edge moved.
    `capped` is True if a needed expansion would have exceeded max_band_h.
    """
    pushed = False
    capped = False
    while True:
        changed = False
        for f in formulas:
            ob = f["box"]
            ny0, ny1 = y0, y1
            if ob[1] < y0 < ob[3]:
                ny0 = max(0, int(ob[1] - pad))
            if ob[1] < y1 < ob[3]:
                ny1 = min(page_h, int(ob[3] + pad))
            if (ny0, ny1) == (y0, y1):
                continue
            if ny1 - ny0 > max_band_h:
                capped = True
                continue
            y0, y1 = ny0, ny1
            pushed = True
            changed = True
        if not changed:
            break
    return y0, y1, pushed, capped


def band_background_bgr(crop: np.ndarray) -> np.ndarray:
    """Median BGR color of the crop's left and right border pixels."""
    left = crop[:, 0, :]
    right = crop[:, -1, :]
    pixels = np.concatenate([left, right], axis=0)
    return np.median(pixels, axis=0).round().astype(np.uint8)


def paint_straddling_boxes(crop: np.ndarray, boxes: list[list[float]], y0: int) -> int:
    """Fill the visible part of each box that still straddles a band edge.

    Returns the number of boxes painted. Mutates `crop`.
    """
    if not boxes:
        return 0
    color = band_background_bgr(crop)
    crop_h, crop_w = crop.shape[:2]
    y1 = y0 + crop_h
    painted = 0
    for ob in boxes:
        if not formula_straddles_edge(ob, y0, y1):
            continue
        x0 = max(0, int(math.floor(ob[0])))
        x1 = min(crop_w, int(math.ceil(ob[2])))
        cy0 = max(0, int(math.floor(ob[1])) - y0)
        cy1 = min(crop_h, int(math.ceil(ob[3])) - y0)
        if x1 <= x0 or cy1 <= cy0:
            continue
        crop[cy0:cy1, x0:x1] = color
        painted += 1
    return painted


def plan_band(
    formulas: list[dict],
    fy_center: float,
    band_h: int,
    page_w: int,
    page_h: int,
    max_band_h: int,
) -> dict | None:
    """Plan one horizontal band around fy_center. None if too short or unlabelled."""
    y0 = max(0, int(fy_center - band_h / 2))
    y1 = min(page_h, int(fy_center + band_h / 2))
    y0, y1, pushed, capped = push_band_edges(y0, y1, formulas, page_h, max_band_h)
    out_h = y1 - y0
    if out_h < MIN_BAND_H:
        return None

    lines: list[str] = []
    paint_boxes: list[list[float]] = []
    for other_f in formulas:
        ob = other_f["box"]
        if formula_straddles_edge(ob, y0, y1):
            paint_boxes.append(ob)
            continue
        if ob[1] >= y0 and ob[3] <= y1:
            line_str = format_yolo_line(
                other_f["cls"],
                [ob[0], ob[1] - y0, ob[2], ob[3] - y0],
                page_w,
                out_h,
            )
            if line_str is not None:
                lines.append(line_str)
    if not lines:
        return None
    return {
        "y0": y0,
        "y1": y1,
        "w": page_w,
        "lines": lines,
        "paint_boxes": paint_boxes,
        "pushed": pushed,
        "capped": capped,
    }


def resolve_split_dirs(ibem_dir: Path, splits: list[str] | None, prefix: str) -> list[Path] | None:
    """Resolve and validate split subdirectories under IBEM_dataset."""
    if splits is not None:
        dirs = [ibem_dir / s for s in splits]
        for d in dirs:
            if not d.is_dir():
                print(f"error: IBEM split directory not found: {d}", file=sys.stderr)
                return None
        return dirs
    dirs = sorted(p for p in ibem_dir.glob(f"{prefix}*") if p.is_dir())
    if not dirs:
        print(f"error: no IBEM '{prefix}*' split directories found in {ibem_dir}", file=sys.stderr)
        return None
    return dirs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_ibem_args(ap)
    ap.add_argument("--base", required=True, help="base 2-class IBEM crop dataset directory (from build_ibem.py)")
    ap.add_argument("--train-splits", nargs="+", default=None, help="IBEM train split folders (default: all Tr*)")
    ap.add_argument("--val-splits", nargs="+", default=None, help="IBEM val split folders (default: all Va*)")
    ap.add_argument("--train-target", type=int, default=2500, help="target train images (0 keeps all)")
    ap.add_argument("--val-target", type=int, default=500, help="target val images (0 keeps all)")
    ap.add_argument("--dark-ratio", type=float, default=0.25, help="fraction of --base positive crops to invert")
    ap.add_argument(
        "--max-band-height",
        type=int,
        default=600,
        help="maximum band height in pixels while pushing edges to avoid cutting formulas",
    )
    args = ap.parse_args()

    out_dir = resolve_out_dir(args.name, args.out_dir)

    ibem_dir = Path(args.ibem)
    if not ibem_dir.is_dir():
        print(f"error: IBEM directory not found: {ibem_dir}", file=sys.stderr)
        return 1

    train_dirs = resolve_split_dirs(ibem_dir, args.train_splits, "Tr")
    val_dirs = resolve_split_dirs(ibem_dir, args.val_splits, "Va")
    if train_dirs is None or val_dirs is None:
        return 1

    base_dir = Path(args.base)
    if not base_dir.is_dir():
        print(f"error: base dataset directory not found: {base_dir}", file=sys.stderr)
        return 1
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            if not (base_dir / sub / split).is_dir():
                print(f"error: missing {base_dir / sub / split}", file=sys.stderr)
                return 1

    # One RNG per stage, so changing one knob (e.g. --dark-ratio) does not change the other stages' picks.
    rng = random.Random(args.seed)
    dark_rng = random.Random(args.seed + 1)
    reduce_rng = random.Random(args.seed + 2)

    # Part 1: Plan wide-band crops from IBEM pages
    band_candidates: dict[str, list[dict]] = {"train": [], "val": []}
    for split, dirs in [("train", train_dirs), ("val", val_dirs)]:
        for d in dirs:
            for img_path in sorted(d.glob("*.jpg")):
                txt_path = find_ibem_txt(img_path)
                if txt_path is None:
                    continue
                try:
                    with Image.open(img_path) as im:
                        w, h = im.size
                except OSError:
                    continue

                formulas = parse_ibem(txt_path, w, h)
                if not formulas:
                    continue

                sample_formulas = rng.sample(formulas, min(len(formulas), 3))
                for i, f in enumerate(sample_formulas):
                    box = f["box"]
                    fy_center = (box[1] + box[3]) / 2.0
                    band_h = rng.randint(150, 350)
                    planned = plan_band(
                        formulas, fy_center, band_h, w, h, args.max_band_height
                    )
                    if planned is None:
                        continue
                    invert = rng.random() < 0.25
                    band_candidates[split].append(
                        {
                            "img_path": img_path,
                            "invert": invert,
                            "out_name": f"{img_path.stem}_band{i}",
                            **planned,
                        }
                    )

    # Part 2: Sample dark-mode (inverted) copies from --base positive crops
    dark_items: dict[str, list[tuple[Path, list[str]]]] = {"train": [], "val": []}
    for split in ("train", "val"):
        img_files = sorted(
            p for p in (base_dir / "images" / split).iterdir() if p.suffix.lower() in IMG_EXT
        )
        pos_items: list[tuple[Path, list[str]]] = []
        for img_path in img_files:
            lbl_path = base_dir / "labels" / split / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            lines: list[str] = []
            for raw_line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = raw_line.strip().split()
                if not parts:
                    continue
                if len(parts) != 5:
                    print(f"error: malformed YOLO label line in {lbl_path}: {raw_line!r}", file=sys.stderr)
                    return 1
                cls_id = int(parts[0])
                if cls_id not in NAMES:
                    print(
                        f"error: expected 2-class labels (0 or 1), found class {cls_id} in {lbl_path}",
                        file=sys.stderr,
                    )
                    return 1
                lines.append(" ".join(parts) + "\n")
            if lines:
                pos_items.append((img_path, lines))

        dark_rng.shuffle(pos_items)
        sample_size = int(len(pos_items) * args.dark_ratio)
        dark_items[split] = pos_items[:sample_size]

    # Create output directory only after all input checks pass
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    write_dataset_yaml(out_dir)

    # Part 3: Reduce (keep all darks, subsample bands to target if target > 0) and write files
    summary_counts: dict[str, dict[str, int]] = {}
    for split, target in [("train", args.train_target), ("val", args.val_target)]:
        selected_darks = dark_items[split]
        bands = list(band_candidates[split])
        if target > 0:
            needed_bands = max(0, target - len(selected_darks))
            reduce_rng.shuffle(bands)
            selected_bands = bands[:needed_bands]
        else:
            selected_bands = bands

        written_darks = 0
        for img_path, lines in tqdm(selected_darks, desc=f"Writing {split} dark"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            inv = cv2.bitwise_not(img)
            out_img_name = f"dark_{img_path.name}"
            cv2.imwrite(
                str(out_dir / "images" / split / out_img_name),
                inv,
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )
            (out_dir / "labels" / split / f"dark_{img_path.stem}.txt").write_text(
                "".join(lines), encoding="utf-8"
            )
            written_darks += 1

        by_page: dict[Path, list[dict]] = defaultdict(list)
        for item in selected_bands:
            by_page[item["img_path"]].append(item)

        written_bands = 0
        n_pushed = 0
        n_capped = 0
        n_painted = 0
        for page_path in tqdm(sorted(by_page), desc=f"Writing {split} bands"):
            img = cv2.imread(str(page_path))
            if img is None:
                continue
            for item in by_page[page_path]:
                crop = img[item["y0"] : item["y1"], 0 : item["w"]].copy()
                painted = paint_straddling_boxes(crop, item["paint_boxes"], item["y0"])
                if item["invert"]:
                    crop = cv2.bitwise_not(crop)
                out_name = item["out_name"]
                cv2.imwrite(
                    str(out_dir / "images" / split / f"{out_name}.jpg"),
                    crop,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                )
                (out_dir / "labels" / split / f"{out_name}.txt").write_text(
                    "".join(item["lines"]), encoding="utf-8"
                )
                written_bands += 1
                if item["pushed"]:
                    n_pushed += 1
                if item["capped"]:
                    n_capped += 1
                n_painted += painted

        total = written_darks + written_bands
        summary_counts[split] = {
            "dark": written_darks,
            "band": written_bands,
            "total": total,
            "pushed": n_pushed,
            "capped": n_capped,
            "painted": n_painted,
        }
        print(f"{split}: {total} images ({written_darks} dark, {written_bands} band)")
        print(
            f"  bands with an edge pushed: {n_pushed}, "
            f"bands that reached the cap: {n_capped}, "
            f"formulas painted out: {n_painted}"
        )

    tot_pushed = summary_counts["train"]["pushed"] + summary_counts["val"]["pushed"]
    tot_capped = summary_counts["train"]["capped"] + summary_counts["val"]["capped"]
    tot_painted = summary_counts["train"]["painted"] + summary_counts["val"]["painted"]
    print(
        f"totals: bands with an edge pushed: {tot_pushed}, "
        f"bands that reached the cap: {tot_capped}, "
        f"formulas painted out: {tot_painted}"
    )

    write_readme(
        out_dir,
        args.name,
        "builders/build_supplement.py",
        [
            f"- train: {summary_counts['train']['total']} images ({summary_counts['train']['dark']} dark, {summary_counts['train']['band']} band)",
            f"- val: {summary_counts['val']['total']} images ({summary_counts['val']['dark']} dark, {summary_counts['val']['band']} band)",
            f"- bands with an edge pushed: {tot_pushed} (train {summary_counts['train']['pushed']}, val {summary_counts['val']['pushed']})",
            f"- bands that reached the cap: {tot_capped} (train {summary_counts['train']['capped']}, val {summary_counts['val']['capped']})",
            f"- formulas painted out: {tot_painted} (train {summary_counts['train']['painted']}, val {summary_counts['val']['painted']})",
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
