#!/usr/bin/env python3
"""Generate a pure-text negative dataset (zero formulas) from IBEM pages.

Contains:
1. Multi-line, single-line, and paragraph text crops verified to have zero
   overlap (with safety margin) against ground-truth IBEM formulas.
2. 50% dark-mode augmentation (inverted polarity & dark theme tone simulation).
3. Empty .txt label files in YOLO format for classes:
   0: inline_formula
   1: isolated_formula
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.dataset import (  # noqa: E402
    add_ibem_args,
    find_ibem_txt,
    parse_ibem_boxes,
    resolve_out_dir,
    write_dataset_yaml,
    write_readme,
)


def apply_dark_augmentation(img: np.ndarray, mode_idx: int, rng: random.Random) -> np.ndarray:
    """Apply dark-mode transformation to a document crop."""
    inv = cv2.bitwise_not(img)
    if mode_idx == 0:
        return inv
    if mode_idx == 1:
        gray = cv2.cvtColor(inv, cv2.COLOR_BGR2GRAY)
        norm = gray.astype(np.float32) / 255.0
        out = (norm * 185.0 + 30.0).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    inv_f = inv.astype(np.float32)
    tint = np.array(
        [rng.uniform(0.9, 1.05), rng.uniform(0.9, 1.05), rng.uniform(0.9, 1.05)],
        dtype=np.float32,
    )
    out = np.clip(inv_f * tint * rng.uniform(0.85, 1.0), 0, 255).astype(np.uint8)
    return out


def sample_pure_text_crop(
    img: np.ndarray, formulas: list[list[float]], rng: random.Random, crop_type: str
) -> np.ndarray | None:
    """Sample a crop with zero formula overlap and safety margin."""
    h, w = img.shape[:2]
    if crop_type == "strip":
        cw = rng.randint(min(400, w), min(1300, w))
        ch = rng.randint(min(45, h), min(130, h))
    elif crop_type == "column":
        cw = rng.randint(min(300, w), min(650, w))
        ch = rng.randint(min(300, h), min(750, h))
    else:
        cw = rng.randint(min(400, w), min(1100, w))
        ch = rng.randint(min(150, h), min(450, h))

    if cw >= w or ch >= h:
        return None

    safety_margin = 15.0

    for _ in range(25):
        x0 = rng.randint(0, w - cw)
        y0 = rng.randint(0, h - ch)
        x1 = x0 + cw
        y1 = y0 + ch

        collides = False
        for fx0, fy0, fx1, fy1 in formulas:
            if not (
                x1 <= fx0 - safety_margin
                or x0 >= fx1 + safety_margin
                or y1 <= fy0 - safety_margin
                or y0 >= fy1 + safety_margin
            ):
                collides = True
                break
        if collides:
            continue

        patch = img[y0:y1, x0:x1]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        std_val = float(np.std(gray))
        mean_val = float(np.mean(gray))
        if std_val >= 12.0 and mean_val <= 250.0:
            return patch

    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_ibem_args(parser)
    parser.add_argument("--train-splits", nargs="+", default=["Tr00", "Tr01", "Tr10"])
    parser.add_argument("--val-splits", nargs="+", default=["Va00", "Va01"])
    parser.add_argument("--train-samples", type=int, default=2000, help="Number of training text negatives")
    parser.add_argument("--val-samples", type=int, default=400, help="Number of validation text negatives")
    args = parser.parse_args()

    out_dir = resolve_out_dir(args.name, args.out_dir)

    ibem_dir = Path(args.ibem)
    if not ibem_dir.is_dir():
        print(f"error: IBEM directory not found: {ibem_dir}", file=sys.stderr)
        return 1

    for split_folder in args.train_splits + args.val_splits:
        if not (ibem_dir / split_folder).is_dir():
            print(f"error: IBEM split directory not found: {ibem_dir / split_folder}", file=sys.stderr)
            return 1

    print(f"Generating complementary text negative dataset at: {out_dir}")
    print(f"Target: {args.train_samples} train, {args.val_samples} val (50% dark augmentation)")

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    write_dataset_yaml(out_dir, comment="ICDAR Pure Text Negative Dataset (Zero Formulas)")

    rng = random.Random(args.seed)
    train_dirs = [ibem_dir / s for s in args.train_splits]
    val_dirs = [ibem_dir / s for s in args.val_splits]
    crop_types = ["paragraph", "strip", "strip", "column"]
    counts: dict[str, int] = {}

    for split_name, dirs, target_count in [
        ("train", train_dirs, args.train_samples),
        ("val", val_dirs, args.val_samples),
    ]:
        img_paths: list[Path] = []
        for d in dirs:
            img_paths.extend(sorted(d.glob("*.jpg")))
        rng.shuffle(img_paths)
        print(f"\nProcessing {split_name}: {len(img_paths)} available pages, target={target_count}")

        count = 0
        if img_paths:
            pbar = tqdm(total=target_count, desc=f"Generating {split_name}")
            page_idx = 0
            while count < target_count and page_idx < len(img_paths) * 4:
                p = img_paths[page_idx % len(img_paths)]
                page_idx += 1

                txt_path = find_ibem_txt(p)
                img = cv2.imread(str(p))
                if img is None:
                    continue

                h, w = img.shape[:2]
                formulas = (
                    [[x0, y0, x1, y1] for _, x0, y0, x1, y1 in parse_ibem_boxes(txt_path, w, h)]
                    if txt_path is not None
                    else []
                )

                crops_from_page = rng.randint(1, 3)
                for _ in range(crops_from_page):
                    if count >= target_count:
                        break

                    ctype = rng.choice(crop_types)
                    crop = sample_pure_text_crop(img, formulas, rng, ctype)
                    if crop is None:
                        continue

                    if rng.random() < 0.50:
                        dark_mode = rng.randint(0, 2)
                        crop = apply_dark_augmentation(crop, dark_mode, rng)
                        stem = f"{p.stem}_text_{ctype}_{count:04d}_dark"
                    else:
                        stem = f"{p.stem}_text_{ctype}_{count:04d}_light"

                    out_img_path = out_dir / "images" / split_name / f"{stem}.jpg"
                    out_lbl_path = out_dir / "labels" / split_name / f"{stem}.txt"

                    cv2.imwrite(str(out_img_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    out_lbl_path.write_text("", encoding="utf-8")

                    count += 1
                    pbar.update(1)

            pbar.close()
        counts[split_name] = count
        print(f"Created {count} negative text samples in {split_name}.")

    write_readme(
        out_dir,
        args.name,
        "builders/build_text_negative_dataset.py",
        [
            f"- train: {counts['train']} images",
            f"- val: {counts['val']} images",
        ],
    )
    print("\nDataset generation completed successfully!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
