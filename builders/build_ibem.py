#!/usr/bin/env python3
"""Build a 2-class YOLO formula detection dataset from IBEM (ICDAR 2021 MFD) pages.

Samples simulated user snips around gold IBEM formulas with boundary conflict
resolution (never bisecting a formula box), optionally includes formula-free
academic prose negatives, and writes YOLO labels directly for:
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
    NAMES,
    add_ibem_args,
    find_ibem_txt,
    format_yolo_line,
    parse_ibem_boxes,
    resolve_out_dir,
    write_dataset_yaml,
    write_readme,
)


def parse_ibem_ground_truth(txt_path: Path, img_w: int, img_h: int) -> list[dict]:
    """Parse IBEM relative coordinates into integer pixel boxes (0=inline, 1=isolated)."""
    formulas: list[dict] = []
    for cls_id, x0_f, y0_f, x1_f, y1_f in parse_ibem_boxes(txt_path, img_w, img_h):
        x0 = max(0, min(img_w - 1, int(round(x0_f))))
        y0 = max(0, min(img_h - 1, int(round(y0_f))))
        x1 = max(0, min(img_w, int(round(x1_f))))
        y1 = max(0, min(img_h, int(round(y1_f))))

        if (x1 - x0) >= 4 and (y1 - y0) >= 4:
            formulas.append(
                {
                    "box": [x0, y0, x1, y1],
                    "class_id": cls_id,
                    "class_name": NAMES[cls_id],
                }
            )
    return formulas


def resolve_boundary_conflicts(
    crop_box: list[int],
    formulas: list[dict],
    page_w: int,
    page_h: int,
    max_iterations: int = 10,
) -> tuple[list[int] | None, list[dict]]:
    """Expand or contract crop edges so no formula box is bisected."""
    x0, y0, x1, y1 = crop_box
    iteration = 0
    changed = True

    while changed and iteration < max_iterations:
        changed = False
        iteration += 1

        for f in formulas:
            fx0, fy0, fx1, fy1 = f["box"]
            if fx1 > x0 and fx0 < x1 and fy1 > y0 and fy0 < y1:
                if fx0 >= x0 and fy0 >= y0 and fx1 <= x1 and fy1 <= y1:
                    continue

                ix0, iy0 = max(fx0, x0), max(fy0, y0)
                ix1, iy1 = min(fx1, x1), min(fy1, y1)
                inter_area = (ix1 - ix0) * (iy1 - iy0)
                f_area = max(1, (fx1 - fx0) * (fy1 - fy0))

                ratio = inter_area / f_area
                new_x0, new_y0, new_x1, new_y1 = x0, y0, x1, y1

                if ratio >= 0.40:
                    new_x0 = max(0, min(x0, fx0 - 10))
                    new_y0 = max(0, min(y0, fy0 - 10))
                    new_x1 = min(page_w, max(x1, fx1 + 10))
                    new_y1 = min(page_h, max(y1, fy1 + 10))
                else:
                    if fx0 < x0:
                        new_x0 = min(x1 - 150, fx1 + 5)
                    if fx1 > x1:
                        new_x1 = max(x0 + 150, fx0 - 5)
                    if fy0 < y0:
                        new_y0 = min(y1 - 80, fy1 + 5)
                    if fy1 > y1:
                        new_y1 = max(y0 + 80, fy0 - 5)

                if (new_x0, new_y0, new_x1, new_y1) != (x0, y0, x1, y1):
                    x0, y0, x1, y1 = new_x0, new_y0, new_x1, new_y1
                    changed = True
                    break

    if (x1 - x0) < 200 or (y1 - y0) < 100:
        return None, []

    contained = []
    for f in formulas:
        fx0, fy0, fx1, fy1 = f["box"]
        if fx0 >= x0 and fy0 >= y0 and fx1 <= x1 and fy1 <= y1:
            contained.append(
                {
                    "box": [fx0 - x0, fy0 - y0, fx1 - x0, fy1 - y0],
                    "class_id": f["class_id"],
                    "class_name": f["class_name"],
                }
            )

    return [x0, y0, x1, y1], contained


def sample_icdar_crop(
    img_w: int, img_h: int, formulas: list[dict], rng: random.Random
) -> tuple[list[int] | None, list[dict]]:
    """Sample a snip around a single formula or local cluster with boundary resolution."""
    if len(formulas) == 0:
        return None, []

    is_cluster = rng.random() < 0.20 and len(formulas) >= 2

    if is_cluster:
        anchor1 = rng.choice(formulas)
        ax0, ay0, ax1, ay1 = anchor1["box"]
        ac_x, ac_y = (ax0 + ax1) // 2, (ay0 + ay1) // 2

        dists = []
        for f in formulas:
            fx0, fy0, fx1, fy1 = f["box"]
            fc_x, fc_y = (fx0 + fx1) // 2, (fy0 + fy1) // 2
            d = ((ac_x - fc_x) ** 2 + (ac_y - fc_y) ** 2) ** 0.5
            dists.append((d, f))
        dists.sort(key=lambda x: x[0])

        cluster = [dists[0][1]]
        for d, f in dists[1 : min(4, len(dists))]:
            if d < 600:
                cluster.append(f)

        bx0 = min(f["box"][0] for f in cluster)
        by0 = min(f["box"][1] for f in cluster)
        bx1 = max(f["box"][2] for f in cluster)
        by1 = max(f["box"][3] for f in cluster)

        mx = rng.randint(60, 200)
        my = rng.randint(30, 120)
    else:
        anchor = rng.choice(formulas)
        bx0, by0, bx1, by1 = anchor["box"]
        mx = rng.randint(20, 150)
        my = rng.randint(10, 80)

    x0 = max(0, bx0 - mx)
    y0 = max(0, by0 - my)
    x1 = min(img_w, bx1 + mx)
    y1 = min(img_h, by1 + my)

    return resolve_boundary_conflicts([x0, y0, x1, y1], formulas, img_w, img_h)


def sample_icdar_negative_crop(
    img: np.ndarray, formulas: list[dict], rng: random.Random, max_tries: int = 20
) -> list[int] | None:
    """Sample a formula-free plain-text negative crop from an IBEM page."""
    img_h, img_w = img.shape[:2]
    for _ in range(max_tries):
        cw = rng.randint(min(650, img_w), min(1280, img_w))
        ch = rng.randint(min(400, img_h), min(960, img_h))
        cw = min(cw, img_w)
        ch = min(ch, img_h)

        x0 = rng.randint(0, img_w - cw)
        y0 = rng.randint(0, img_h - ch)
        x1 = x0 + cw
        y1 = y0 + ch

        collides = False
        for f in formulas:
            fx0, fy0, fx1, fy1 = f["box"]
            if not (x1 <= fx0 or x0 >= fx1 or y1 <= fy0 or y0 >= fy1):
                collides = True
                break
        if collides:
            continue

        patch = img[y0:y1, x0:x1]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        if np.std(gray) > 12.0 and np.mean(gray) < 252.0:
            return [x0, y0, x1, y1]

    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_ibem_args(ap)
    ap.add_argument("--train-splits", nargs="+", default=["Tr00", "Tr01", "Tr10"])
    ap.add_argument("--val-splits", nargs="+", default=["Va00", "Va01"])
    ap.add_argument("--train-crops", type=int, default=5000)
    ap.add_argument("--val-crops", type=int, default=800)
    ap.add_argument("--negative-ratio", type=float, default=0.15)
    ap.add_argument(
        "--keep-negatives",
        action="store_true",
        help="also write formula-free prose negative crops with empty label files",
    )
    args = ap.parse_args()

    out_dir = resolve_out_dir(args.name, args.out_dir)

    ibem_dir = Path(args.ibem)
    if not ibem_dir.is_dir():
        print(f"error: IBEM directory not found: {ibem_dir}", file=sys.stderr)
        return 1

    for split_folder in args.train_splits + args.val_splits:
        if not (ibem_dir / split_folder).is_dir():
            print(f"error: IBEM split directory not found: {ibem_dir / split_folder}", file=sys.stderr)
            return 1

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    write_dataset_yaml(out_dir)

    rng = random.Random(args.seed)
    counts: dict[str, dict[str, int]] = {}
    splits = [
        ("train", args.train_splits, args.train_crops),
        ("val", args.val_splits, args.val_crops),
    ]

    for split_name, folder_names, target_count in splits:
        all_jpgs: list[Path] = []
        for fld in folder_names:
            for j in sorted((ibem_dir / fld).glob("*.jpg")):
                if find_ibem_txt(j) is not None:
                    all_jpgs.append(j)
        rng.shuffle(all_jpgs)

        neg_target = int(target_count * args.negative_ratio)
        pos_target = target_count - neg_target
        pos_count = 0
        neg_count = 0
        page_idx = 0

        goal_total = target_count if args.keep_negatives else pos_target
        pbar = tqdm(total=goal_total, desc=f"IBEM {split_name}")

        while (
            pos_count < pos_target or (args.keep_negatives and neg_count < neg_target)
        ) and page_idx < len(all_jpgs):
            jpg_path = all_jpgs[page_idx]
            txt_path = find_ibem_txt(jpg_path)
            page_idx += 1
            if txt_path is None:
                continue

            img = cv2.imread(str(jpg_path))
            if img is None:
                continue
            img_h, img_w = img.shape[:2]
            formulas = parse_ibem_ground_truth(txt_path, img_w, img_h)
            page_base = jpg_path.stem
            fld_name = jpg_path.parent.name

            if len(formulas) > 0 and pos_count < pos_target:
                n_pos = min(2, len(formulas), pos_target - pos_count)
                for ci in range(n_pos):
                    crop_box, contained = sample_icdar_crop(img_w, img_h, formulas, rng)
                    if crop_box is None or len(contained) == 0:
                        continue
                    cx0, cy0, cx1, cy1 = crop_box
                    crop_img = img[cy0:cy1, cx0:cx1]
                    crop_h, crop_w = crop_img.shape[:2]

                    yolo_lines = []
                    for f in contained:
                        line_str = format_yolo_line(f["class_id"], f["box"], crop_w, crop_h)
                        if line_str is not None:
                            yolo_lines.append(line_str)
                    if not yolo_lines:
                        continue

                    crop_id = f"icdar_icdar_{fld_name}_{page_base}_c{ci:02d}"
                    cv2.imwrite(
                        str(out_dir / "images" / split_name / f"{crop_id}.jpg"),
                        crop_img,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                    )
                    (out_dir / "labels" / split_name / f"{crop_id}.txt").write_text(
                        "".join(yolo_lines), encoding="utf-8"
                    )
                    pos_count += 1
                    pbar.update(1)
                    if pos_count >= pos_target and not args.keep_negatives:
                        break

            if args.keep_negatives and neg_count < neg_target:
                neg_box = sample_icdar_negative_crop(img, formulas, rng)
                if neg_box is not None:
                    nx0, ny0, nx1, ny1 = neg_box
                    crop_img = img[ny0:ny1, nx0:nx1]
                    crop_id = f"icdar_icdar_{fld_name}_{page_base}_neg"
                    cv2.imwrite(
                        str(out_dir / "images" / split_name / f"{crop_id}.jpg"),
                        crop_img,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                    )
                    (out_dir / "labels" / split_name / f"{crop_id}.txt").write_text(
                        "", encoding="utf-8"
                    )
                    neg_count += 1
                    pbar.update(1)

        pbar.close()
        counts[split_name] = {"positive": pos_count, "negative": neg_count, "total": pos_count + neg_count}
        print(
            f"IBEM {split_name} done: {pos_count + neg_count} crops "
            f"({pos_count} positive, {neg_count} negative)."
        )

    write_readme(
        out_dir,
        args.name,
        "builders/build_ibem.py",
        [
            f"- train: {counts['train']['total']} images ({counts['train']['positive']} positive, {counts['train']['negative']} negative)",
            f"- val: {counts['val']['total']} images ({counts['val']['positive']} positive, {counts['val']['negative']} negative)",
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
