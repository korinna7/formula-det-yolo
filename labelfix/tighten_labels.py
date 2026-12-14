#!/usr/bin/env python3
"""Build a copy of a YOLO dataset with every box shrunk to the ink it contains.

Rendered web pages take boxes from DOM rects; KaTeX / MathJax CHTML struts make those
rects as tall as the text line, so a box can hold 5-20 px of empty space above
and below the glyphs. For each box this tool finds the background colour (the
most common colour on the box perimeter), marks pixels that differ from it by more
than ``--thresh`` in any channel as ink, and shrinks the box to the ink
bounding box plus ``--pad`` px. Boxes only ever shrink; a box without ink or
whose ink is smaller than ``--min-ink`` px in either direction is kept as is.

Images, ``manifest.jsonl`` and ``exclude.txt`` are linked (relative symlinks),
labels are rewritten. Refuses to overwrite an existing output directory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.dataset import format_yolo_line, resolve_out_dir, write_dataset_yaml, write_readme  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def tighten_box(
    img: np.ndarray, box: tuple[float, float, float, float], thresh: int, pad: int, min_ink: int
) -> tuple[float, float, float, float] | None:
    """Return the ink-tight box (absolute px, within ``box``) or None to keep ``box``."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = box
    ix0, iy0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
    ix1, iy1 = min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
    if ix1 - ix0 < 2 or iy1 - iy0 < 2:
        return None
    crop = img[iy0:iy1, ix0:ix1]
    if crop.ndim == 2:
        crop = crop[:, :, None]
    # Background: most common colour on the box perimeter (glyphs rarely cover it).
    rim = np.concatenate([crop[0], crop[-1], crop[1:-1, 0], crop[1:-1, -1]])
    colours, counts = np.unique(rim, axis=0, return_counts=True)
    bg = colours[counts.argmax()].astype(np.int16)
    diff = np.abs(crop.astype(np.int16) - bg).max(axis=2)
    ink = diff > thresh
    rows, cols = np.where(ink.any(axis=1))[0], np.where(ink.any(axis=0))[0]
    if rows.size == 0 or rows[-1] - rows[0] + 1 < min_ink or cols[-1] - cols[0] + 1 < min_ink:
        return None
    nx0 = max(x0, ix0 + cols[0] - pad)
    ny0 = max(y0, iy0 + rows[0] - pad)
    nx1 = min(x1, ix0 + cols[-1] + 1 + pad)
    ny1 = min(y1, iy0 + rows[-1] + 1 + pad)
    return (nx0, ny0, nx1, ny1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="source dataset directory")
    ap.add_argument("--name", required=True, help="new dataset folder name")
    ap.add_argument("--out-dir", default=None, help="explicit output directory (default: <shared_data_root>/<name>)")
    ap.add_argument("--thresh", type=int, default=40, help="ink: max channel difference to the background above this")
    ap.add_argument("--pad", type=int, default=1, help="px kept around the ink")
    ap.add_argument("--min-ink", type=int, default=3, help="keep the box when its ink is smaller than this (px)")
    args = ap.parse_args()

    src = Path(args.data).resolve()
    splits = [sp for sp in ("train", "val", "test") if (src / "images" / sp).is_dir()]
    if not splits:
        print(f"error: no images/{{train,val,test}} in {src}", file=sys.stderr)
        return 1
    out = resolve_out_dir(args.name, args.out_dir)

    stats = {"boxes": 0, "shrunk": 0, "kept_no_ink": 0, "sum_dh": 0.0, "sum_dw": 0.0, "big_shrink": []}
    per_split = {}
    for sp in splits:
        (out / "images" / sp).mkdir(parents=True)
        (out / "labels" / sp).mkdir(parents=True)
        n_img = 0
        for src_img in sorted(p for p in (src / "images" / sp).iterdir() if p.suffix.lower() in IMG_EXT):
            dst_img = out / "images" / sp / src_img.name
            dst_img.symlink_to(os.path.relpath(src_img, dst_img.parent))
            n_img += 1
            src_lbl = src / "labels" / sp / f"{src_img.stem}.txt"
            if not src_lbl.is_file():
                continue
            lines = [ln for ln in src_lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            dst_lbl = out / "labels" / sp / f"{src_img.stem}.txt"
            if not lines:
                dst_lbl.write_text("", encoding="utf-8")
                continue
            img = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
            if img is None:
                print(f"warning: unreadable image, labels copied: {src_img}", file=sys.stderr)
                dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
                continue
            H, W = img.shape[:2]
            new_lines = []
            for idx, ln in enumerate(lines):
                parts = ln.split()
                cls_id = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:5])
                box = ((cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H)
                stats["boxes"] += 1
                nb = tighten_box(img, box, args.thresh, args.pad, args.min_ink)
                if nb is None:
                    stats["kept_no_ink"] += 1
                    nb = box
                dw, dh = (box[2] - box[0]) - (nb[2] - nb[0]), (box[3] - box[1]) - (nb[3] - nb[1])
                if dw > 0.5 or dh > 0.5:
                    stats["shrunk"] += 1
                    stats["sum_dw"] += dw
                    stats["sum_dh"] += dh
                    if dh > 0.5 * (box[3] - box[1]) or dw > 0.5 * (box[2] - box[0]):
                        stats["big_shrink"].append(f"images/{sp}/{src_img.name} box {idx}")
                line = format_yolo_line(cls_id, list(nb), W, H)
                new_lines.append(line if line is not None else ln + "\n")
            dst_lbl.write_text("".join(new_lines), encoding="utf-8")
        per_split[sp] = n_img

    for extra in ("manifest.jsonl", "exclude.txt"):
        if (src / extra).is_file():
            (out / extra).symlink_to(os.path.relpath(src / extra, out))
    write_dataset_yaml(out, train="images/train", val="images/val", test="images/test" if "test" in splits else "images/val")
    n = max(stats["shrunk"], 1)
    summary = [
        f"Source: `{src.name}` ({', '.join(f'{sp} {c}' for sp, c in per_split.items())} images).",
        f"Boxes: {stats['boxes']}, shrunk {stats['shrunk']}, kept (no ink) {stats['kept_no_ink']};"
        f" mean shrink of shrunk boxes: height {stats['sum_dh'] / n:.1f} px, width {stats['sum_dw'] / n:.1f} px;"
        f" shrunk by more than half: {len(stats['big_shrink'])}.",
    ]
    write_readme(out, args.name, "labelfix/tighten_labels.py", summary)
    (out / "tighten_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print("\n".join(summary))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
