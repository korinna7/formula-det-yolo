#!/usr/bin/env python3
"""Build a 2-class YOLO dataset from OmniDocBench with strict inline-math filtering.

Keeps only:
  (a) pages with at least one `equation_inline` span whose text/table blocks
      contain no unboxed inline math markup (`$...$` / `\\(...\\)`);
  (b) pages with zero inline math (no `equation_inline` spans and no inline math
      markup in text/table blocks), used as negatives and display-only positives.

Ignore/mask regions (`equation_ignore`, standalone `equation_semantic`, and any
`*ignore*`/`*mask*` category) are painted with the median of their 1-px border
pixels and saved as new images; pages without ignore regions are symlinked.
Splits 60/40 (train/test) by source document, stratified by language and
`data_source`. The `test` split is held out and must never be trained on.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.dataset import (  # noqa: E402
    format_yolo_line,
    resolve_out_dir,
    write_dataset_yaml,
    write_readme,
)
from common.link_data import shared_data_root  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# OmniDocBench v1.5 concatenated unrelated pages under these pool prefixes, so
# stripping `_<num>` would falsely merge distinct PDFs into one document.
MERGED_POOL_PREFIXES = {
    "jiaocai_jiaocai_en",
    "jiaocaineedrop_jiaocai_needrop_en",
    "yanbaopptmerge_yanbaoPPT",
    "yanbaor2_yanbaoPPT",
}

_UUID_PAGE_RE = re.compile(r"^page-[0-9a-f-]+$")
_LITERAL_DOLLAR_RE = re.compile(r"\$\s*\\\$\s*\$")
_DOUBLE_DOLLAR_RE = re.compile(r"\$\$.*?\$\$", re.DOTALL)
_DOLLAR_RE = re.compile(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$")
_PAREN_MATH_RE = re.compile(r"\\\((.+?)\\\)", re.DOTALL)
_BRACKET_MATH_RE = re.compile(r"\\\[(.+?)\\\]", re.DOTALL)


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


def extract_document_id(image_path: str) -> str:
    """Derive source document id from `page_info.image_path`."""
    stem = Path(image_path).stem
    if _UUID_PAGE_RE.match(stem):
        return stem
    base = re.sub(r"(?:_page)?_\d+$", "", stem)
    if not base or base in MERGED_POOL_PREFIXES:
        return stem
    return base


def is_ignore_or_mask_category(cat: str) -> bool:
    """True for categories representing masked/ignored regions."""
    return cat == "equation_semantic" or ("ignore" in cat) or ("mask" in cat)


def _is_likely_currency(inner: str) -> bool:
    s = inner.strip()
    if not s or "<td" in s or "</td>" in s or "<tr" in s:
        return True
    if "\\" not in s and re.match(r"^\d[\d,.]*\s", s):
        words = re.findall(r"[A-Za-z]{2,}", s)
        if words and not any(op in s for op in ("=", "^", "_", "\\", "+", "<", ">")):
            return True
    if (
        "\\" not in s
        and re.match(r"^\d[\d,.]*[kKmMbB]?\b", s)
        and len(s) > 15
        and not any(op in s for op in ("=", "^", "_", "\\"))
    ):
        return True
    return False


def find_inline_math(text: str) -> list[str]:
    """Find LaTeX math spans (`$...$`, `$$...$$`, `\\(...\\)`, `\\[...\\]`) in text."""
    if not text:
        return []
    t = _LITERAL_DOLLAR_RE.sub("CURRENCY", text)
    out = [m.group(0) for m in _DOUBLE_DOLLAR_RE.finditer(t)]
    t2 = _DOUBLE_DOLLAR_RE.sub("", t)
    for m in _DOLLAR_RE.finditer(t2):
        if not _is_likely_currency(m.group(1)):
            out.append(m.group(0))
    out.extend(m.group(0) for m in _PAREN_MATH_RE.finditer(t2))
    out.extend(m.group(0) for m in _BRACKET_MATH_RE.finditer(t2))
    return out


def poly_to_box(poly: list[float]) -> list[float]:
    """Convert an 8-element 4-point polygon to axis-aligned `[x0, y0, x1, y1]`."""
    xs = poly[0::2]
    ys = poly[1::2]
    return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]


def overlap_fraction(inner: list[float], outer: list[float]) -> float:
    """Fraction of `inner`'s area overlapped by `outer`."""
    ia = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    if ia <= 0.0:
        return 0.0
    ix = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    iy = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return (ix * iy) / ia


def _region_border_bgr(img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Median BGR color of the 1-px border immediately surrounding `[x0:x1, y0:y1]`."""
    h, w = img.shape[:2]
    strips: list[np.ndarray] = []
    bx0 = max(0, x0 - 1)
    bx1 = min(w, x1 + 1)
    if y0 > 0:
        strips.append(img[y0 - 1, bx0:bx1, :])
    if y1 < h:
        strips.append(img[y1, bx0:bx1, :])
    if x0 > 0:
        strips.append(img[y0:y1, x0 - 1, :])
    if x1 < w:
        strips.append(img[y0:y1, x1, :])
    if not strips:
        strips = [
            img[y0, x0:x1, :],
            img[y1 - 1, x0:x1, :],
            img[y0:y1, x0, :],
            img[y0:y1, x1 - 1, :],
        ]
    pixels = np.concatenate(strips, axis=0)
    return np.median(pixels, axis=0).round().astype(np.uint8)


def paint_ignore_regions(img: np.ndarray, boxes: list[list[float]]) -> int:
    """Paint ignore/mask boxes with their local border median BGR. Mutates `img`."""
    h, w = img.shape[:2]
    painted = 0
    for box in boxes:
        x0 = max(0, int(math.floor(box[0])))
        y0 = max(0, int(math.floor(box[1])))
        x1 = min(w, int(math.ceil(box[2])))
        y1 = min(h, int(math.ceil(box[3])))
        if x1 <= x0 or y1 <= y0:
            continue
        color = _region_border_bgr(img, x0, y0, x1, y1)
        img[y0:y1, x0:x1] = color
        painted += 1
    return painted


def _count_unboxed_math(dets: list[dict]) -> int:
    """Count unboxed inline math occurrences across non-isolated, non-ignore blocks."""
    unboxed = 0
    for d in dets:
        cat = d.get("category_type") or ""
        if cat == "equation_isolated" or is_ignore_or_mask_category(cat):
            continue
        ml = d.get("merge_list") or []
        if ml:
            sum_nb = 0
            sum_nfn = 0
            sum_mm = 0
            for m in ml:
                spans = m.get("line_with_spans") or []
                nb = sum(1 for s in spans if s.get("category_type") == "equation_inline")
                nfn = sum(
                    1
                    for s in spans
                    if s.get("category_type") == "footnote_mark"
                    and "$" in ((s.get("latex") or "") + (s.get("text") or ""))
                )
                mm = len(find_inline_math(m.get("text") or ""))
                sum_nb += nb
                sum_nfn += nfn
                sum_mm += mm
                if mm > nb + nfn:
                    unboxed += mm - (nb + nfn)
            dm = len(find_inline_math(d.get("text") or ""))
            if dm > max(sum_nb + sum_nfn, sum_mm):
                unboxed += dm - max(sum_nb + sum_nfn, sum_mm)
        else:
            spans = d.get("line_with_spans") or []
            if spans:
                nb = sum(1 for s in spans if s.get("category_type") == "equation_inline")
                nfn = sum(
                    1
                    for s in spans
                    if s.get("category_type") == "footnote_mark"
                    and "$" in ((s.get("latex") or "") + (s.get("text") or ""))
                )
                dm = len(find_inline_math(d.get("text") or ""))
                if dm > nb + nfn:
                    unboxed += dm - (nb + nfn)
            else:
                unboxed += len(find_inline_math(d.get("text") or ""))

        for hk in ("html", "html_2", "html_3"):
            unboxed += len(find_inline_math(d.get(hk) or ""))
    return unboxed


def _collect_boxes(dets: list[dict]) -> tuple[list[list[float]], list[list[float]], list[tuple[str, list[float]]]]:
    """Collect isolated boxes, inline boxes, and `(category, box)` ignore/mask items."""
    isolated: list[list[float]] = []
    inline: list[list[float]] = []
    ignores: list[tuple[str, list[float]]] = []

    for d in dets:
        cat = d.get("category_type") or ""
        poly = d.get("poly")
        if cat == "equation_isolated" and poly:
            isolated.append(poly_to_box(poly))
        elif is_ignore_or_mask_category(cat) and poly:
            ignores.append((cat, poly_to_box(poly)))

        for s in d.get("line_with_spans") or []:
            scat = s.get("category_type") or ""
            spoly = s.get("poly")
            if not spoly:
                continue
            if scat == "equation_inline":
                inline.append(poly_to_box(spoly))
            elif is_ignore_or_mask_category(scat):
                ignores.append((scat, poly_to_box(spoly)))

        for m in d.get("merge_list") or []:
            mcat = m.get("category_type") or ""
            mpoly = m.get("poly")
            if is_ignore_or_mask_category(mcat) and mpoly:
                ignores.append((mcat, poly_to_box(mpoly)))
            for s in m.get("line_with_spans") or []:
                scat = s.get("category_type") or ""
                spoly = s.get("poly")
                if not spoly:
                    continue
                if scat == "equation_inline":
                    inline.append(poly_to_box(spoly))
                elif is_ignore_or_mask_category(scat):
                    ignores.append((scat, poly_to_box(spoly)))

    return isolated, inline, ignores


def assign_document_splits(
    pages: list[dict],
    train_ratio: float,
    seed: int,
) -> dict[str, str]:
    """Assign each `document_id` to `'train'` or `'test'` stratified by language and data_source."""
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for p in pages:
        by_doc[p["document_id"]].append(p)

    # Group documents by (doc_group, language, data_source) using relevant-page weights
    # so large documents with mostly formula-free pages do not skew inline-page ratios.
    doc_records: dict[str, list[dict]] = defaultdict(list)
    for doc_id in sorted(by_doc):
        dpages = by_doc[doc_id]
        if any(p["page_type"] == "inline_labelled" for p in dpages):
            doc_group = "inline"
            rel_pages = [p for p in dpages if p["page_type"] == "inline_labelled"]
        elif any(p["page_type"] == "isolated_only" for p in dpages):
            doc_group = "isolated"
            rel_pages = [p for p in dpages if p["page_type"] == "isolated_only"]
        else:
            doc_group = "formula_free"
            rel_pages = dpages

        pair_counts = Counter((p["language"], p["data_source"]) for p in rel_pages)
        # Deterministic tie-break: highest count, then sorted (language, data_source)
        primary_lang, primary_src = min(
            pair_counts.items(),
            key=lambda kv: (-kv[1], kv[0][0], kv[0][1]),
        )[0]
        doc_records[doc_group].append(
            {
                "doc_id": doc_id,
                "weight": len(rel_pages),
                "language": primary_lang,
                "data_source": primary_src,
            }
        )

    rng = random.Random(seed)
    doc_split: dict[str, str] = {}

    for doc_group in ("inline", "isolated", "formula_free"):
        recs = doc_records.get(doc_group, [])
        if not recs:
            continue
        by_stratum: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in recs:
            by_stratum[(r["language"], r["data_source"])].append(r)

        g_train = 0
        g_test = 0
        # Balance multi-doc strata internally first, then place singletons to balance the group.
        ordered_strata = sorted(by_stratum, key=lambda st: (len(by_stratum[st]) == 1, st))
        for stratum in ordered_strata:
            sdocs = sorted(by_stratum[stratum], key=lambda x: x["doc_id"])
            rng.shuffle(sdocs)
            sdocs.sort(key=lambda x: -x["weight"])
            s_train = 0
            s_test = 0
            for r in sdocs:
                k = r["weight"]
                if len(sdocs) == 1:
                    d_train = abs((g_train + k) / (g_train + g_test + k) - train_ratio)
                    d_test = abs(g_train / (g_train + g_test + k) - train_ratio)
                else:
                    d_train = abs((s_train + k) / (s_train + s_test + k) - train_ratio)
                    d_test = abs(s_train / (s_train + s_test + k) - train_ratio)

                if d_train < d_test:
                    choice = "train"
                elif d_test < d_train:
                    choice = "test"
                else:
                    cur_ratio = g_train / max(1, g_train + g_test)
                    choice = "train" if cur_ratio <= train_ratio else "test"

                doc_split[r["doc_id"]] = choice
                if choice == "train":
                    s_train += k
                    g_train += k
                else:
                    s_test += k
                    g_test += k

    return doc_split


def draw_overlays(
    out_dir: Path,
    manifest_rows: list[dict],
    overlays_dir: Path,
    n_per_split: int,
    seed: int,
) -> None:
    """Draw YOLO boxes (red=inline, magenta=isolated) for stratified random pages per split."""
    rng = random.Random(seed + 100)
    colors = {0: (0, 0, 255), 1: (255, 0, 255)}

    for split in ("train", "test"):
        rows = [r for r in manifest_rows if r["split"] == split]
        inline_rows = [r for r in rows if r["page_type"] == "inline_labelled"]
        iso_rows = [r for r in rows if r["page_type"] == "isolated_only"]
        painted_neg_rows = [
            r for r in rows if r["page_type"] == "formula_free" and r["painted_regions"] > 0
        ]
        other_neg_rows = [
            r for r in rows if r["page_type"] == "formula_free" and r["painted_regions"] == 0
        ]

        for bucket in (inline_rows, iso_rows, painted_neg_rows, other_neg_rows):
            rng.shuffle(bucket)

        picked: list[dict] = []
        picked_imgs: set[str] = set()
        quotas = [
            (inline_rows, min(6, n_per_split)),
            (iso_rows, min(3, max(0, n_per_split - 6))),
            (painted_neg_rows, min(2, max(0, n_per_split - 9))),
            (other_neg_rows, n_per_split),
        ]
        for bucket, q in quotas:
            for r in bucket[:q]:
                if len(picked) >= n_per_split:
                    break
                if r["image"] not in picked_imgs:
                    picked.append(r)
                    picked_imgs.add(r["image"])
        if len(picked) < n_per_split:
            for r in inline_rows + iso_rows + painted_neg_rows + other_neg_rows:
                if len(picked) >= n_per_split:
                    break
                if r["image"] not in picked_imgs:
                    picked.append(r)
                    picked_imgs.add(r["image"])

        dst_dir = overlays_dir / split
        dst_dir.mkdir(parents=True, exist_ok=True)
        for r in picked:
            img_path = out_dir / r["image"]
            lbl_path = out_dir / r["label"]
            im = cv2.imread(str(img_path))
            if im is None:
                continue
            h, w = im.shape[:2]
            thick = max(2, round(max(h, w) / 600))
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
                x0 = int(round((xc - bw / 2.0) * w))
                y0 = int(round((yc - bh / 2.0) * h))
                x1 = int(round((xc + bw / 2.0) * w))
                y1 = int(round((yc + bh / 2.0) * h))
                cv2.rectangle(im, (x0, y0), (x1, y1), colors.get(cid, (0, 255, 0)), thick)
            max_side = max(h, w)
            if max_side > 2400:
                scale = 2400.0 / max_side
                im = cv2.resize(
                    im,
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            stem = Path(r["image"]).stem
            cv2.imwrite(
                str(dst_dir / f"{stem}.jpg"),
                im,
                [int(cv2.IMWRITE_JPEG_QUALITY), 90],
            )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", default="omnidocbench", help="output dataset folder name")
    ap.add_argument(
        "--out-dir",
        default=None,
        help="explicit output directory (default: <shared_data_root>/<name>)",
    )
    ap.add_argument(
        "--input",
        default=str(shared_data_root() / "external" / "OmniDocBench"),
        help="path to raw OmniDocBench directory (containing OmniDocBench.json and images/)",
    )
    ap.add_argument("--train-ratio", type=float, default=0.60, help="train fraction by document")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--overlays-dir",
        default=None,
        help="optional output folder for visual check overlays (refuses to overwrite)",
    )
    ap.add_argument("--overlays-n", type=int, default=12, help="overlay pages per split")
    args = ap.parse_args()

    out_dir = resolve_out_dir(args.name, args.out_dir)
    overlays_dir = Path(args.overlays_dir) if args.overlays_dir else None
    if overlays_dir is not None and (overlays_dir.exists() or overlays_dir.is_symlink()):
        print(f"error: overlays directory already exists: {overlays_dir}", file=sys.stderr)
        return 1

    input_dir = Path(args.input)
    json_path = input_dir / "OmniDocBench.json"
    images_dir = input_dir / "images"
    if not json_path.is_file() or not images_dir.is_dir():
        print(f"error: expected OmniDocBench.json and images/ under {input_dir}", file=sys.stderr)
        return 1

    raw_pages = json.loads(json_path.read_text(encoding="utf-8"))
    raw_pages.sort(key=lambda p: p["page_info"]["image_path"])

    dropped_reasons: Counter = Counter()
    a_pass_pages = 0
    a_pass_inline = 0
    a_fail_pages = 0
    a_fail_inline = 0
    a_fail_unboxed = 0
    b_pass_pages = 0
    b_fail_pages = 0
    b_fail_unboxed = 0

    skipped_semantic_wrappers = 0
    dropped_covered_by_ignore = 0
    dropped_degenerate = 0

    kept_pages: list[dict] = []

    for page in raw_pages:
        pi = page["page_info"]
        pa = pi.get("page_attribute") or {}
        img_rel = pi["image_path"]
        img_src = images_dir / img_rel
        if not img_src.is_file():
            dropped_reasons["missing_image"] += 1
            continue

        dets = page.get("layout_dets") or []
        isolated_boxes, inline_boxes, raw_ignores = _collect_boxes(dets)
        unboxed = _count_unboxed_math(dets)

        if inline_boxes:
            if unboxed > 0:
                a_fail_pages += 1
                a_fail_inline += len(inline_boxes)
                a_fail_unboxed += unboxed
                dropped_reasons["inline_labelled_with_unboxed_math"] += 1
                continue
            a_pass_pages += 1
            a_pass_inline += len(inline_boxes)
        else:
            if unboxed > 0:
                b_fail_pages += 1
                b_fail_unboxed += unboxed
                dropped_reasons["unboxed_inline_math_only"] += 1
                continue
            b_pass_pages += 1

        w = int(pi.get("width") or 0)
        h = int(pi.get("height") or 0)
        if w <= 0 or h <= 0:
            im_tmp = cv2.imread(str(img_src))
            if im_tmp is None:
                dropped_reasons["unreadable_image"] += 1
                continue
            h, w = im_tmp.shape[:2]

        # Skip `equation_semantic` containers that merely wrap `equation_isolated` boxes.
        paint_items: list[tuple[str, list[float]]] = []
        for icat, ibox in raw_ignores:
            if icat == "equation_semantic" and any(
                overlap_fraction(iso_b, ibox) > 0.5 for iso_b in isolated_boxes
            ):
                skipped_semantic_wrappers += 1
                continue
            paint_items.append((icat, ibox))

        paint_boxes = [b for _, b in paint_items]

        def keep_formula(box: list[float]) -> bool:
            nonlocal dropped_covered_by_ignore
            if any(overlap_fraction(box, pb) > 0.5 for pb in paint_boxes):
                dropped_covered_by_ignore += 1
                return False
            return True

        kept_inline = [b for b in inline_boxes if keep_formula(b)]
        kept_isolated = [b for b in isolated_boxes if keep_formula(b)]

        yolo_lines: list[str] = []
        n_inline = 0
        n_isolated = 0
        for b in kept_inline:
            line = format_yolo_line(0, b, w, h)
            if line is None:
                dropped_degenerate += 1
            else:
                yolo_lines.append(line)
                n_inline += 1
        for b in kept_isolated:
            line = format_yolo_line(1, b, w, h)
            if line is None:
                dropped_degenerate += 1
            else:
                yolo_lines.append(line)
                n_isolated += 1

        if n_inline > 0:
            page_type = "inline_labelled"
        elif n_isolated > 0:
            page_type = "isolated_only"
        else:
            page_type = "formula_free"

        kept_pages.append(
            {
                "img_src": img_src,
                "img_name": img_src.name,
                "stem": img_src.stem,
                "language": pa.get("language") or "unknown",
                "data_source": pa.get("data_source") or "unknown",
                "document_id": extract_document_id(img_rel),
                "page_type": page_type,
                "yolo_lines": yolo_lines,
                "inline_count": n_inline,
                "isolated_count": n_isolated,
                "paint_items": paint_items,
            }
        )

    doc_split = assign_document_splits(kept_pages, args.train_ratio, args.seed)

    for split in ("train", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    write_dataset_yaml(
        out_dir,
        train="images/train",
        val="images/test",
        test="images/test",
        comment="OmniDocBench 2-class dataset (test split is held out; never train on test)",
    )

    manifest_rows: list[dict] = []
    painted_pages = 0
    symlinked_pages = 0
    painted_by_cat: Counter = Counter()

    pages_by_sld: Counter = Counter()
    boxes_by_sl: dict[tuple[str, str], Counter] = defaultdict(Counter)
    docs_by_split: dict[str, set[str]] = {"train": set(), "test": set()}

    for p in tqdm(sorted(kept_pages, key=lambda x: (doc_split[x["document_id"]], x["img_name"])), desc="Building OmniDocBench"):
        split = doc_split[p["document_id"]]
        docs_by_split[split].add(p["document_id"])
        rel_img = f"images/{split}/{p['img_name']}"
        rel_lbl = f"labels/{split}/{p['stem']}.txt"
        dst_img = out_dir / rel_img
        dst_lbl = out_dir / rel_lbl

        paint_items = p["paint_items"]
        painted_n = 0
        painted_cats: Counter = Counter()
        if paint_items:
            im = cv2.imread(str(p["img_src"]))
            if im is None:
                print(f"error: failed to read image for painting: {p['img_src']}", file=sys.stderr)
                return 1
            painted_n = paint_ignore_regions(im, [b for _, b in paint_items])
            if painted_n > 0:
                if dst_img.suffix.lower() in (".jpg", ".jpeg"):
                    cv2.imwrite(str(dst_img), im, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                else:
                    cv2.imwrite(str(dst_img), im)
                painted_pages += 1
                for icat, _ in paint_items:
                    painted_cats[icat] += 1
                    painted_by_cat[icat] += 1
            else:
                dst_img.symlink_to(os.path.relpath(p["img_src"].resolve(), dst_img.parent))
                symlinked_pages += 1
        else:
            dst_img.symlink_to(os.path.relpath(p["img_src"].resolve(), dst_img.parent))
            symlinked_pages += 1

        dst_lbl.write_text("".join(p["yolo_lines"]), encoding="utf-8")

        lang = p["language"]
        src = p["data_source"]
        pages_by_sld[(split, lang, src)] += 1
        boxes_by_sl[(split, lang)][0] += p["inline_count"]
        boxes_by_sl[(split, lang)][1] += p["isolated_count"]

        manifest_rows.append(
            {
                "image": rel_img,
                "label": rel_lbl,
                "split": split,
                "source_group": lang,
                "language": lang,
                "data_source": src,
                "document_id": p["document_id"],
                "page_type": p["page_type"],
                "inline_count": p["inline_count"],
                "isolated_count": p["isolated_count"],
                "painted_regions": painted_n,
                "painted_categories": dict(sorted(painted_cats.items())),
            }
        )

    manifest_rows.sort(key=lambda r: (r["split"], r["image"]))
    with (out_dir / "manifest.jsonl").open("w", encoding="utf-8") as mf:
        for row in manifest_rows:
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")

    doc_overlap = docs_by_split["train"] & docs_by_split["test"]
    assert not doc_overlap, f"Document leakage across splits: {doc_overlap}"

    summary_lines = [
        "**Policy:** The `test` split is held out and must **never be trained on**.",
        "",
        "Source: OmniDocBench (opendatalab). Copyright Statement from `datasets/external/OmniDocBench/README.md`:",
        "",
        "> The PDFs are collected from public online channels and community user contributions. Content that is not allowed for distribution has been removed. The dataset is for research purposes only and not for commercial use. If there are any copyright concerns, please contact OpenDataLab@pjlab.org.cn.",
        "",
        "Document ID rule: `page_info.image_path` stem with trailing `(_page)?_<page_no>` stripped (except hard-subset `page-<uuid>` standalone pages and known multi-source pools `jiaocai_jiaocai_en`, `jiaocaineedrop_jiaocai_needrop_en`, `yanbaopptmerge_yanbaoPPT`, `yanbaor2_yanbaoPPT`).",
        f"Split: 60/40 by document (`train_ratio={args.train_ratio}`, `seed={args.seed}`), stratified by `doc_group x language x data_source`; train docs={len(docs_by_split['train'])}, test docs={len(docs_by_split['test'])}, overlap={len(doc_overlap)}.",
        "",
        "## Page selection",
        "",
        f"- Total raw pages: {len(raw_pages)}",
        f"- Kept pages: {len(kept_pages)} (train {sum(1 for r in manifest_rows if r['split']=='train')}, test {sum(1 for r in manifest_rows if r['split']=='test')})",
        f"- Category (a) `equation_inline` pages: {a_pass_pages} passed ({a_pass_inline} inline boxes), {a_fail_pages} failed ({a_fail_inline} inline boxes, {a_fail_unboxed} unboxed inline math occurrences)",
        f"- Category (b) no-`equation_inline` pages: {b_pass_pages} passed, {b_fail_pages} failed ({b_fail_unboxed} unboxed inline math occurrences)",
        "- Dropped pages per reason:",
    ]
    if dropped_reasons:
        for reason in sorted(dropped_reasons):
            summary_lines.append(f"  - `{reason}`: {dropped_reasons[reason]}")
    else:
        summary_lines.append("  - none")

    summary_lines.extend(
        [
            "",
            "## Ignore/mask painting and boxes",
            "",
            f"- Painted pages (new files): {painted_pages}; clean pages (relative symlinks): {symlinked_pages}",
            f"- Skipped `equation_semantic` containers wrapping `equation_isolated`: {skipped_semantic_wrappers}",
            f"- Formula boxes dropped (covered >50% by ignore region): {dropped_covered_by_ignore}; degenerate: {dropped_degenerate}",
            "- Painted regions by category: "
            + (
                ", ".join(f"`{k}`={painted_by_cat[k]}" for k in sorted(painted_by_cat))
                if painted_by_cat
                else "none"
            ),
            "",
            "## Pages per split x language x data_source",
            "",
            "| split | language | data_source | pages |",
            "|---|---|---|---:|",
        ]
    )
    for split, lang, src in sorted(pages_by_sld):
        summary_lines.append(f"| {split} | {lang} | {src} | {pages_by_sld[(split, lang, src)]} |")

    summary_lines.extend(
        [
            "",
            "## Boxes per split x language",
            "",
            "| split | language | inline_formula | isolated_formula |",
            "|---|---|---:|---:|",
        ]
    )
    for split, lang in sorted(boxes_by_sl):
        bc = boxes_by_sl[(split, lang)]
        summary_lines.append(f"| {split} | {lang} | {bc[0]} | {bc[1]} |")

    write_readme(
        out_dir,
        args.name,
        "builders/build_omnidocbench.py",
        summary_lines,
        argv=canonical_argv(),
    )

    for line in summary_lines:
        print(line)

    if overlays_dir is not None:
        draw_overlays(out_dir, manifest_rows, overlays_dir, args.overlays_n, args.seed)
        print(f"overlays written -> {overlays_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
