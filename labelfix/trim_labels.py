#!/usr/bin/env python3
"""Build a trimmed copy of a YOLO dataset by stripping edge punctuation from inline boxes.

Images are linked with relative symlinks into the source dataset; labels are
rewritten with each inline (class 0) box trimmed by :func:`edge_punct.edge_punct`
on flagged left/right edges. Kind ``excl`` (e.g. factorials ``k!``) and
isolated (class 1) boxes are left unchanged. Where ``text_lines/*.json`` exist,
a DOM-assisted pass also clips right edges that run past the start of a text
segment beginning with sentence punctuation (``, . ; : ?``) to the formula's
last ink column before that glyph.

Refuses to overwrite an existing output directory.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.dataset import (  # noqa: E402
    format_yolo_line,
    resolve_out_dir,
    write_dataset_yaml,
    write_readme,
)
from labelfix.edge_punct import (  # noqa: E402
    IMG_EXT,
    EdgePunctResult,
    SideResult,
    _Comp,
    _estimate_border_bg,
    _render_contact_sheet,
    edge_punct,
)

DOM_PUNCT_MAP = {
    ",": "comma",
    ".": "period",
    ";": "semicolon",
    ":": "colon",
    "?": "quest",
}


def _load_dom_next_punct(tl_path: Path) -> dict[int, tuple[str, float]]:
    """Map inline label_index -> (next_punct_char, next_text_x0) from text_lines JSON."""
    if not tl_path.is_file():
        return {}
    tl = json.loads(tl_path.read_text(encoding="utf-8"))
    out: dict[int, tuple[str, float]] = {}
    for line in tl.get("lines", []):
        segs = line.get("segments", [])
        for i, seg in enumerate(segs):
            if seg.get("type") != "formula" or seg.get("cls") != 0:
                continue
            idx = seg.get("label_index")
            if idx is None or idx in out:
                continue
            if i + 1 >= len(segs) or segs[i + 1].get("type") != "text":
                continue
            nt = segs[i + 1].get("text", "")
            nb = segs[i + 1].get("box")
            if not nt or not nb or len(nb) < 4:
                continue
            ch = nt[0]
            if ch in DOM_PUNCT_MAP:
                out[int(idx)] = (ch, float(nb[0]))
    return out


def _dom_trim_right(
    gray: np.ndarray,
    box: tuple[float, float, float, float],
    next_char: str,
    next_x0: float,
) -> tuple[float, int, tuple[int, int, int, int]] | None:
    """Clip a right edge overlapping a DOM text-punctuation segment to formula ink.

    Returns ``(new_x1, extent_px, glyph_box)`` or ``None`` if unsafe/no-op.
    """
    H, W = gray.shape
    bx0, by0, bx1, by1 = box
    if bx1 <= next_x0:
        return None

    x0 = max(0, min(W, int(round(bx0))))
    y0 = max(0, min(H, int(round(by0))))
    x1 = max(0, min(W, int(round(bx1))))
    y1 = max(0, min(H, int(round(by1))))
    bw = x1 - x0
    bh = y1 - y0
    if bw < 4 or bh < 4:
        return None

    crop = gray[y0:y1, x0:x1]
    bg = _estimate_border_bg(gray, x0, y0, x1, y1)
    dark = bg < 128.0
    diff = (
        np.maximum(0.0, crop.astype(np.float32) - bg)
        if dark
        else np.maximum(0.0, bg - crop.astype(np.float32))
    )
    max_d = float(diff.max())
    if max_d < 25.0:
        return None

    thr = max(25.0, 0.25 * max_d)
    mask = (diff >= thr).astype(np.uint8)
    ncc, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps: list[_Comp] = []
    for k in range(1, ncc):
        cx, cy, cw, ch, area = (int(v) for v in stats[k])
        if area < 1:
            continue
        comps.append(_Comp(x0 + cx, y0 + cy, x0 + cx + cw, y0 + cy + ch, cw, ch, area))

    p_comps = [c for c in comps if c.x0 >= next_x0 - 1.0]
    f_comps = [c for c in comps if c.x0 < next_x0 - 1.0]
    if not p_comps or not f_comps:
        return None

    px0 = min(c.x0 for c in p_comps)
    py0 = min(c.y0 for c in p_comps)
    px1 = max(c.x1 for c in p_comps)
    py1 = max(c.y1 for c in p_comps)

    # Punctuation must sit near the right edge of the box.
    if x1 - px1 > max(4, round(0.18 * bh)):
        return None

    if next_char in (".", ","):
        if max(c.h for c in p_comps) > max(11.0, 0.55 * bh):
            return None
        if py0 < y0 + 0.35 * bh:
            return None
    elif next_char in (":", ";"):
        if max(c.w for c in p_comps) > max(8.0, 0.40 * bh):
            return None
    elif next_char == "?":
        if (px1 - px0) > max(14.0, 0.70 * bh):
            return None

    last_fx1 = max(c.x1 for c in f_comps)
    first_px0 = px0
    if last_fx1 > first_px0 + 2:
        return None

    gap = first_px0 - last_fx1
    new_x1 = float(
        min(first_px0, last_fx1 + min(1, max(0, gap // 2))) if gap >= 0 else first_px0
    )
    if new_x1 >= bx1 or new_x1 - bx0 < 3.0:
        return None

    extent = max(1, int(round(bx1 - new_x1)))
    return new_x1, extent, (px0, py0, px1, py1)


def _new_split_stats() -> dict[str, Any]:
    return {
        "images": 0,
        "inline_boxes": 0,
        "left_trimmed": 0,
        "right_trimmed": 0,
        "either_trimmed": 0,
        "left_kinds": collections.Counter(),
        "right_kinds": collections.Counter(),
        "dom_extra": 0,
        "excl_skipped": 0,
        "px_removed_left": 0.0,
        "px_removed_right": 0.0,
        "px_removed_either": 0.0,
    }


def _format_kinds(counter: collections.Counter) -> str:
    if not counter:
        return "none"
    return ", ".join(f"{k}:{v}" for k, v in sorted(counter.items()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="source dataset directory")
    ap.add_argument("--name", required=True, help="new dataset folder name")
    ap.add_argument(
        "--out-dir",
        default=None,
        help="explicit output directory (default: <shared_data_root>/<name>)",
    )
    ap.add_argument(
        "--no-dom",
        action="store_true",
        help="disable text_lines/ DOM-assisted right-edge trimming",
    )
    ap.add_argument(
        "--sheet-dir",
        default=None,
        help="optional directory for trimmed/DOM contact sheets",
    )
    ap.add_argument("--n-sheet", type=int, default=48, help="max tiles per contact sheet")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for contact sheets")
    args = ap.parse_args()

    src_data = Path(args.data).resolve()
    if not src_data.is_dir():
        print(f"error: source dataset not found: {src_data}", file=sys.stderr)
        return 1

    splits = [sp for sp in ("train", "val", "test") if (src_data / "images" / sp).is_dir()]
    if not splits:
        print(f"error: no images/{{train,val,test}} splits in {src_data}", file=sys.stderr)
        return 1

    out_dir = resolve_out_dir(args.name, args.out_dir)
    for sp in splits:
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    split_stats: dict[str, dict[str, Any]] = {sp: _new_split_stats() for sp in splits}
    trimmed_entries: list[dict[str, Any]] = []
    dom_extra_entries: list[dict[str, Any]] = []

    for sp in splits:
        st = split_stats[sp]
        img_dir = src_data / "images" / sp
        lbl_dir = src_data / "labels" / sp
        tl_dir = src_data / "text_lines" / sp

        imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
        for src_img in imgs:
            dst_img = out_dir / "images" / sp / src_img.name
            dst_img.symlink_to(os.path.relpath(src_img, dst_img.parent))
            st["images"] += 1

            src_lbl = lbl_dir / f"{src_img.stem}.txt"
            if not src_lbl.is_file():
                continue

            raw_text = src_lbl.read_text(encoding="utf-8")
            dst_lbl = out_dir / "labels" / sp / f"{src_img.stem}.txt"
            if not raw_text.strip():
                dst_lbl.write_text(raw_text, encoding="utf-8")
                continue

            raw_lines = raw_text.splitlines()
            has_inline = any(
                len(line.split()) == 5 and int(line.split()[0]) == 0
                for line in raw_lines
            )
            if not has_inline:
                dst_lbl.write_text(raw_text, encoding="utf-8")
                continue

            gray = cv2.imread(str(src_img), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                dst_lbl.write_text(raw_text, encoding="utf-8")
                continue
            H, W = gray.shape

            dom_next_punct: dict[int, tuple[str, float]] = {}
            if not args.no_dom:
                dom_next_punct = _load_dom_next_punct(tl_dir / f"{src_img.stem}.json")

            out_lines: list[str] = []
            for lidx, raw_line in enumerate(raw_lines):
                parts = raw_line.split()
                if len(parts) != 5 or int(parts[0]) != 0:
                    out_lines.append(raw_line + "\n")
                    continue

                st["inline_boxes"] += 1
                cx, cy, bw, bh = map(float, parts[1:])
                bx0 = (cx - bw / 2.0) * W
                by0 = (cy - bh / 2.0) * H
                bx1 = (cx + bw / 2.0) * W
                by1 = (cy + bh / 2.0) * H
                box = (bx0, by0, bx1, by1)

                res = edge_punct(gray, box)
                new_x0, new_x1 = bx0, bx1
                l_kind: str | None = None
                r_kind: str | None = None
                r_src: str | None = None
                l_side = SideResult(None, 0, None, res.left.cut_ink)
                r_side = SideResult(None, 0, None, res.right.cut_ink)

                if res.left.kind is not None:
                    if res.left.kind == "excl":
                        st["excl_skipped"] += 1
                    else:
                        new_x0 = res.trimmed_box[0]
                        l_kind = res.left.kind
                        l_side = res.left

                if res.right.kind is not None:
                    if res.right.kind == "excl":
                        st["excl_skipped"] += 1
                    else:
                        new_x1 = res.trimmed_box[2]
                        r_kind = res.right.kind
                        r_src = "pixel"
                        r_side = res.right
                elif not args.no_dom and lidx in dom_next_punct:
                    next_char, next_x0 = dom_next_punct[lidx]
                    dom_hit = _dom_trim_right(gray, box, next_char, next_x0)
                    if dom_hit is not None:
                        dom_x1, dom_ext, dom_gbox = dom_hit
                        new_x1 = dom_x1
                        r_kind = DOM_PUNCT_MAP[next_char]
                        r_src = "dom"
                        r_side = SideResult(
                            kind=r_kind,
                            extent=dom_ext,
                            glyph_box=dom_gbox,
                            cut_ink=res.right.cut_ink,
                        )

                if new_x1 - new_x0 < 3.0:
                    new_x0, new_x1 = bx0, bx1
                    l_kind, r_kind, r_src = None, None, None
                    l_side = SideResult(None, 0, None, res.left.cut_ink)
                    r_side = SideResult(None, 0, None, res.right.cut_ink)

                trimmed_l = l_kind is not None and new_x0 > bx0
                trimmed_r = r_kind is not None and new_x1 < bx1
                if not trimmed_l:
                    l_kind = None
                    new_x0 = bx0
                    l_side = SideResult(None, 0, None, res.left.cut_ink)
                if not trimmed_r:
                    r_kind = None
                    r_src = None
                    new_x1 = bx1
                    r_side = SideResult(None, 0, None, res.right.cut_ink)

                if trimmed_l or trimmed_r:
                    formatted = format_yolo_line(0, (new_x0, by0, new_x1, by1), W, H)
                    if formatted is None:
                        out_lines.append(raw_line + "\n")
                        continue
                    out_lines.append(formatted)

                    dl = (new_x0 - bx0) if trimmed_l else 0.0
                    dr = (bx1 - new_x1) if trimmed_r else 0.0
                    if trimmed_l:
                        st["left_trimmed"] += 1
                        st["left_kinds"][l_kind] += 1
                        st["px_removed_left"] += dl
                    if trimmed_r:
                        st["right_trimmed"] += 1
                        st["right_kinds"][r_kind] += 1
                        st["px_removed_right"] += dr
                        if r_src == "dom":
                            st["dom_extra"] += 1
                    st["either_trimmed"] += 1
                    st["px_removed_either"] += dl + dr

                    sheet_res = EdgePunctResult(
                        box=box,
                        left=l_side,
                        right=r_side,
                        trimmed_box=(new_x0, by0, new_x1, by1),
                    )
                    tag_parts = []
                    if trimmed_l:
                        tag_parts.append(f"L:{l_kind}({dl:.0f})")
                    if trimmed_r:
                        prefix = "DOM:" if r_src == "dom" else "R:"
                        tag_parts.append(f"{prefix}{r_kind}({dr:.0f})")
                    entry = {
                        "image": src_img,
                        "box": box,
                        "trimmed_box": (new_x0, by0, new_x1, by1),
                        "result": sheet_res,
                        "caption": f"{sp}/{src_img.stem} #{lidx} | {' '.join(tag_parts)}",
                    }
                    trimmed_entries.append(entry)
                    if r_src == "dom":
                        dom_extra_entries.append(entry)
                else:
                    out_lines.append(raw_line + "\n")

            dst_lbl.write_text("".join(out_lines), encoding="utf-8")

    # Carry over metadata
    for meta_name in ("exclude.txt", "manifest.jsonl"):
        src_meta = src_data / meta_name
        if src_meta.is_file():
            shutil.copy2(src_meta, out_dir / meta_name)
    src_tl = src_data / "text_lines"
    if src_tl.is_dir():
        dst_tl = out_dir / "text_lines"
        dst_tl.symlink_to(os.path.relpath(src_tl, out_dir))

    write_dataset_yaml(
        out_dir,
        train="images/train" if "train" in splits else splits[0],
        val="images/val" if "val" in splits else splits[0],
        test="images/test" if "test" in splits else None,
        comment=f"trimmed copy of {src_data.name}, built by labelfix/trim_labels.py",
    )

    summary_lines = [
        f"Source: `{src_data.name}` (`excl` and isolated boxes unchanged; DOM-assisted={'off' if args.no_dom else 'on'}).",
        "",
    ]
    for sp in splits:
        st = split_stats[sp]
        n_e = st["either_trimmed"]
        n_l = st["left_trimmed"]
        n_r = st["right_trimmed"]
        mean_e = st["px_removed_either"] / n_e if n_e else 0.0
        mean_l = st["px_removed_left"] / n_l if n_l else 0.0
        mean_r = st["px_removed_right"] / n_r if n_r else 0.0
        summary_lines.append(
            f"- {sp}: {st['images']} images, {st['inline_boxes']} inline boxes, "
            f"{n_e} trimmed (L={n_l} [{_format_kinds(st['left_kinds'])}] mean {mean_l:.2f} px; "
            f"R={n_r} [{_format_kinds(st['right_kinds'])}] mean {mean_r:.2f} px; "
            f"dom_extra={st['dom_extra']}, excl_skipped={st['excl_skipped']}, "
            f"mean_px_removed={mean_e:.2f})"
        )
    write_readme(out_dir, args.name, "labelfix/trim_labels.py", summary_lines)

    if args.sheet_dir:
        sheet_dir = Path(args.sheet_dir)
        rng = random.Random(args.seed)
        if trimmed_entries:
            sample = (
                trimmed_entries
                if len(trimmed_entries) <= args.n_sheet
                else rng.sample(trimmed_entries, args.n_sheet)
            )
            _render_contact_sheet(sample, sheet_dir / "trimmed_sheet.png")
        if dom_extra_entries:
            dom_sample = (
                dom_extra_entries
                if len(dom_extra_entries) <= args.n_sheet
                else rng.sample(dom_extra_entries, args.n_sheet)
            )
            _render_contact_sheet(dom_sample, sheet_dir / "dom_extra_sheet.png")

    print(f"trim_labels {src_data.name} -> {out_dir}")
    for sp in splits:
        st = split_stats[sp]
        n_e = st["either_trimmed"]
        n_l = st["left_trimmed"]
        n_r = st["right_trimmed"]
        mean_e = st["px_removed_either"] / n_e if n_e else 0.0
        mean_l = st["px_removed_left"] / n_l if n_l else 0.0
        mean_r = st["px_removed_right"] / n_r if n_r else 0.0
        print(
            f"  {sp:5s}: imgs={st['images']:4d} inline={st['inline_boxes']:4d} "
            f"trimmed={n_e:3d} (L={n_l} [{_format_kinds(st['left_kinds'])}] {mean_l:.2f}px, "
            f"R={n_r} [{_format_kinds(st['right_kinds'])}] {mean_r:.2f}px, "
            f"dom_extra={st['dom_extra']}, excl_skipped={st['excl_skipped']}, "
            f"mean_removed={mean_e:.2f}px)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
