#!/usr/bin/env python3
"""Detect sentence punctuation inside inline formula boxes (labels and predictions).

Provides the importable pixel check :func:`edge_punct` and two CLI subcommands:

- ``audit``: measure flagged-box rates and export CSV/JSON + contact sheets.
- ``validate``: score against the per-segment source text in ``text_lines/*.json``
  (datasets rendered from web pages that record it).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from common.dataset import read_exclude  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PUNCT_KINDS = ("comma", "period", "colon", "semicolon", "excl", "quest", "quote")
PUNCT_CHARS = set(",.;:!?")
QUOTE_CHARS = set("\"'`\u2018\u2019\u201c\u201d")


@dataclass(frozen=True)
class SideResult:
    """Detection result for one horizontal edge (left or right) of a box."""

    kind: str | None
    extent: int
    glyph_box: tuple[int, int, int, int] | None
    cut_ink: bool


@dataclass(frozen=True)
class EdgePunctResult:
    """Full edge-punctuation detection result for one inline formula box."""

    box: tuple[float, float, float, float]
    left: SideResult
    right: SideResult
    trimmed_box: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "box": list(self.box),
            "left": asdict(self.left),
            "right": asdict(self.right),
            "trimmed_box": list(self.trimmed_box),
        }


@dataclass(frozen=True)
class _Comp:
    x0: int
    y0: int
    x1: int
    y1: int
    w: int
    h: int
    area: int

    @property
    def xc(self) -> float:
        return 0.5 * (self.x0 + self.x1)

    @property
    def yc(self) -> float:
        return 0.5 * (self.y0 + self.y1)


def _empty_result(
    box: tuple[float, float, float, float],
    left_cut: bool = False,
    right_cut: bool = False,
) -> EdgePunctResult:
    return EdgePunctResult(
        box=box,
        left=SideResult(None, 0, None, left_cut),
        right=SideResult(None, 0, None, right_cut),
        trimmed_box=box,
    )


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0]
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _estimate_border_bg(
    gray: np.ndarray, x0: int, y0: int, x1: int, y1: int
) -> float:
    """Estimate background intensity from a 2-px ring around the box (or crop border)."""
    H, W = gray.shape
    rx0 = max(0, x0 - 2)
    ry0 = max(0, y0 - 2)
    rx1 = min(W, x1 + 2)
    ry1 = min(H, y1 + 2)
    ring_parts: list[np.ndarray] = []
    if ry0 < y0:
        ring_parts.append(gray[ry0:y0, rx0:rx1].ravel())
    if y1 < ry1:
        ring_parts.append(gray[y1:ry1, rx0:rx1].ravel())
    if rx0 < x0:
        ring_parts.append(gray[y0:y1, rx0:x0].ravel())
    if x1 < rx1:
        ring_parts.append(gray[y0:y1, x1:rx1].ravel())
    if ring_parts:
        samples = np.concatenate(ring_parts)
        if samples.size > 0:
            return float(np.median(samples))
    crop = gray[y0:y1, x0:x1]
    border = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]])
    return float(np.median(border))


def _check_cut_ink(
    gray: np.ndarray,
    mask: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    bg: float,
    thr: float,
    dark: bool,
) -> tuple[bool, bool]:
    """Return (left_cut, right_cut): ink touches edge col and continues 1px outside."""
    H, W = gray.shape
    left_cut = False
    right_cut = False

    def _has_adj_ink(rows: np.ndarray, col_out: int) -> bool:
        if col_out < 0 or col_out >= W or rows.size == 0:
            return False
        r_min = max(0, int(rows.min()) - 1)
        r_max = min(y1 - y0, int(rows.max()) + 2)
        seg = gray[y0 + r_min : y0 + r_max, col_out].astype(np.float32)
        d = (seg - bg) if dark else (bg - seg)
        return bool(np.any(d >= thr))

    left_rows = np.where(mask[:, 0] > 0)[0]
    if left_rows.size > 0 and x0 > 0:
        left_cut = _has_adj_ink(left_rows, x0 - 1)

    right_rows = np.where(mask[:, -1] > 0)[0]
    if right_rows.size > 0 and x1 < W:
        right_cut = _has_adj_ink(right_rows, x1)

    return left_cut, right_cut


def _is_ellipsis(
    cands: list[_Comp], rem: list[_Comp], side: str, ref_h: float
) -> bool:
    """Detect 3-dot ellipsis sequences (..., \\dots, \\ldots, \\cdots) at the edge."""
    if len(cands) != 1:
        return False
    c0 = cands[0]
    if c0.w > max(6.0, 0.35 * ref_h) or c0.h > max(6.0, 0.35 * ref_h):
        return False
    same_band = [
        c
        for c in rem
        if c.w <= max(6.0, 0.38 * ref_h)
        and c.h <= max(6.0, 0.38 * ref_h)
        and abs(c.yc - c0.yc) <= max(2.0, 0.25 * ref_h)
    ]
    if len(same_band) < 2:
        return False
    same_band.sort(key=lambda c: c.xc, reverse=(side == "right"))
    seq = [c0, same_band[0], same_band[1]]
    gaps = [abs(seq[i].xc - seq[i + 1].xc) for i in range(2)]
    max_step = max(6.0, 0.75 * ref_h)
    if max(gaps) > max_step or min(gaps) < 2.0:
        return False
    return abs(gaps[0] - gaps[1]) <= max(3.5, 0.35 * max(gaps))


def _check_side(
    comps: list[_Comp],
    bw: int,
    bh: int,
    mask: np.ndarray,
    side: str,
) -> tuple[str | None, tuple[int, int, int, int] | None, int]:
    """Evaluate one horizontal side ('left' or 'right') on original components.

    Returns (kind, local_glyph_box, trim_coord) where trim_coord is the new local
    x1 (for right) or new local x0 (for left) when kind is not None, else 0.
    """
    if len(comps) < 2:
        return None, None, 0

    if side == "right":
        ordered = sorted(comps, key=lambda c: (c.x1, c.x0))
        c0 = ordered[-1]
        margin = bw - c0.x1
    else:
        ordered = sorted(comps, key=lambda c: (c.x0, c.x1))
        c0 = ordered[0]
        margin = c0.x0

    max_margin = max(4, round(0.18 * bh))
    if margin > max_margin:
        return None, None, 0

    # Check if c0 has vertically stacked partner(s) in the same narrow x-band (: ; ! ? or i/j or split glyph)
    x_tol = max(2.0, 0.50 * c0.w)
    stacked = [c0]
    for c in comps:
        if c is c0:
            continue
        if c.w > max(12.0, 0.62 * bh):
            continue
        x_ov = min(c.x1, c0.x1) - max(c.x0, c0.x0)
        if x_ov > 0.55 * min(c.w, c0.w) or abs(c.xc - c0.xc) <= x_tol:
            stacked.append(c)

    # Check if c0 has a small dot or broken glyph piece directly aligned over/under it
    # (e.g., subscript 'i'/'j' stem below dot, or split closing brace '}').
    has_aligned_partner = any(
        c is not c0
        and (
            min(c.x1, c0.x1) - max(c.x0, c0.x0) > 0.55 * min(c.w, c0.w)
            or abs(c.xc - c0.xc) <= max(1.5, 0.45 * max(c.w, c0.w))
        )
        for c in stacked
    )

    # Check if c0 is part of a horizontally paired high double quote (" or “ / ”)
    quote_pair: list[_Comp] | None = None
    if (
        len(stacked) == 1
        and c0.area >= 3
        and c0.h >= 3
        and c0.h <= max(7.0, 0.38 * bh)
        and c0.w <= max(4.0, 0.18 * bh)
    ):
        # Partner component right beside c0 at a similar high vertical band
        neighbors = [
            c
            for c in comps
            if c is not c0
            and c.area >= 3
            and c.h >= 3
            and c.h <= max(7.0, 0.38 * bh)
            and c.w <= max(4.0, 0.18 * bh)
            and abs(c.yc - c0.yc) <= max(2.0, 0.16 * bh)
            and (
                (side == "right" and 1 <= c0.x0 - c.x1 <= max(4, round(0.20 * bh)))
                or (side == "left" and 1 <= c.x0 - c0.x1 <= max(4, round(0.20 * bh)))
            )
        ]
        if len(neighbors) == 1:
            quote_pair = [c0, neighbors[0]]

    def _eval_group(cands: list[_Comp], allow_quote_pair: bool = False) -> tuple[str | None, tuple[int, int, int, int] | None, int]:
        if any(c.area < 2 for c in cands):
            return None, None, 0
        cand_set = set(map(id, cands))
        rem = [c for c in comps if id(c) not in cand_set]
        if not rem:
            return None, None, 0

        cx0 = min(c.x0 for c in cands)
        cy0 = min(c.y0 for c in cands)
        cx1 = max(c.x1 for c in cands)
        cy1 = max(c.y1 for c in cands)
        cw = cx1 - cx0
        ch = cy1 - cy0

        rem_x0 = min(c.x0 for c in rem)
        rem_y0 = min(c.y0 for c in rem)
        rem_x1 = max(c.x1 for c in rem)
        rem_y1 = max(c.y1 for c in rem)
        rem_h = max(1, rem_y1 - rem_y0)
        ref_h = max(float(rem_h), 0.65 * bh)

        # Require remaining components to sit on the interior side (allow <=2 px
        # kerning overhang above/under punctuation only for single comma/period).
        allow_overhang = 2 if (len(cands) == 1 and not allow_quote_pair) else 0
        if side == "right":
            if rem_x1 > cx0 + allow_overhang:
                return None, None, 0
            gap = cx0 - rem_x1
            trim_x = min(cx0, rem_x1 + min(1, max(0, gap // 2))) if gap >= 0 else cx0
        else:
            if rem_x0 < cx1 - allow_overhang:
                return None, None, 0
            gap = rem_x0 - cx1
            trim_x = max(cx1, rem_x0 - min(1, max(0, gap // 2))) if gap >= 0 else cx1

        if gap < -allow_overhang:
            return None, None, 0

        ry0 = (cy0 - rem_y0) / ref_h
        ry1 = (cy1 - rem_y0) / ref_h
        ry_mid = 0.5 * (ry0 + ry1)
        rw = cw / ref_h
        rh = ch / ref_h
        gbox = (cx0, cy0, cx1, cy1)

        if allow_quote_pair and len(cands) == 2:
            # High double quote: both strokes high, narrow overall, clear gap from formula
            if (
                ry0 <= 0.25
                and ry1 <= 0.50
                and rw <= 0.42
                and rh <= 0.38
                and gap >= max(2, round(0.14 * ref_h))
            ):
                return "quote", gbox, trim_x
            return None, None, 0

        if len(cands) == 2:
            top, bot = sorted(cands, key=lambda c: c.y0)
            v_gap = bot.y0 - top.y1
            if v_gap < 1:
                return None, None, 0
            top_ry0 = (top.y0 - rem_y0) / ref_h
            bot_ry0 = (bot.y0 - rem_y0) / ref_h
            bot_ry1 = (bot.y1 - rem_y0) / ref_h
            top_h_max = max(5.0, 0.30 * ref_h)
            bot_h_max = max(5.0, 0.30 * ref_h)

            # Colon: two tiny stacked dots, upper dot in mid-band, lower dot near baseline
            if (
                top.h <= top_h_max
                and top.w <= max(5.0, 0.30 * ref_h)
                and bot.h <= bot_h_max
                and bot.w <= max(5.0, 0.30 * ref_h)
                and 0.15 <= top_ry0 <= 0.65
                and bot_ry0 >= 0.55
                and bot_ry1 <= 1.25
                and max(top.h, bot.h) / max(1, min(top.h, bot.h)) <= 2.2
            ):
                return "colon", gbox, trim_x

            # Semicolon: tiny upper dot + low comma-like lower component
            if (
                top.h <= top_h_max
                and top.w <= max(5.0, 0.30 * ref_h)
                and bot.h <= max(8.0, 0.55 * ref_h)
                and bot.w <= max(6.0, 0.32 * ref_h)
                and bot.h <= 0.55 * ref_h
                and 0.10 <= top_ry0 <= 0.65
                and bot_ry0 >= 0.55
                and bot_ry1 <= 1.35
                and bot.h / max(1, top.h) <= 2.5
            ):
                return "semicolon", gbox, trim_x

            # Exclamation or Question mark (right edge only): tall upper stroke + tiny bottom dot
            bot_rel_y0 = (bot.y0 - rem_y0) / rem_h
            if (
                side == "right"
                and bot.h <= max(5.0, 0.28 * ref_h)
                and bot.w <= max(5.0, 0.28 * ref_h)
                and bot_rel_y0 >= 0.65
                and bot_ry1 <= 1.25
                and top_ry0 <= 0.30
                and top.h >= max(5.0, 0.40 * ref_h)
                and top.h <= max(float(bh), 1.15 * ref_h)
                and top.w <= max(12.0, 0.62 * bh)
                and cw <= max(12.0, 0.62 * bh)
            ):
                if top.w <= max(4.0, 0.24 * ref_h) and top.h / max(1, top.w) >= 2.2:
                    return "excl", gbox, trim_x
                # Question mark upper hook has curves / width > bar
                if top.w >= max(4.0, 0.22 * ref_h):
                    return "quest", gbox, trim_x

            return None, None, 0

        if len(cands) != 1:
            return None, None, 0

        c = cands[0]
        # Reject flat horizontal bars (hyphens / minus signs)
        if cw / max(1, ch) > 1.70 or (ch <= 2 and cw >= 4):
            return None, None, 0
        # Reject tall single strokes (closing brackets ), ], }, |)
        if ch >= max(7.0, 0.55 * ref_h):
            return None, None, 0

        # Comma (or comma-shaped tall dot): low, narrow, taller than wide
        if (
            cw <= max(4.0, 0.21 * ref_h)
            and cw <= 6
            and ch <= max(7.0, 0.38 * ref_h)
            and ch <= 11
            and ch >= max(3, cw)
            and ch / max(1, cw) <= 2.7
            and (ch > cw or cw <= 3)
            and ry0 >= 0.56
            and ry1 >= 0.82
            and ry1 <= 1.35
        ):
            if not _is_ellipsis(cands, rem, side, ref_h):
                return "comma", gbox, trim_x

        # Period: tiny compact dot sitting low near baseline
        if (
            cw <= max(4.0, 0.20 * ref_h)
            and cw <= 6
            and ch <= max(4.0, 0.22 * ref_h)
            and ch <= 6
            and (min(cw, ch) >= 2 or bh <= 14)
            and ry_mid >= 0.56
            and ry1 >= 0.68
            and ry1 <= 1.20
        ):
            if _is_ellipsis(cands, rem, side, ref_h):
                return None, None, 0
            fill = c.area / max(1, cw * ch)
            if fill >= 0.35:
                return "period", gbox, trim_x

        # Opening quote on left edge (single high vertical stroke with clear gap)
        if (
            side == "left"
            and c.area >= 4
            and cw <= max(4.0, 0.20 * ref_h)
            and ch >= 4
            and ch <= max(8.0, 0.40 * ref_h)
            and ch / max(1, cw) >= 1.35
            and ry0 <= 0.25
            and ry1 <= 0.50
            and gap >= max(3, round(0.18 * ref_h))
        ):
            return "quote", gbox, trim_x

        return None, None, 0

    # Try candidate groupings in priority order:
    # 1. Stacked pair (exactly 2 components) for : ; ! ?
    if len(stacked) == 2:
        kind, gbox, trim_x = _eval_group(stacked)
        if kind is not None:
            return kind, gbox, trim_x

    # 2. Horizontal double quote pair
    if quote_pair is not None:
        kind, gbox, trim_x = _eval_group(quote_pair, allow_quote_pair=True)
        if kind is not None:
            return kind, gbox, trim_x

    # 3. Single outermost component (period, comma, left quote),
    # unless c0 has an aligned vertical partner (e.g., i/j dot+stem or split brace)
    if not has_aligned_partner:
        kind, gbox, trim_x = _eval_group([c0])
        if kind is not None:
            return kind, gbox, trim_x

    return None, None, 0


def edge_punct(
    gray: np.ndarray, box: tuple[float, float, float, float]
) -> EdgePunctResult:
    """Detect sentence punctuation at the left or right edge inside an inline box.

    Args:
        gray: Full image or crop (2D grayscale uint8, or 3-channel BGR).
        box: Pixel bounding box ``(x0, y0, x1, y1)`` in ``gray`` coordinates.

    Returns:
        :class:`EdgePunctResult` with per-side kind, pixel extent, glyph box,
        ``cut_ink`` hint, and the trimmed box.
    """
    g = _to_gray(gray)
    H, W = g.shape
    bx0, by0, bx1, by1 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    orig_box = (bx0, by0, bx1, by1)

    x0 = max(0, min(W, int(round(bx0))))
    y0 = max(0, min(H, int(round(by0))))
    x1 = max(0, min(W, int(round(bx1))))
    y1 = max(0, min(H, int(round(by1))))
    bw = x1 - x0
    bh = y1 - y0
    if bw < 4 or bh < 4:
        return _empty_result(orig_box)

    crop = g[y0:y1, x0:x1]
    bg = _estimate_border_bg(g, x0, y0, x1, y1)
    dark = bg < 128.0
    diff = (
        np.maximum(0.0, crop.astype(np.float32) - bg)
        if dark
        else np.maximum(0.0, bg - crop.astype(np.float32))
    )
    max_d = float(diff.max())
    if max_d < 25.0:
        return _empty_result(orig_box)

    thr = max(25.0, 0.25 * max_d)
    mask = (diff >= thr).astype(np.uint8)
    left_cut, right_cut = _check_cut_ink(g, mask, x0, y0, x1, y1, bg, thr, dark)

    ncc, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps: list[_Comp] = []
    for k in range(1, ncc):
        cx, cy, cw, ch, area = (int(v) for v in stats[k])
        if area < 1:
            continue
        comps.append(_Comp(cx, cy, cx + cw, cy + ch, cw, ch, area))

    if len(comps) < 2:
        return _empty_result(orig_box, left_cut, right_cut)

    if left_cut:
        l_kind, l_box_loc, l_trim_loc = None, None, 0
    else:
        l_kind, l_box_loc, l_trim_loc = _check_side(comps, bw, bh, mask, "left")

    if right_cut:
        r_kind, r_box_loc, r_trim_loc = None, None, 0
    else:
        r_kind, r_box_loc, r_trim_loc = _check_side(comps, bw, bh, mask, "right")

    new_x0 = float(x0 + l_trim_loc) if l_kind is not None else bx0
    new_x1 = float(x0 + r_trim_loc) if r_kind is not None else bx1

    # Guard against trimming both sides into a degenerate box
    if new_x1 - new_x0 < 3.0:
        if r_kind is not None and l_kind is not None:
            # Prefer right side if conflict
            l_kind, l_box_loc, new_x0 = None, None, bx0
        else:
            return _empty_result(orig_box, left_cut, right_cut)

    def _make_side(
        kind: str | None,
        gbox_loc: tuple[int, int, int, int] | None,
        extent: int,
        cut: bool,
    ) -> SideResult:
        if kind is None or gbox_loc is None:
            return SideResult(None, 0, None, cut)
        gx0, gy0, gx1, gy1 = gbox_loc
        return SideResult(
            kind=kind,
            extent=max(0, extent),
            glyph_box=(x0 + gx0, y0 + gy0, x0 + gx1, y0 + gy1),
            cut_ink=cut,
        )

    l_ext = int(round(new_x0 - bx0)) if l_kind is not None else 0
    r_ext = int(round(bx1 - new_x1)) if r_kind is not None else 0
    if l_ext <= 0:
        l_kind, l_box_loc, new_x0, l_ext = None, None, bx0, 0
    if r_ext <= 0:
        r_kind, r_box_loc, new_x1, r_ext = None, None, bx1, 0

    return EdgePunctResult(
        box=orig_box,
        left=_make_side(l_kind, l_box_loc, l_ext, left_cut),
        right=_make_side(r_kind, r_box_loc, r_ext, right_cut),
        trimmed_box=(new_x0, by0, new_x1, by1),
    )


# ---------------------------------------------------------------------------
# Dataset loading & contact sheets
# ---------------------------------------------------------------------------


def _load_items(data: Path, split: str) -> list[dict[str, Any]]:
    splits = ("train", "val", "test") if split == "all" else (split,)
    manifest = data / "manifest.jsonl"
    if manifest.exists():
        rows = [
            json.loads(line)
            for line in manifest.open(encoding="utf-8")
            if line.strip()
        ]
        items: list[dict[str, Any]] = []
        for r in rows:
            sp = r.get("split")
            if sp not in splits:
                continue
            items.append(
                {
                    "image": data / r["image"],
                    "label": data / r["label"],
                    "split": sp,
                    "group": r.get("source_group", "all"),
                    "box_rules": r.get("box_rules", []),
                }
            )
        return items

    items = []
    for sp in splits:
        img_dir = data / "images" / sp
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() in IMG_EXT:
                items.append(
                    {
                        "image": img,
                        "label": data / "labels" / sp / (img.stem + ".txt"),
                        "split": sp,
                        "group": "all",
                        "box_rules": [],
                    }
                )
    return items


def _read_inline_boxes(
    lbl_path: Path, w: int, h: int
) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Return list of (label_index, (x0, y0, x1, y1)) for class 0 (inline) boxes."""
    out: list[tuple[int, tuple[float, float, float, float]]] = []
    if not lbl_path.exists():
        return out
    for idx, line in enumerate(lbl_path.read_text(encoding="utf-8").splitlines()):
        parts = line.split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        if cls_id != 0:
            continue
        cx, cy, bw, bh = map(float, parts[1:])
        box = (
            (cx - bw / 2.0) * w,
            (cy - bh / 2.0) * h,
            (cx + bw / 2.0) * w,
            (cy + bh / 2.0) * h,
        )
        out.append((idx, box))
    return out


def _render_contact_sheet(
    entries: list[dict[str, Any]],
    out_path: Path,
    cols: int = 4,
    tile_w: int = 360,
    tile_h: int = 120,
) -> None:
    """Render a grid of box-in-context crops (~1x box height margin) to PNG."""
    if not entries:
        return
    rows = (len(entries) + cols - 1) // cols
    header_h = 20
    cell_h = tile_h + header_h
    canvas = np.full((rows * cell_h, cols * tile_w, 3), 240, dtype=np.uint8)

    img_cache: dict[str, np.ndarray] = {}
    for idx, ent in enumerate(entries):
        r, c = divmod(idx, cols)
        oy, ox = r * cell_h, c * tile_w
        img_key = str(ent["image"])
        im = img_cache.get(img_key)
        if im is None:
            im = cv2.imread(img_key, cv2.IMREAD_COLOR)
            if im is None:
                continue
            if len(img_cache) > 16:
                img_cache.clear()
            img_cache[img_key] = im
        H, W = im.shape[:2]
        x0, y0, x1, y1 = ent["box"]
        bh = max(8.0, y1 - y0)
        pad_y = max(10, int(round(bh)))
        pad_x = max(14, int(round(bh)))
        cx0 = max(0, int(round(x0)) - pad_x)
        cy0 = max(0, int(round(y0)) - pad_y)
        cx1 = min(W, int(round(x1)) + pad_x)
        cy1 = min(H, int(round(y1)) + pad_y)
        crop = im[cy0:cy1, cx0:cx1].copy()
        ch, cw = crop.shape[:2]
        if ch <= 0 or cw <= 0:
            continue

        scale = min((tile_w - 8) / cw, (tile_h - 8) / ch)
        scale = max(1.0, min(4.0, scale)) if max(cw, ch) * 2 <= tile_w else scale
        nw = max(1, min(tile_w - 4, int(round(cw * scale))))
        nh = max(1, min(tile_h - 4, int(round(ch * scale))))
        interp = cv2.INTER_NEAREST if nw > cw else cv2.INTER_AREA
        resized = cv2.resize(crop, (nw, nh), interpolation=interp)
        sx = nw / cw
        sy = nh / ch

        def _tx(x: float) -> int:
            return int(round((x - cx0) * sx))

        def _ty(y: float) -> int:
            return int(round((y - cy0) * sy))

        # Draw original box in blue/cyan, trimmed box in green, flagged side in red
        ox0, oy0, ox1, oy1 = _tx(x0), _ty(y0), _tx(x1), _ty(y1)
        cv2.rectangle(resized, (ox0, oy0), (ox1, oy1), (220, 120, 0), 1)
        tx0, ty0, tx1, ty1 = (_tx(v) if i % 2 == 0 else _ty(v) for i, v in enumerate(ent["trimmed_box"]))
        res: EdgePunctResult = ent["result"]
        if res.left.kind is not None or res.right.kind is not None:
            cv2.rectangle(resized, (tx0, ty0), (tx1, ty1), (0, 180, 0), 1)
        if res.left.kind is not None:
            cv2.line(resized, (ox0, oy0), (ox0, oy1), (0, 0, 240), 2)
        if res.right.kind is not None:
            cv2.line(resized, (ox1, oy0), (ox1, oy1), (0, 0, 240), 2)

        px = ox + (tile_w - nw) // 2
        py = oy + header_h + (tile_h - nh) // 2
        canvas[py : py + nh, px : px + nw] = resized

        # Header strip
        bg_hdr = (255, 232, 232) if (res.left.kind or res.right.kind) else (235, 235, 235)
        cv2.rectangle(canvas, (ox, oy), (ox + tile_w - 1, oy + header_h - 1), bg_hdr, -1)
        cv2.rectangle(canvas, (ox, oy), (ox + tile_w - 1, oy + cell_h - 1), (180, 180, 180), 1)
        label = ent["caption"][:52]
        cv2.putText(
            canvas,
            label,
            (ox + 4, oy + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


# ---------------------------------------------------------------------------
# Subcommand: audit
# ---------------------------------------------------------------------------


def _cmd_audit(args: argparse.Namespace) -> int:
    data = Path(args.data)
    if not data.is_dir():
        print(f"error: dataset not found: {data}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "runs" / "label_audit" / args.name
    if out_dir.exists() or out_dir.is_symlink():
        print(f"error: output directory already exists: {out_dir}", file=sys.stderr)
        return 1

    items = _load_items(data, args.split)
    excl = set() if args.no_exclude else read_exclude(data)
    excl_groups = set(args.exclude_group or [])
    kept_items: list[dict[str, Any]] = []
    n_excl = 0
    for it in items:
        if Path(it["image"]).resolve() in excl or it["group"] in excl_groups:
            n_excl += 1
            continue
        kept_items.append(it)
    if not kept_items:
        print("error: no images to audit", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=False)

    csv_rows: list[list[Any]] = []
    flagged_pool: list[dict[str, Any]] = []
    unflagged_pool: list[dict[str, Any]] = []

    grp_stats: dict[str, dict[str, Any]] = collections.defaultdict(
        lambda: {
            "images": 0,
            "inline_boxes": 0,
            "left_flagged": 0,
            "right_flagged": 0,
            "either_flagged": 0,
            "both_flagged": 0,
            "left_cut_ink": 0,
            "right_cut_ink": 0,
            "left_kinds": collections.Counter(),
            "right_kinds": collections.Counter(),
        }
    )

    for it in kept_items:
        img_path = Path(it["image"])
        im = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        H, W = im.shape
        boxes = _read_inline_boxes(Path(it["label"]), W, H)
        grp = it["group"]
        gs = grp_stats[grp]
        gs["images"] += 1

        for lidx, box in boxes:
            res = edge_punct(im, box)
            gs["inline_boxes"] += 1
            lf = res.left.kind is not None
            rf = res.right.kind is not None
            if lf:
                gs["left_flagged"] += 1
                gs["left_kinds"][res.left.kind] += 1
            if rf:
                gs["right_flagged"] += 1
                gs["right_kinds"][res.right.kind] += 1
            if lf or rf:
                gs["either_flagged"] += 1
            if lf and rf:
                gs["both_flagged"] += 1
            if res.left.cut_ink:
                gs["left_cut_ink"] += 1
            if res.right.cut_ink:
                gs["right_cut_ink"] += 1

            csv_rows.append(
                [
                    it["split"],
                    grp,
                    img_path.name,
                    lidx,
                    f"{box[0]:.1f}",
                    f"{box[1]:.1f}",
                    f"{box[2]:.1f}",
                    f"{box[3]:.1f}",
                    res.left.kind or "",
                    res.left.extent,
                    int(res.left.cut_ink),
                    res.right.kind or "",
                    res.right.extent,
                    int(res.right.cut_ink),
                    f"{res.trimmed_box[0]:.1f}",
                    f"{res.trimmed_box[1]:.1f}",
                    f"{res.trimmed_box[2]:.1f}",
                    f"{res.trimmed_box[3]:.1f}",
                ]
            )

            parts = []
            if lf:
                parts.append(f"L:{res.left.kind}({res.left.extent})")
            if rf:
                parts.append(f"R:{res.right.kind}({res.right.extent})")
            if not parts:
                cuts = []
                if res.left.cut_ink:
                    cuts.append("Lcut")
                if res.right.cut_ink:
                    cuts.append("Rcut")
                parts.append("clean" + (f" [{','.join(cuts)}]" if cuts else ""))
            entry = {
                "image": img_path,
                "box": box,
                "trimmed_box": res.trimmed_box,
                "result": res,
                "caption": f"{img_path.stem} #{lidx} | {' '.join(parts)}",
            }
            if lf or rf:
                flagged_pool.append(entry)
            else:
                unflagged_pool.append(entry)

    with (out_dir / "boxes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "split",
                "source_group",
                "image",
                "label_index",
                "x0",
                "y0",
                "x1",
                "y1",
                "left_kind",
                "left_extent",
                "left_cut_ink",
                "right_kind",
                "right_extent",
                "right_cut_ink",
                "trim_x0",
                "trim_y0",
                "trim_x1",
                "trim_y1",
            ]
        )
        w.writerows(csv_rows)

    def _summarize(st: dict[str, Any]) -> dict[str, Any]:
        n = st["inline_boxes"]
        denom = n if n > 0 else 1
        return {
            "images": st["images"],
            "inline_boxes": n,
            "left_flagged": st["left_flagged"],
            "left_rate": round(st["left_flagged"] / denom, 4) if n else 0.0,
            "right_flagged": st["right_flagged"],
            "right_rate": round(st["right_flagged"] / denom, 4) if n else 0.0,
            "either_flagged": st["either_flagged"],
            "either_rate": round(st["either_flagged"] / denom, 4) if n else 0.0,
            "both_flagged": st["both_flagged"],
            "left_cut_ink": st["left_cut_ink"],
            "right_cut_ink": st["right_cut_ink"],
            "left_kinds": dict(sorted(st["left_kinds"].items())),
            "right_kinds": dict(sorted(st["right_kinds"].items())),
        }

    total_st = {
        "images": sum(s["images"] for s in grp_stats.values()),
        "inline_boxes": sum(s["inline_boxes"] for s in grp_stats.values()),
        "left_flagged": sum(s["left_flagged"] for s in grp_stats.values()),
        "right_flagged": sum(s["right_flagged"] for s in grp_stats.values()),
        "either_flagged": sum(s["either_flagged"] for s in grp_stats.values()),
        "both_flagged": sum(s["both_flagged"] for s in grp_stats.values()),
        "left_cut_ink": sum(s["left_cut_ink"] for s in grp_stats.values()),
        "right_cut_ink": sum(s["right_cut_ink"] for s in grp_stats.values()),
        "left_kinds": sum((s["left_kinds"] for s in grp_stats.values()), collections.Counter()),
        "right_kinds": sum((s["right_kinds"] for s in grp_stats.values()), collections.Counter()),
    }
    report = {
        "data": str(data),
        "split": args.split,
        "excluded_images": n_excl,
        "exclude_groups": sorted(excl_groups),
        "seed": args.seed,
        "total": _summarize(total_st),
        "groups": {g: _summarize(grp_stats[g]) for g in sorted(grp_stats)},
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    if not args.no_sheets:
        rng = random.Random(args.seed)
        f_sample = (
            flagged_pool
            if len(flagged_pool) <= args.n_flagged
            else rng.sample(flagged_pool, args.n_flagged)
        )
        u_sample = (
            unflagged_pool
            if len(unflagged_pool) <= args.n_unflagged
            else rng.sample(unflagged_pool, args.n_unflagged)
        )
        _render_contact_sheet(f_sample, out_dir / "flagged_sheet.png")
        _render_contact_sheet(u_sample, out_dir / "unflagged_sheet.png")

    tot = report["total"]
    print(
        f"audit {data.name} [{args.split}]: {tot['images']} imgs, {tot['inline_boxes']} inline | "
        f"L={tot['left_flagged']} ({tot['left_rate']*100:.2f}%) "
        f"R={tot['right_flagged']} ({tot['right_rate']*100:.2f}%) "
        f"either={tot['either_flagged']} ({tot['either_rate']*100:.2f}%) | "
        f"cut_ink L={tot['left_cut_ink']} R={tot['right_cut_ink']} -> {out_dir}"
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: validate (text_lines ground truth)
# ---------------------------------------------------------------------------


def _strip_tex_outer(s: str) -> str:
    """Strip spaces, TeX spacing commands, and balanced outer braces."""
    prev = None
    out = s.strip()
    while prev != out:
        prev = out
        out = out.strip()
        out = re.sub(r"^(\\[,;:\! ]|\\q?quad|~)+", "", out)
        out = re.sub(r"(\\[,;:\! ]|\\q?quad|~)+$", "", out)
        if len(out) >= 2 and out[0] == "{" and out[-1] == "}":
            depth = 0
            balanced = True
            for i, ch in enumerate(out):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                if depth == 0 and i < len(out) - 1:
                    balanced = False
                    break
            if balanced:
                out = out[1:-1]
    return out


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else None
    rec = tp / (tp + fn) if (tp + fn) > 0 else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4) if prec is not None else None,
        "recall": round(rec, 4) if rec is not None else None,
    }


def _cmd_validate(args: argparse.Namespace) -> int:
    data = Path(args.data)
    manifest_p = data / "manifest.jsonl"
    if not manifest_p.exists():
        print(f"error: manifest.jsonl not found under {data}", file=sys.stderr)
        return 1

    excl = set() if args.no_exclude else read_exclude(data)
    rows = [
        json.loads(line)
        for line in manifest_p.open(encoding="utf-8")
        if line.strip()
    ]
    rows = [r for r in rows if r.get("split") == args.split]

    # Counters for GT-1 (PRD source-only) and GT-2 (DOM overlap + untrimmed source)
    gt1 = collections.defaultdict(lambda: collections.Counter())
    gt2 = collections.defaultdict(lambda: collections.Counter())
    gt1_grp = collections.defaultdict(lambda: collections.Counter())
    gt2_grp = collections.defaultdict(lambda: collections.Counter())

    n_imgs = 0
    n_inline_total = 0
    n_nosrc = 0
    n_eval = 0
    flagged_sheets: list[dict[str, Any]] = []
    dom_fp_samples: list[dict[str, Any]] = []

    for r in rows:
        img_p = (data / r["image"]).resolve()
        if img_p in excl:
            continue
        stem = img_p.stem
        tl_p = data / "text_lines" / args.split / f"{stem}.json"
        if not tl_p.exists():
            continue
        im = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        n_imgs += 1
        rules = r.get("box_rules", [])
        tl = json.loads(tl_p.read_text(encoding="utf-8"))
        grp = r.get("source_group", "?")

        seen_idx: set[int] = set()
        for line in tl.get("lines", []):
            segs = line.get("segments", [])
            for i, seg in enumerate(segs):
                if seg.get("type") != "formula" or seg.get("cls") != 0:
                    continue
                idx = seg.get("label_index")
                if idx is None or idx in seen_idx:
                    continue
                seen_idx.add(idx)
                n_inline_total += 1

                src = seg.get("source")
                if not src:
                    n_nosrc += 1
                    continue
                n_eval += 1

                fb = tuple(float(v) for v in seg["box"])
                res = edge_punct(im, fb)
                pred_l = res.left.kind is not None
                pred_r = res.right.kind is not None
                pred_any = pred_l or pred_r

                # GT-1: PRD source-only
                st = _strip_tex_outer(src)
                is_ellipsis = st.endswith("...") or st.endswith(r"\dots") or st.endswith(r"\ldots") or st.endswith(r"\cdots")
                src_l = len(st) > 0 and st[0] in PUNCT_CHARS
                src_r = len(st) > 0 and st[-1] in PUNCT_CHARS and not is_ellipsis
                src_any = src_l or src_r

                # GT-2: DOM overlap or untrimmed source punctuation
                rule = rules[idx] if idx < len(rules) else ""
                untrimmed_src_r = src_r and ("+trim_punct" not in rule)
                untrimmed_src_l = src_l and ("+trim_punct" not in rule)

                dom_r = untrimmed_src_r
                if i + 1 < len(segs) and segs[i + 1].get("type") == "text":
                    nt = segs[i + 1].get("text", "")
                    if nt and nt[0] in (PUNCT_CHARS | QUOTE_CHARS) and fb[2] > segs[i + 1]["box"][0]:
                        dom_r = True
                dom_l = untrimmed_src_l
                if i - 1 >= 0 and segs[i - 1].get("type") == "text":
                    pt = segs[i - 1].get("text", "")
                    if pt and pt[-1] in (PUNCT_CHARS | QUOTE_CHARS) and segs[i - 1]["box"][2] > fb[0]:
                        dom_l = True
                dom_any = dom_l or dom_r

                def _upd(tbl: dict, side_k: str, p: bool, g: bool) -> None:
                    if p and g:
                        tbl[side_k]["tp"] += 1
                    elif p and not g:
                        tbl[side_k]["fp"] += 1
                    elif not p and g:
                        tbl[side_k]["fn"] += 1

                _upd(gt1, "left", pred_l, src_l)
                _upd(gt1, "right", pred_r, src_r)
                _upd(gt1, "either", pred_any, src_any)
                _upd(gt1_grp, grp, pred_any, src_any)

                _upd(gt2, "left", pred_l, dom_l)
                _upd(gt2, "right", pred_r, dom_r)
                _upd(gt2, "either", pred_any, dom_any)
                _upd(gt2_grp, grp, pred_any, dom_any)

                if pred_any:
                    tag = "TP" if dom_any else "DOM_FP"
                    side_str = []
                    if pred_l:
                        side_str.append(f"L:{res.left.kind}")
                    if pred_r:
                        side_str.append(f"R:{res.right.kind}")
                    flagged_sheets.append(
                        {
                            "image": img_p,
                            "box": fb,
                            "trimmed_box": res.trimmed_box,
                            "result": res,
                            "caption": f"{tag} {stem}#{idx} {'+'.join(side_str)} {src[:20]}",
                        }
                    )
                    if not dom_any:
                        dom_fp_samples.append(
                            {
                                "stem": stem,
                                "idx": idx,
                                "group": grp,
                                "source": src,
                                "left": res.left.kind,
                                "right": res.right.kind,
                            }
                        )

    summary = {
        "data": str(data),
        "split": args.split,
        "images": n_imgs,
        "inline_total": n_inline_total,
        "skipped_no_source": n_nosrc,
        "evaluated_with_source": n_eval,
        "flagged_total": len(flagged_sheets),
        "gt_source_only": {
            "sides": {k: _prf(gt1[k]["tp"], gt1[k]["fp"], gt1[k]["fn"]) for k in ("left", "right", "either")},
            "groups": {g: _prf(gt1_grp[g]["tp"], gt1_grp[g]["fp"], gt1_grp[g]["fn"]) for g in sorted(gt1_grp)},
        },
        "gt_dom_overlap": {
            "sides": {k: _prf(gt2[k]["tp"], gt2[k]["fp"], gt2[k]["fn"]) for k in ("left", "right", "either")},
            "groups": {g: _prf(gt2_grp[g]["tp"], gt2_grp[g]["fp"], gt2_grp[g]["fn"]) for g in sorted(gt2_grp)},
        },
        "dom_fp_samples": dom_fp_samples[:40],
    }

    print(
        f"validate {data.name} [{args.split}]: imgs={n_imgs}, eval_with_src={n_eval} "
        f"(skipped_no_src={n_nosrc}), flagged={len(flagged_sheets)}"
    )
    for label, block in (("GT-1 (PRD source-only)", summary["gt_source_only"]), ("GT-2 (DOM overlap + untrimmed source)", summary["gt_dom_overlap"])):
        print(f"\n  {label}:")
        for k in ("left", "right", "either"):
            s = block["sides"][k]
            p_str = f"{s['precision']:.4f}" if s["precision"] is not None else "n/a"
            r_str = f"{s['recall']:.4f}" if s["recall"] is not None else "n/a"
            print(f"    side={k:6s}  TP={s['tp']:3d} FP={s['fp']:3d} FN={s['fn']:3d}  P={p_str}  R={r_str}")
        for g, s in block["groups"].items():
            p_str = f"{s['precision']:.4f}" if s["precision"] is not None else "n/a"
            r_str = f"{s['recall']:.4f}" if s["recall"] is not None else "n/a"
            print(f"    grp={g:13s} TP={s['tp']:3d} FP={s['fp']:3d} FN={s['fn']:3d}  P={p_str}  R={r_str}")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.fp_sheet and flagged_sheets:
        _render_contact_sheet(flagged_sheets, Path(args.fp_sheet), cols=4)
        print(f"\nwrote flagged sheet ({len(flagged_sheets)} tiles) -> {args.fp_sheet}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_aud = sub.add_parser("audit", help="audit inline boxes of a dataset split")
    ap_aud.add_argument("--data", required=True, help="dataset directory")
    ap_aud.add_argument("--split", default="val", choices=["train", "val", "test", "all"])
    ap_aud.add_argument("--name", required=True, help="new output name under runs/label_audit/")
    ap_aud.add_argument("--out-dir", default=None, help="explicit output dir (must not exist)")
    ap_aud.add_argument("--no-exclude", action="store_true", help="do not skip exclude.txt images")
    ap_aud.add_argument("--exclude-group", action="append", default=[], help="source_group to skip")
    ap_aud.add_argument("--seed", type=int, default=42)
    ap_aud.add_argument("--n-flagged", type=int, default=48)
    ap_aud.add_argument("--n-unflagged", type=int, default=24)
    ap_aud.add_argument("--no-sheets", action="store_true", help="skip rendering contact sheets")

    ap_val = sub.add_parser("validate", help="validate against text_lines/*.json ground truth")
    ap_val.add_argument("--data", required=True, help="dataset directory with text_lines/*.json")
    ap_val.add_argument("--split", default="train", choices=["train", "val"])
    ap_val.add_argument("--no-exclude", action="store_true", help="do not skip exclude.txt images")
    ap_val.add_argument("--out", default=None, help="optional JSON output path")
    ap_val.add_argument("--fp-sheet", default=None, help="optional contact sheet of all flagged boxes")

    args = ap.parse_args()
    if args.cmd == "audit":
        return _cmd_audit(args)
    return _cmd_validate(args)


if __name__ == "__main__":
    raise SystemExit(main())
