#!/usr/bin/env python3
"""Synthetic tests for labelfix/edge_punct.py (CPU only, no real datasets)."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from labelfix.edge_punct import edge_punct  # noqa: E402

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    raise RuntimeError("No DejaVu TrueType font found under /usr/share/fonts")


def _render_text(
    text: str,
    *,
    dark: bool = False,
    font_size: int = 24,
    pad: int = 12,
    sub_text: str | None = None,
    sup_text: str | None = None,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Render a synthetic formula snippet with tight box + surrounding background."""
    bg = 26 if dark else 248
    fg = 235 if dark else 18
    font = _load_font(font_size)
    sub_font = _load_font(max(10, int(round(font_size * 0.62))))

    W, H = 220, 80
    pil_im = Image.new("L", (W, H), bg)
    draw = ImageDraw.Draw(pil_im)

    x_cursor = pad + 18
    y_base = 24
    draw.text((x_cursor, y_base), text, fill=fg, font=font)
    bbox = draw.textbbox((x_cursor, y_base), text, font=font)
    x_end = bbox[2]

    if sub_text is not None:
        draw.text((x_end + 1, y_base + int(round(font_size * 0.45))), sub_text, fill=fg, font=sub_font)
    if sup_text is not None:
        draw.text((x_end + 1, y_base - int(round(font_size * 0.15))), sup_text, fill=fg, font=sub_font)

    arr = np.array(pil_im, dtype=np.uint8)
    diff = (arr.astype(np.int16) - bg) if dark else (bg - arr.astype(np.int16))
    ys, xs = np.where(diff > 20)
    assert len(xs) > 0, f"No ink rendered for {text!r}"
    box = (
        float(max(0, int(xs.min()) - 2)),
        float(max(0, int(ys.min()) - 2)),
        float(min(W, int(xs.max()) + 3)),
        float(min(H, int(ys.max()) + 3)),
    )
    return arr, box


def test_positives_light_and_dark() -> None:
    right_cases = [
        ("x,", "comma"),
        ("y.", "period"),
        ("a:", "colon"),
        ("x;", "semicolon"),
        ("x!", "excl"),
        ("x?", "quest"),
    ]
    for dark in (False, True):
        theme = "dark" if dark else "light"
        for txt, expected_kind in right_cases:
            gray, box = _render_text(txt, dark=dark)
            res = edge_punct(gray, box)
            assert res.right.kind == expected_kind, (
                f"[{theme}] {txt!r}: expected right={expected_kind}, got {res.right}"
            )
            assert res.left.kind is None, (
                f"[{theme}] {txt!r}: unexpected left={res.left}"
            )
            assert res.right.extent >= 2
            assert res.trimmed_box[2] < box[2]
            assert res.trimmed_box[0] == box[0]

        # Left opening double quote
        gray, box = _render_text('"x', dark=dark)
        res = edge_punct(gray, box)
        assert res.left.kind == "quote", (
            f"[{theme}] '\"x': expected left=quote, got {res.left}"
        )
        assert res.right.kind is None
        assert res.trimmed_box[0] > box[0]


def test_negatives_light_and_dark() -> None:
    neg_specs = [
        ("x", None, None, "single"),
        ("x", "1", None, "x_1"),
        ("x", None, "2", "x^2"),
        ("f'", None, None, "f'"),
        ("x·", None, None, "x\\cdot"),
        ("x...", None, None, "x\\dots"),
        ("x\u2026", None, None, "x\\ldots"),
        ("f(x)", None, None, "f(x)"),
        ("x]", None, None, "x]"),
        ("x}", None, None, "x}"),
        ("a+i", None, None, "a+i"),
        ("x-", None, None, "x-"),
    ]
    for dark in (False, True):
        theme = "dark" if dark else "light"
        for txt, sub_t, sup_t, label in neg_specs:
            gray, box = _render_text(txt, dark=dark, sub_text=sub_t, sup_text=sup_t)
            res = edge_punct(gray, box)
            assert res.left.kind is None and res.right.kind is None, (
                f"[{theme}] negative {label!r} falsely flagged: L={res.left} R={res.right}"
            )
            assert res.trimmed_box == box


def test_cut_ink_and_bgr_input() -> None:
    gray, box = _render_text("x + y", dark=False)
    # Slice through the right edge of 'y'
    sliced_box = (box[0], box[1], box[2] - 4.0, box[3])
    res_sliced = edge_punct(gray, sliced_box)
    assert res_sliced.right.cut_ink is True, f"Expected right.cut_ink=True, got {res_sliced}"
    assert res_sliced.right.kind is None

    res_clean = edge_punct(gray, box)
    assert res_clean.left.cut_ink is False and res_clean.right.cut_ink is False

    # 3-channel BGR crop works identically
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    gray_p, box_p = _render_text("y.", dark=False)
    bgr_p = cv2.cvtColor(gray_p, cv2.COLOR_GRAY2BGR)
    assert edge_punct(bgr_p, box_p).right.kind == "period"
    assert edge_punct(bgr, box).right.kind is None


def test_audit_cli_e2e() -> None:
    with tempfile.TemporaryDirectory(prefix="edge-punct-test-") as td:
        tmp = Path(td)
        ds = tmp / "mini_ds"
        (ds / "images" / "val").mkdir(parents=True)
        (ds / "labels" / "val").mkdir(parents=True)

        # Image 0: two inline boxes ("x," and "x_1") + one isolated box ("y.") ignored by audit
        im = np.full((180, 420), 248, dtype=np.uint8)
        g1, b1 = _render_text("x,", dark=False)
        g2, b2 = _render_text("x", dark=False, sub_text="1")
        g3, b3 = _render_text("y.", dark=False)

        def _paste(src: np.ndarray, sb: tuple[float, float, float, float], ox: int, oy: int) -> tuple[float, float, float, float]:
            sx0, sy0, sx1, sy1 = [int(v) for v in sb]
            h, w = sy1 - sy0, sx1 - sx0
            im[oy : oy + h, ox : ox + w] = src[sy0:sy1, sx0:sx1]
            return (float(ox), float(oy), float(ox + w), float(oy + h))

        pb1 = _paste(g1, b1, 20, 20)
        pb2 = _paste(g2, b2, 160, 20)
        pb3 = _paste(g3, b3, 20, 100)
        cv2.imwrite(str(ds / "images" / "val" / "sample.png"), im)

        H, W = im.shape
        def _yolo(cls_id: int, bx: tuple[float, float, float, float]) -> str:
            xc = (bx[0] + bx[2]) / 2.0 / W
            yc = (bx[1] + bx[3]) / 2.0 / H
            bw = (bx[2] - bx[0]) / W
            bh = (bx[3] - bx[1]) / H
            return f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n"

        (ds / "labels" / "val" / "sample.txt").write_text(
            _yolo(0, pb1) + _yolo(0, pb2) + _yolo(1, pb3), encoding="utf-8"
        )

        out_dir = tmp / "audit_out"
        cmd = [
            sys.executable,
            "labelfix/edge_punct.py",
            "audit",
            "--data",
            str(ds),
            "--split",
            "val",
            "--name",
            "mini",
            "--out-dir",
            str(out_dir),
        ]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert proc.returncode == 0, f"audit failed:\n{proc.stdout}\n{proc.stderr}"

        rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        assert rep["total"]["images"] == 1
        assert rep["total"]["inline_boxes"] == 2
        assert rep["total"]["right_flagged"] == 1
        assert rep["total"]["right_kinds"] == {"comma": 1}

        rows = list(csv.DictReader((out_dir / "boxes.csv").open(encoding="utf-8")))
        assert len(rows) == 2
        assert (out_dir / "flagged_sheet.png").is_file()
        assert (out_dir / "unflagged_sheet.png").is_file()

        # Refuse overwrite on rerun
        proc2 = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert proc2.returncode != 0, "Expected overwrite refusal on existing out_dir"


def main() -> int:
    test_positives_light_and_dark()
    test_negatives_light_and_dark()
    test_cut_ink_and_bgr_input()
    test_audit_cli_e2e()
    print("ALL EDGE_PUNCT TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
