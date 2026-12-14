#!/usr/bin/env python3
"""Synthetic CPU-only tests for labelfix/tighten_labels.py."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tighten_labels import tighten_box  # noqa: E402


def test_shrinks_to_ink_with_pad() -> None:
    img = np.full((100, 200, 3), 255, np.uint8)
    img[40:52, 60:90] = 0  # "glyph"
    nb = tighten_box(img, (50.0, 30.0, 100.0, 70.0), thresh=40, pad=1, min_ink=3)
    assert nb == (59.0, 39.0, 91.0, 53.0), nb


def test_never_grows_and_keeps_empty() -> None:
    img = np.full((100, 200, 3), 255, np.uint8)
    img[40:52, 60:90] = 0
    nb = tighten_box(img, (62.0, 30.0, 88.0, 70.0), thresh=40, pad=1, min_ink=3)
    assert nb == (62.0, 39.0, 88.0, 53.0), nb
    assert tighten_box(img, (120.0, 10.0, 160.0, 30.0), thresh=40, pad=1, min_ink=3) is None


def test_dark_theme() -> None:
    img = np.full((100, 200, 3), 30, np.uint8)
    img[45:50, 70:80] = 220
    nb = tighten_box(img, (60.0, 30.0, 100.0, 70.0), thresh=40, pad=0, min_ink=3)
    assert nb == (70.0, 45.0, 80.0, 50.0), nb


def test_cli_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src"
        (src / "images" / "train").mkdir(parents=True)
        (src / "labels" / "train").mkdir(parents=True)
        (src / "images" / "val").mkdir(parents=True)
        (src / "labels" / "val").mkdir(parents=True)
        img = np.full((100, 200, 3), 255, np.uint8)
        img[40:52, 60:90] = 0
        cv2.imwrite(str(src / "images" / "train" / "a.png"), img)
        (src / "labels" / "train" / "a.txt").write_text("0 0.375 0.5 0.25 0.4\n", encoding="utf-8")
        cv2.imwrite(str(src / "images" / "val" / "b.png"), img)
        (src / "labels" / "val" / "b.txt").write_text("", encoding="utf-8")
        out = Path(td) / "out"
        subprocess.run(
            [sys.executable, str(ROOT / "labelfix" / "tighten_labels.py"), "--data", str(src), "--name", "out", "--out-dir", str(out)],
            check=True, capture_output=True, text=True,
        )
        cls, cx, cy, w, h = (float(v) for v in (out / "labels" / "train" / "a.txt").read_text().split())
        assert cls == 0 and abs(w * 200 - 32) < 1e-3 and abs(h * 100 - 14) < 1e-3
        assert (out / "labels" / "val" / "b.txt").read_text() == ""
        assert (out / "images" / "train" / "a.png").is_symlink()
        assert (out / "dataset.yaml").is_file()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
