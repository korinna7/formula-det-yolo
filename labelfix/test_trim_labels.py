#!/usr/bin/env python3
"""Synthetic CPU-only tests for labelfix/trim_labels.py."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.dataset import read_exclude  # noqa: E402
from labelfix.edge_punct import edge_punct  # noqa: E402
from labelfix.test_edge_punct import _render_text  # noqa: E402


def _paste(
    canvas: np.ndarray,
    src: np.ndarray,
    sb: tuple[float, float, float, float],
    ox: int,
    oy: int,
) -> tuple[float, float, float, float]:
    sx0, sy0, sx1, sy1 = (int(v) for v in sb)
    h, w = sy1 - sy0, sx1 - sx0
    canvas[oy : oy + h, ox : ox + w] = src[sy0:sy1, sx0:sx1]
    return (float(ox), float(oy), float(ox + w), float(oy + h))


def _yolo_line(cls_id: int, box: tuple[float, float, float, float], w: int, h: int) -> str:
    xc = (box[0] + box[2]) / 2.0 / w
    yc = (box[1] + box[3]) / 2.0 / h
    bw = (box[2] - box[0]) / w
    bh = (box[3] - box[1]) / h
    return f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n"


def _decode_yolo_box(line: str, w: int, h: int) -> tuple[int, tuple[float, float, float, float]]:
    parts = line.split()
    cls_id = int(parts[0])
    cx, cy, bw, bh = map(float, parts[1:])
    return cls_id, (
        (cx - bw / 2.0) * w,
        (cy - bh / 2.0) * h,
        (cx + bw / 2.0) * w,
        (cy + bh / 2.0) * h,
    )


def test_trim_labels_e2e() -> None:
    with tempfile.TemporaryDirectory(prefix="trim-labels-test-") as td:
        tmp = Path(td)
        src = tmp / "src_ds"
        for sp in ("train", "val"):
            (src / "images" / sp).mkdir(parents=True)
            (src / "labels" / sp).mkdir(parents=True)
        (src / "text_lines" / "val").mkdir(parents=True)

        # Train image: inline "y." (trimmed) + clean "x_1" (untouched)
        tr_im = np.full((120, 320), 248, dtype=np.uint8)
        g_yper, b_yper = _render_text("y.", dark=False)
        g_xsub, b_xsub = _render_text("x", dark=False, sub_text="1")
        tr_b0 = _paste(tr_im, g_yper, b_yper, 20, 20)
        tr_b1 = _paste(tr_im, g_xsub, b_xsub, 160, 20)
        cv2.imwrite(str(src / "images" / "train" / "tr0.png"), tr_im)
        H_tr, W_tr = tr_im.shape
        tr_lbl_text = _yolo_line(0, tr_b0, W_tr, H_tr) + _yolo_line(0, tr_b1, W_tr, H_tr)
        (src / "labels" / "train" / "tr0.txt").write_text(tr_lbl_text, encoding="utf-8")

        # Val image:
        # 0: inline "x," -> pixel trimmed (comma)
        # 1: inline "k!" -> excl skipped, line unchanged
        # 2: inline "x_1" -> clean, line unchanged
        # 3: isolated "y." -> cls 1 unchanged
        # 4: inline "z," where box right edge slices into the comma (cut_ink=True so
        #    pixel-only edge_punct misses it, while DOM text_lines catches it)
        val_im = np.full((260, 480), 248, dtype=np.uint8)
        g0, b0 = _render_text("x,", dark=False)
        g1, b1 = _render_text("k!", dark=False)
        g2, b2 = _render_text("x", dark=False, sub_text="1")
        g3, b3 = _render_text("y.", dark=False)
        g4, b4 = _render_text("z,", dark=False)

        vb0 = _paste(val_im, g0, b0, 20, 20)
        vb1 = _paste(val_im, g1, b1, 160, 20)
        vb2 = _paste(val_im, g2, b2, 300, 20)
        vb3 = _paste(val_im, g3, b3, 20, 100)
        vb4_full = _paste(val_im, g4, b4, 20, 180)
        # Find the comma component inside vb4_full and slice 1 px into its right side
        res4 = edge_punct(val_im, vb4_full)
        assert res4.right.kind == "comma" and res4.right.glyph_box is not None
        comma_gx0, _, comma_gx1, _ = res4.right.glyph_box
        # Ensure slicing right through the comma triggers cut_ink=True in edge_punct
        vb4_sliced = (vb4_full[0], vb4_full[1], float(comma_gx1 - 1), vb4_full[3])
        res4_sliced = edge_punct(val_im, vb4_sliced)
        assert res4_sliced.right.kind is None, f"Expected pixel edge_punct miss, got {res4_sliced}"

        cv2.imwrite(str(src / "images" / "val" / "val0.png"), val_im)
        H_v, W_v = val_im.shape
        val_lbl_lines = [
            _yolo_line(0, vb0, W_v, H_v),
            _yolo_line(0, vb1, W_v, H_v),
            _yolo_line(0, vb2, W_v, H_v),
            _yolo_line(1, vb3, W_v, H_v),
            _yolo_line(0, vb4_sliced, W_v, H_v),
        ]
        (src / "labels" / "val" / "val0.txt").write_text("".join(val_lbl_lines), encoding="utf-8")

        # Metadata: exclude.txt, manifest.jsonl, text_lines/val/val0.json
        (src / "exclude.txt").write_text("images/train/tr0.png\n", encoding="utf-8")
        (src / "manifest.jsonl").write_text(
            json.dumps({
                "split": "val",
                "image": "images/val/val0.png",
                "label": "labels/val/val0.txt",
                "source_group": "unit_test",
            }) + "\n",
            encoding="utf-8",
        )
        tl_payload = {
            "image": "images/val/val0.png",
            "lines": [
                {
                    "segments": [
                        {"type": "formula", "cls": 0, "label_index": 4, "box": list(vb4_sliced)},
                        {
                            "type": "text",
                            "text": ", and",
                            "box": [float(comma_gx0), vb4_sliced[1], float(comma_gx0 + 40), vb4_sliced[3]],
                        },
                    ]
                }
            ],
        }
        (src / "text_lines" / "val" / "val0.json").write_text(
            json.dumps(tl_payload), encoding="utf-8"
        )

        # Run trim_labels with DOM enabled
        out = tmp / "trimmed_ds"
        sheets = tmp / "sheets"
        cmd = [
            sys.executable,
            "labelfix/trim_labels.py",
            "--data",
            str(src),
            "--name",
            "trimmed_ds",
            "--out-dir",
            str(out),
            "--sheet-dir",
            str(sheets),
            "--seed",
            "42",
        ]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert proc.returncode == 0, f"trim_labels failed:\n{proc.stdout}\n{proc.stderr}"

        # Overwrite refusal
        proc_dup = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert proc_dup.returncode != 0, "Expected overwrite refusal"

        # YAML & README checks
        yaml_text = (out / "dataset.yaml").read_text(encoding="utf-8")
        assert not any(ln.strip().startswith("path:") for ln in yaml_text.splitlines())
        assert "0: inline_formula" in yaml_text and "1: isolated_formula" in yaml_text
        readme_text = (out / "README.md").read_text(encoding="utf-8")
        assert "labelfix/trim_labels.py" in readme_text

        # Relative symlinks & metadata carryover
        for sp, fname in (("train", "tr0.png"), ("val", "val0.png")):
            img_link = out / "images" / sp / fname
            assert img_link.is_symlink()
            assert not os.path.isabs(os.readlink(img_link))
            assert img_link.resolve() == (src / "images" / sp / fname).resolve()
        tl_link = out / "text_lines"
        assert tl_link.is_symlink() and not os.path.isabs(os.readlink(tl_link))
        assert (out / "exclude.txt").is_file()
        assert (out / "manifest.jsonl").is_file()
        assert (out / "images" / "train" / "tr0.png").resolve() in read_exclude(out)

        # Contact sheets generated
        assert (sheets / "trimmed_sheet.png").is_file()
        assert (sheets / "dom_extra_sheet.png").is_file()

        # Check train label: box 0 trimmed, box 1 verbatim
        tr_out_lines = (out / "labels" / "train" / "tr0.txt").read_text(encoding="utf-8").splitlines(keepends=True)
        _, tr_b0_new = _decode_yolo_box(tr_out_lines[0], W_tr, H_tr)
        assert tr_b0_new[2] < tr_b0[2] - 1.5
        assert edge_punct(tr_im, tr_b0_new).right.kind is None
        assert tr_out_lines[1] == _yolo_line(0, tr_b1, W_tr, H_tr)

        # Check val labels
        val_out_lines = (out / "labels" / "val" / "val0.txt").read_text(encoding="utf-8").splitlines(keepends=True)
        assert len(val_out_lines) == 5
        _, vb0_new = _decode_yolo_box(val_out_lines[0], W_v, H_v)
        assert vb0_new[2] < vb0[2] - 1.5
        assert edge_punct(val_im, vb0_new).right.kind is None
        assert val_out_lines[1] == val_lbl_lines[1], "excl box k! must stay verbatim"
        assert val_out_lines[2] == val_lbl_lines[2], "clean inline box must stay verbatim"
        assert val_out_lines[3] == val_lbl_lines[3], "isolated box must stay verbatim"
        _, vb4_new = _decode_yolo_box(val_out_lines[4], W_v, H_v)
        assert vb4_new[2] < vb4_sliced[2] - 1.0, f"DOM extra trim expected on vb4: {vb4_sliced} -> {vb4_new}"
        assert vb4_new[2] <= comma_gx0 + 1.0

        # Check --no-dom leaves vb4_sliced verbatim
        out_nodom = tmp / "trimmed_nodom"
        proc_nd = subprocess.run(
            [
                sys.executable,
                "labelfix/trim_labels.py",
                "--data",
                str(src),
                "--name",
                "trimmed_nodom",
                "--out-dir",
                str(out_nodom),
                "--no-dom",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert proc_nd.returncode == 0, proc_nd.stderr
        nd_lines = (out_nodom / "labels" / "val" / "val0.txt").read_text(encoding="utf-8").splitlines(keepends=True)
        assert nd_lines[4] == val_lbl_lines[4], "--no-dom must leave DOM-only overlap untrimmed"


def main() -> int:
    test_trim_labels_e2e()
    print("ALL TRIM_LABELS TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
