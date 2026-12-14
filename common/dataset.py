#!/usr/bin/env python3
"""Shared constants and helpers for dataset builders and evaluation tools."""
from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from common.link_data import shared_data_root  # noqa: E402

NAMES = {0: "inline_formula", 1: "isolated_formula"}


def find_ibem_txt(img_path: Path) -> Path | None:
    """Find the matching IBEM annotation file for a page image."""
    cand1 = img_path.with_suffix(".txt")
    if cand1.exists():
        return cand1
    cand2 = img_path.parent / (img_path.stem.replace("-page", "-color_page") + ".txt")
    if cand2.exists():
        return cand2
    cand3 = img_path.parent / (img_path.stem.replace("page", "color_page") + ".txt")
    if cand3.exists():
        return cand3
    return None


def parse_ibem_boxes(
    txt_path: Path, img_w: int, img_h: int
) -> list[tuple[int, float, float, float, float]]:
    """Parse IBEM relative coordinates into raw unrounded pixel boxes (cls_id, x0, y0, x1, y1)."""
    boxes: list[tuple[int, float, float, float, float]] = []
    if not txt_path.exists():
        return boxes
    with txt_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [float(p) for p in line.split()]
            if len(parts) >= 5:
                x_rel, y_rel, w_rel, h_rel, raw_cls = (
                    parts[0],
                    parts[1],
                    parts[2],
                    parts[3],
                    int(parts[4]),
                )
                x0 = (x_rel / 100.0) * img_w
                y0 = (y_rel / 100.0) * img_h
                x1 = x0 + (w_rel / 100.0) * img_w
                y1 = y0 + (h_rel / 100.0) * img_h
                cls_id = 1 if raw_cls == 1 else 0
                boxes.append((cls_id, x0, y0, x1, y1))
    return boxes


def format_yolo_line(
    cls_id: int,
    box: list[float] | tuple[float, float, float, float],
    img_w: int,
    img_h: int,
) -> str | None:
    """Convert absolute box [x0, y0, x1, y1] to normalized YOLO format."""
    x0, y0, x1, y1 = box
    x0 = max(0.0, min(float(img_w), float(x0)))
    y0 = max(0.0, min(float(img_h), float(y0)))
    x1 = max(0.0, min(float(img_w), float(x1)))
    y1 = max(0.0, min(float(img_h), float(y1)))

    bw = x1 - x0
    bh = y1 - y0
    if bw <= 1e-4 or bh <= 1e-4 or img_w <= 0 or img_h <= 0:
        return None

    xc = min(1.0, max(0.0, (x0 + x1) / 2.0 / img_w))
    yc = min(1.0, max(0.0, (y0 + y1) / 2.0 / img_h))
    nw = min(1.0, max(0.0, bw / img_w))
    nh = min(1.0, max(0.0, bh / img_h))

    return f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n"


def write_dataset_yaml(
    out_dir: Path,
    *,
    train: str = "images/train",
    val: str = "images/val",
    test: str | None = "images/val",
    comment: str | None = None,
    blank_before_names: bool = True,
) -> None:
    """Write dataset.yaml without a path: key."""
    lines: list[str] = []
    if comment is not None:
        lines.append(f"# {comment}")
    lines.extend([f"train: {train}", f"val: {val}"])
    if test is not None:
        lines.append(f"test: {test}")
    if blank_before_names:
        lines.append("")
    lines.append("names:")
    lines.extend(f"  {k}: {v}" for k, v in NAMES.items())
    (out_dir / "dataset.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_readme(
    out_dir: Path,
    name: str,
    tool: str,
    summary_lines: list[str],
    argv: list[str] | None = None,
) -> None:
    """Write a dataset README.md recording the command line and split counts."""
    cmd = shlex.join(sys.argv if argv is None else argv)
    lines = [
        f"# {name}",
        "",
        f"Built by `{tool}`.",
        "",
        "Command:",
        "",
        "```bash",
        cmd,
        "```",
        "",
        *summary_lines,
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def resolve_out_dir(name: str, out_dir: str | Path | None = None) -> Path:
    """Resolve the dataset output directory and refuse to overwrite an existing path."""
    out = Path(out_dir) if out_dir else shared_data_root() / name
    if out.exists() or out.is_symlink():
        print(f"error: output directory already exists: {out}", file=sys.stderr)
        raise SystemExit(1)
    return out


def read_exclude(base: Path) -> set[Path]:
    """Read exclude.txt entries under base into resolved absolute paths."""
    f = base / "exclude.txt"
    if not f.exists():
        return set()
    return {
        (base / line.strip()).resolve()
        for line in f.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def add_ibem_args(ap: argparse.ArgumentParser) -> None:
    """Add common CLI options shared by IBEM-based dataset builders."""
    ap.add_argument("--name", required=True, help="dataset folder name")
    ap.add_argument(
        "--out-dir",
        default=None,
        help="explicit output directory (default: <shared_data_root>/<name>)",
    )
    ap.add_argument(
        "--ibem",
        default=str(shared_data_root() / "IBEM_dataset"),
        help="path to IBEM_dataset root",
    )
    ap.add_argument("--seed", type=int, default=42)
