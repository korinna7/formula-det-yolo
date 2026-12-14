#!/usr/bin/env python3
"""Export a checkpoint to ONNX and remove machine-specific metadata.

Ultralytics writes a `description` metadata value that contains the absolute
path of the training data YAML. This tool replaces it with a fixed text and
fails if any metadata value still holds an absolute path or the user name of
the machine. All other metadata keys (task, imgsz, names, stride, end2end, ...)
and the graph are left unchanged.

Export a `.pt` checkpoint (the settings of the shipped model: imgsz 1280,
dynamic shapes, simplify, opset 17, batch 1, no NMS in the graph):

    python training/export_onnx.py runs/train/<run>/weights/best.pt --out mfd.onnx

Clean an existing ONNX file (no export):

    python training/export_onnx.py --clean in.onnx --out out.onnx
"""
from __future__ import annotations

import argparse
import getpass
import re
import shutil
import sys
import tempfile
from pathlib import Path

# Absolute paths: POSIX roots that are typical for a home or work folder, Windows
# drive letters, and UNC or user folders. URLs ("https://...") do not match.
_PATH_PATTERNS = [
    re.compile(r"(?<![\w:/.~-])/(?:home|Users|root|mnt|tmp|var|opt|usr|srv|data|workspace|media)/"),
    re.compile(r"(?<![\w])[A-Za-z]:[\\/]"),
    re.compile(r"\\\\[\w.$-]+\\"),
    re.compile(r"\\Users\\", re.I),
    re.compile(r"(?<![\w])~/"),  # publish: allow abs-path
]

DESCRIPTION_KEY = "description"


def user_names(extra: list[str]) -> list[str]:
    names = set(extra)
    try:
        names.add(getpass.getuser())
    except Exception:
        pass
    names.add(Path.home().name)
    return sorted(n for n in names if len(n) >= 3)


def find_leaks(meta: list[tuple[str, str]], names: list[str]) -> list[str]:
    """Return messages (key names only, never values) for metadata that leaks a path or user name."""
    problems = []
    for key, value in meta:
        for text, what in ((value, "value"), (key, "key")):
            if any(p.search(text) for p in _PATH_PATTERNS):
                problems.append(f"{what} of '{key}' contains an absolute path")
            for n in names:
                if re.search(rf"(?<![A-Za-z0-9]){re.escape(n)}(?![A-Za-z0-9])", text, re.I):
                    problems.append(f"{what} of '{key}' contains a user name")
    return problems


def clean_onnx(src: Path, dst: Path, name: str, extra_names: list[str]) -> None:
    import onnx

    model = onnx.load(str(src))
    text = f"formula-det-yolo {name}"
    found = False
    for prop in model.metadata_props:
        if prop.key == DESCRIPTION_KEY:
            prop.value = text
            found = True
    if not found:
        prop = model.metadata_props.add()
        prop.key, prop.value = DESCRIPTION_KEY, text

    meta = [(p.key, p.value) for p in model.metadata_props]
    problems = find_leaks(meta, user_names(extra_names))
    if problems:
        sys.exit("error: metadata still leaks local information, nothing written:\n  " + "\n  ".join(problems))

    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    print(f"wrote {dst}")
    print("metadata keys:", ", ".join(k for k, _ in meta))
    print(f"{DESCRIPTION_KEY}: {text}")


def export_checkpoint(pt: Path, out_tmp: Path, imgsz: int, opset: int) -> Path:
    """Export in a scratch folder so that no ONNX with the original description is left next to the weights."""
    from ultralytics import YOLO

    work = out_tmp / pt.name
    shutil.copy2(pt, work)
    exported = YOLO(str(work)).export(
        format="onnx", imgsz=imgsz, dynamic=True, simplify=True, opset=opset, batch=1
    )
    return Path(exported)


def check_contract(path: Path) -> None:
    import onnx

    meta = {p.key: p.value for p in onnx.load(str(path), load_external_data=False).metadata_props}
    if meta.get("end2end") != "False":
        sys.exit(
            f"error: metadata end2end is {meta.get('end2end')!r}, expected 'False'. "
            "The consumer expects raw output0 [batch, 6, anchors] and runs NMS itself."
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", type=Path, help="`.pt` checkpoint to export")
    ap.add_argument("--clean", type=Path, metavar="IN.ONNX", help="only clean this existing ONNX file")
    ap.add_argument("--out", type=Path, required=True, help="output ONNX file")
    ap.add_argument("--name", help="model name for the description (default: stem of --out)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--forbid", action="append", default=[], metavar="TEXT",
                    help="extra word that must not appear in the metadata (e.g. a user name); repeatable")
    args = ap.parse_args()

    if bool(args.checkpoint) == bool(args.clean):
        ap.error("give either a checkpoint to export or --clean IN.ONNX")
    name = args.name or args.out.stem

    if args.clean:
        if not args.clean.is_file():
            ap.error(f"not a file: {args.clean}")
        if args.out.resolve() == args.clean.resolve():
            ap.error("--out must differ from the input file")
        clean_onnx(args.clean, args.out, name, args.forbid)
        return

    if not args.checkpoint.is_file():
        ap.error(f"not a file: {args.checkpoint}")
    with tempfile.TemporaryDirectory(prefix="export_onnx_") as tmp:
        exported = export_checkpoint(args.checkpoint, Path(tmp), args.imgsz, args.opset)
        clean_onnx(exported, args.out, name, args.forbid)
    check_contract(args.out)


if __name__ == "__main__":
    main()
