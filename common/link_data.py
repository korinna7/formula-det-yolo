#!/usr/bin/env python3
"""Link git-ignored data from the main checkout into a git worktree.

`datasets/`, `runs/` and model weights under `models/` are not in git, so a fresh
git worktree of this repo has none of them. This script symlinks every entry of the main
checkout's `datasets/`, `models/` and `runs/` that the worktree lacks. Tracked
files are left alone; directories that exist on both sides are walked so that
only the missing pieces are linked. Training output written through `runs/`
therefore lands in the main checkout, which is where it should live.

Stdlib only, so it runs before the virtual environment exists:

    python3 common/link_data.py            # link data
    python3 common/link_data.py --venv     # also link the main checkout's .venv
    python3 common/link_data.py --dry-run
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIRS = ("datasets", "models", "runs")


def main_checkout() -> Path:
    out = subprocess.run(
        ["git", "-C", str(ROOT), "worktree", "list", "--porcelain"],
        check=True, capture_output=True, text=True,
    ).stdout
    first = next(line for line in out.splitlines() if line.startswith("worktree "))
    return Path(first.split(" ", 1)[1]).resolve()


def shared_data_root() -> Path:
    """Default data root: `datasets/` of the repo, or of its main checkout in a git worktree.

    A worktree's own `datasets/` is a real folder (it holds the tracked `README.md`
    files), so the builders write to the main checkout's `datasets/` to share the data
    between worktrees. Run `link_data.py` afterwards to see new datasets from the worktree.
    """
    try:
        return main_checkout() / "datasets"
    except (OSError, subprocess.CalledProcessError, StopIteration):
        return ROOT / "datasets"


def link_tree(src: Path, dst: Path, dry: bool, made: list[Path]) -> None:
    for entry in sorted(src.iterdir()):
        target = dst / entry.name
        if target.is_symlink() or target.exists():
            if entry.is_dir() and target.is_dir() and not target.is_symlink():
                link_tree(entry, target, dry, made)
            continue
        made.append(target)
        if not dry:
            target.symlink_to(entry)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--venv", action="store_true", help="also symlink the main checkout's .venv")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    main_root = main_checkout()
    if main_root == ROOT:
        print("This is the main checkout; nothing to link.")
        return 0

    made: list[Path] = []
    for name in DATA_DIRS:
        src = main_root / name
        if not src.is_dir():
            print(f"skip {name}/: not in {main_root}", file=sys.stderr)
            continue
        dst = ROOT / name
        if not dst.exists() and not dst.is_symlink():
            made.append(dst)
            if not args.dry_run:
                dst.symlink_to(src)
            continue
        link_tree(src, dst, args.dry_run, made)

    if args.venv:
        venv = ROOT / ".venv"
        if venv.exists() or venv.is_symlink():
            print(".venv already exists; not linking", file=sys.stderr)
        elif (main_root / ".venv").is_dir():
            made.append(venv)
            if not args.dry_run:
                venv.symlink_to(main_root / ".venv")

    verb = "would link" if args.dry_run else "linked"
    for p in made:
        print(f"{verb} {p.relative_to(ROOT)}")
    print(f"{len(made)} link(s) from {main_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
