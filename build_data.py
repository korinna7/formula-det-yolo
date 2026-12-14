#!/usr/bin/env python3
"""Build every data set of a recipe in order, then the mix.

    python build_data.py --recipe configs/public.yaml [--data-root DIR]
                         [--only NAME ...] [--dry-run]

The recipe (YAML) has a `sets` list (`name`, `builder`, optional `args`; `{data}` in an
argument is replaced by the data root) and an optional `mix` block (`name`, `seed`, `src`).
Every set is built by `builders/<builder>.py` into `<data-root>/<name>`; a set that already
exists is skipped (builders never overwrite). Each command is printed before it runs; the
run stops at the first failing command with its exit code.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))
from common.link_data import shared_data_root  # noqa: E402

# How each builder takes its output place and where its raw input defaults to.
# out: the option that puts the result in <data-root>/<name>.
# inputs: (option, path under the data root) used unless the recipe sets that option itself.
BUILDERS: dict[str, dict] = {
    "build_ibem": {"out": "--out-dir", "inputs": [("--ibem", "IBEM_dataset")]},
    "build_supplement": {"out": "--out-dir", "inputs": [("--ibem", "IBEM_dataset")]},
    "build_text_negative_dataset": {"out": "--out-dir", "inputs": [("--ibem", "IBEM_dataset")]},
    "build_cnmfd": {"out": "--out-dir", "inputs": [("--input", "external/CnMFD/data")]},
    "build_omnidocbench": {"out": "--out-dir", "inputs": [("--input", "external/OmniDocBench")]},
    "build_screenshot_tiles": {"out": "--data-root", "inputs": []},
}
RECIPE_KEYS = {"sets", "mix"}
SET_KEYS = {"name", "builder", "args"}
MIX_KEYS = {"name", "seed", "src"}


def load_recipe(path: Path) -> dict:
    import yaml

    try:
        recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise SystemExit(f"error: cannot read recipe {path}: {e}")
    if not isinstance(recipe, dict):
        raise SystemExit(f"error: recipe {path} must be a YAML mapping")
    bad = set(recipe) - RECIPE_KEYS
    if bad:
        raise SystemExit(f"error: unknown recipe key(s): {sorted(bad)} (allowed: {sorted(RECIPE_KEYS)})")
    sets = recipe.get("sets")
    if not isinstance(sets, list) or not sets:
        raise SystemExit("error: recipe needs a non-empty `sets` list")
    names: set[str] = set()
    for i, s in enumerate(sets):
        if not isinstance(s, dict):
            raise SystemExit(f"error: sets[{i}] must be a mapping")
        bad = set(s) - SET_KEYS
        if bad:
            raise SystemExit(f"error: sets[{i}]: unknown key(s) {sorted(bad)} (allowed: {sorted(SET_KEYS)})")
        if not s.get("name") or not s.get("builder"):
            raise SystemExit(f"error: sets[{i}] needs `name` and `builder`")
        if s["builder"] not in BUILDERS:
            raise SystemExit(
                f"error: sets[{i}] ({s['name']}): unknown builder {s['builder']!r} (known: {sorted(BUILDERS)})"
            )
        if s["name"] in names or s["name"] == "mix":
            raise SystemExit(f"error: duplicate or reserved set name {s['name']!r}")
        names.add(s["name"])
        args = s.get("args", [])
        if isinstance(args, str):
            raise SystemExit(f"error: sets[{i}] ({s['name']}): `args` must be a list, not a string")
        if not isinstance(args, list):
            raise SystemExit(f"error: sets[{i}] ({s['name']}): `args` must be a list")
    mix = recipe.get("mix")
    if mix is not None:
        if not isinstance(mix, dict):
            raise SystemExit("error: `mix` must be a mapping")
        bad = set(mix) - MIX_KEYS
        if bad:
            raise SystemExit(f"error: mix: unknown key(s) {sorted(bad)} (allowed: {sorted(MIX_KEYS)})")
        if not mix.get("name") or not isinstance(mix.get("src"), list) or not mix["src"]:
            raise SystemExit("error: mix needs `name` and a non-empty `src` list")
    return recipe


def set_command(entry: dict, data_root: Path) -> list[str]:
    spec = BUILDERS[entry["builder"]]
    args = [str(a).replace("{data}", str(data_root)) for a in entry.get("args") or []]
    cmd = [sys.executable, str(ROOT / "builders" / f"{entry['builder']}.py"), "--name", entry["name"]]
    if spec["out"] == "--out-dir":
        cmd += ["--out-dir", str(data_root / entry["name"])]
    else:
        cmd += ["--data-root", str(data_root)]
    for opt, rel in spec["inputs"]:
        if opt not in args:
            cmd += [opt, str(data_root / rel)]
    return cmd + args


def mix_command(mix: dict, data_root: Path) -> list[str]:
    cmd = [sys.executable, str(ROOT / "builders" / "build_mix.py"), "--name", mix["name"]]
    if "seed" in mix:
        cmd += ["--seed", str(mix["seed"])]
    cmd += ["--data-root", str(data_root)]
    for src in mix["src"]:
        cmd += ["--src", str(src)]
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--recipe", required=True, help="recipe YAML, e.g. configs/public.yaml")
    ap.add_argument("--data-root", default=None,
                    help="default: datasets/ of the repo (of the main checkout when run in a git worktree)")
    ap.add_argument("--only", nargs="+", default=None, metavar="NAME",
                    help="build only these sets and/or `mix`")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running anything")
    args = ap.parse_args()

    recipe = load_recipe(Path(args.recipe))
    data_root = Path(args.data_root).resolve() if args.data_root else shared_data_root()
    steps: list[tuple[str, list[str]]] = [(s["name"], set_command(s, data_root)) for s in recipe["sets"]]
    mix = recipe.get("mix")
    if mix:
        steps.append(("mix", mix_command(mix, data_root)))
        out_names = {"mix": mix["name"]}
    else:
        out_names = {}
    out_names.update({s["name"]: s["name"] for s in recipe["sets"]})
    if args.only is not None:
        unknown = [n for n in args.only if n not in out_names]
        if unknown:
            raise SystemExit(f"error: --only names not in the recipe: {unknown}")
        steps = [(n, c) for n, c in steps if n in args.only]

    for key, cmd in steps:
        out = data_root / out_names[key]
        exists = out.exists() or out.is_symlink()
        if exists and not args.dry_run:
            print(f"skip {out_names[key]}: exists")
            continue
        print("+ " + " ".join(cmd), flush=True)
        if args.dry_run:
            if exists:
                print(f"  # would skip {out_names[key]}: exists")
            continue
        code = subprocess.run(cmd, cwd=ROOT).returncode
        if code != 0:
            print(f"error: {key} failed with exit code {code}", file=sys.stderr)
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
