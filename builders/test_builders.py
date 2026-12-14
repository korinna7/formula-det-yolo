#!/usr/bin/env python3
"""Synthetic end-to-end tests for dataset builders (no real data, CPU only)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from builders.build_supplement import (  # noqa: E402
    formula_straddles_edge,
    paint_straddling_boxes,
    plan_band,
    push_band_edges,
)

PY = sys.executable
PAGE_W, PAGE_H = 1654, 2339


def run(cmd: list[str], *, expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if expect_ok and proc.returncode != 0:
        raise AssertionError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    if not expect_ok and proc.returncode == 0:
        raise AssertionError(
            f"Expected non-zero exit for: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}"
        )
    return proc


def draw_synthetic_page(
    seed: int, formulas: list[tuple[float, float, float, float, int]]
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((PAGE_H, PAGE_W, 3), 248, dtype=np.uint8)
    for y in range(120, PAGE_H - 120, 42):
        for x in range(140, PAGE_W - 180, 95):
            if rng.random() < 0.88:
                bw = int(rng.integers(45, 85))
                bh = int(rng.integers(14, 22))
                cv2.rectangle(img, (x, y), (x + bw, y + bh), (30, 30, 30), -1)
    for x_rel, y_rel, w_rel, h_rel, cls_id in formulas:
        x0 = int(round(x_rel / 100.0 * PAGE_W))
        y0 = int(round(y_rel / 100.0 * PAGE_H))
        x1 = int(round((x_rel + w_rel) / 100.0 * PAGE_W))
        y1 = int(round((y_rel + h_rel) / 100.0 * PAGE_H))
        color = (20, 60, 180) if cls_id == 0 else (180, 40, 20)
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 3)
    return img


def make_ibem_fixture(fixture: Path) -> None:
    pages = {
        "Tr00": [
            ("0001001-page01", False, [
                (12.0, 14.0, 10.0, 2.5, 0),
                (45.0, 14.2, 8.0, 2.2, 0),
                (20.0, 24.0, 48.0, 5.5, 1),
                (15.0, 58.0, 12.0, 2.4, 0),
            ]),
            ("0001002-page01", True, [
                (18.0, 18.0, 14.0, 2.6, 0),
                (22.0, 36.0, 52.0, 6.0, 1),
                (60.0, 70.0, 11.0, 2.3, 0),
            ]),
            ("0001003-page01", False, []),
        ],
        "Tr01": [
            ("0002001-page01", False, [
                (14.0, 20.0, 9.0, 2.2, 0),
                (25.0, 40.0, 44.0, 5.0, 1),
                (30.0, 62.0, 15.0, 2.5, 0),
            ]),
            ("0002002-page01", True, [
                (16.0, 22.0, 11.0, 2.4, 0),
                (18.0, 48.0, 50.0, 5.2, 1),
            ]),
            ("0002003-page01", False, []),
        ],
        "Va00": [
            ("0003001-page01", False, [
                (15.0, 16.0, 12.0, 2.4, 0),
                (20.0, 32.0, 46.0, 5.4, 1),
                (55.0, 68.0, 10.0, 2.2, 0),
            ]),
            ("0003002-page01", True, [
                (20.0, 24.0, 14.0, 2.5, 0),
                (22.0, 52.0, 45.0, 5.0, 1),
            ]),
            ("0003003-page01", False, []),
        ],
    }
    seed = 100
    for split, entries in pages.items():
        sdir = fixture / split
        sdir.mkdir(parents=True, exist_ok=True)
        for stem, color_variant, formulas in entries:
            seed += 1
            img = draw_synthetic_page(seed, formulas)
            cv2.imwrite(
                str(sdir / f"{stem}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
            )
            txt_stem = stem.replace("-page", "-color_page") if color_variant else stem
            lines = ["# x y w h class\n"]
            for x, y, w, h, c in formulas:
                lines.append(f"{x:.4f} {y:.4f} {w:.4f} {h:.4f} {c}\n")
            (sdir / f"{txt_stem}.txt").write_text("".join(lines), encoding="utf-8")


def snapshot(root: Path) -> dict[str, tuple[str, int]]:
    out: dict[str, tuple[str, int]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            out[rel] = (md5, p.stat().st_mtime_ns)
    return out


def check_dataset_yaml(root: Path) -> None:
    yaml_text = (root / "dataset.yaml").read_text(encoding="utf-8")
    for line in yaml_text.splitlines():
        if line.strip().startswith("path:"):
            raise AssertionError(f"Found forbidden path: key in {root / 'dataset.yaml'}")
    assert "0: inline_formula" in yaml_text
    assert "1: isolated_formula" in yaml_text


def check_no_formula_crosses_edge(formulas: list[dict], y0: int, y1: int) -> None:
    for f in formulas:
        assert not formula_straddles_edge(f["box"], y0, y1), (
            f"formula {f['box']} still crosses band edge y0={y0} y1={y1}"
        )


def test_band_cut_three_stacked_and_cap() -> None:
    """Three stacked formulas: one push cuts the second; cap paints the leftover."""
    # C is listed before B so a single left-to-right push (old rule) moves y0
    # into C after C has already been visited. A (anchor) 1000-1050, B 900-950
    # straddles initial y0=925, C 860-910 is cut by the one-push edge y0=890.
    formulas = [
        {"cls": 0, "box": [100.0, 860.0, 400.0, 910.0]},
        {"cls": 0, "box": [100.0, 900.0, 400.0, 950.0]},
        {"cls": 0, "box": [100.0, 1000.0, 400.0, 1050.0]},
    ]
    fy_center = 1025.0
    band_h = 200
    init_y0 = max(0, int(fy_center - band_h / 2))
    init_y1 = min(PAGE_H, int(fy_center + band_h / 2))
    assert init_y0 == 925 and init_y1 == 1125

    one_y0, one_y1 = init_y0, init_y1
    for f in formulas:
        ob = f["box"]
        if ob[1] < one_y0 < ob[3]:
            one_y0 = max(0, int(ob[1] - 10))
        if ob[1] < one_y1 < ob[3]:
            one_y1 = min(PAGE_H, int(ob[3] + 10))
    assert one_y0 == 890
    assert formula_straddles_edge(formulas[0]["box"], one_y0, one_y1)

    planned = plan_band(formulas, fy_center, band_h, PAGE_W, PAGE_H, max_band_h=600)
    assert planned is not None
    assert planned["pushed"] is True
    assert planned["capped"] is False
    assert planned["y0"] == 850
    assert planned["y1"] == 1125
    assert planned["paint_boxes"] == []
    check_no_formula_crosses_edge(formulas, planned["y0"], planned["y1"])
    for f in formulas:
        assert f["box"][1] >= planned["y0"] and f["box"][3] <= planned["y1"]
    assert len(planned["lines"]) == 3

    # Cap: a tall formula straddling the top cannot be included within 600 px.
    cap_formulas = [
        {"cls": 1, "box": [80.0, 1000.0, 420.0, 1100.0]},
        {"cls": 0, "box": [80.0, 200.0, 420.0, 940.0]},
    ]
    cap_y0, cap_y1, cap_pushed, cap_capped = push_band_edges(
        925, 1125, cap_formulas, PAGE_H, max_band_h=600
    )
    assert cap_pushed is False and cap_capped is True
    assert cap_y0 == 925 and cap_y1 == 1125
    assert formula_straddles_edge(cap_formulas[1]["box"], cap_y0, cap_y1)
    assert not formula_straddles_edge(cap_formulas[0]["box"], cap_y0, cap_y1)

    cap_planned = plan_band(cap_formulas, 1025.0, 200, PAGE_W, PAGE_H, max_band_h=600)
    assert cap_planned is not None
    assert cap_planned["capped"] is True
    assert len(cap_planned["paint_boxes"]) == 1

    crop_h = cap_planned["y1"] - cap_planned["y0"]
    crop = np.full((crop_h, PAGE_W, 3), 248, dtype=np.uint8)
    vis_top = max(0, int(math.floor(cap_formulas[1]["box"][1])) - cap_planned["y0"])
    vis_bot = min(crop_h, int(math.ceil(cap_formulas[1]["box"][3])) - cap_planned["y0"])
    vis_x0 = int(math.floor(cap_formulas[1]["box"][0]))
    vis_x1 = int(math.ceil(cap_formulas[1]["box"][2]))
    crop[vis_top:vis_bot, vis_x0:vis_x1] = (0, 0, 200)
    inside_top = int(cap_formulas[0]["box"][1]) - cap_planned["y0"]
    inside_bot = int(cap_formulas[0]["box"][3]) - cap_planned["y0"]
    crop[inside_top:inside_bot, 80:420] = (20, 180, 40)

    n_painted = paint_straddling_boxes(crop, cap_planned["paint_boxes"], cap_planned["y0"])
    assert n_painted == 1
    painted_region = crop[vis_top:vis_bot, vis_x0:vis_x1]
    assert painted_region.size > 0
    assert np.max(np.abs(painted_region.astype(np.int16) - 248)) <= 1
    kept = crop[inside_top:inside_bot, 80:420]
    assert np.array_equal(kept[kept.shape[0] // 2, kept.shape[1] // 2], np.array([20, 180, 40], dtype=np.uint8))
    print("band-cut helper checks: PASS")


def check_dataset(root: Path, mode: str, tool_hint: str) -> dict[str, int]:
    check_dataset_yaml(root)
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert tool_hint in readme, f"Missing {tool_hint} in {root / 'README.md'}"

    counts = {
        "train_imgs": 0,
        "val_imgs": 0,
        "empty_lbls": 0,
        "nonempty_lbls": 0,
        "cls0": 0,
        "cls1": 0,
    }
    for split in ("train", "val"):
        imgs = sorted((root / "images" / split).glob("*.jpg"))
        lbls = sorted((root / "labels" / split).glob("*.txt"))
        assert [p.stem for p in imgs] == [p.stem for p in lbls], (
            f"Image/label mismatch in {root}/{split}"
        )
        assert len(imgs) > 0, f"No images in {root}/{split}"
        counts[f"{split}_imgs"] = len(imgs)
        for lp in lbls:
            txt = lp.read_text(encoding="utf-8").strip()
            if not txt:
                counts["empty_lbls"] += 1
                assert mode != "pos_only", f"Unexpected empty label in {lp}"
                continue
            counts["nonempty_lbls"] += 1
            assert mode != "neg_only", f"Unexpected non-empty label in {lp}"
            for row in txt.splitlines():
                parts = row.split()
                assert len(parts) == 5, f"Bad label line in {lp}: {row}"
                cid = int(parts[0])
                assert cid in (0, 1), f"Invalid class id {cid} in {lp}"
                counts[f"cls{cid}"] += 1
                xc, yc, bw, bh = map(float, parts[1:])
                for v in (xc, yc, bw, bh):
                    assert 0.0 <= v <= 1.0, f"Out-of-range coord {v} in {lp}"
                assert bw > 0.0 and bh > 0.0, f"Zero-size box in {lp}"
    return counts


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="formula-det-test-"))
    print(f"test_builders temp dir: {tmp}")

    test_band_cut_three_stacked_and_cap()

    fixture = tmp / "ibem_fixture"
    make_ibem_fixture(fixture)

    r1 = tmp / "run1"
    r2 = tmp / "run2"

    def ibem_cmds(root: Path) -> list[list[str]]:
        return [
            [
                PY, "builders/build_ibem.py", "--name", "fx_ibem", "--out-dir", str(root / "ibem"),
                "--ibem", str(fixture), "--train-splits", "Tr00", "Tr01", "--val-splits", "Va00",
                "--train-crops", "10", "--val-crops", "6", "--seed", "42",
            ],
            [
                PY, "builders/build_supplement.py", "--name", "fx_supp", "--out-dir", str(root / "supp"),
                "--ibem", str(fixture), "--base", str(root / "ibem"),
                "--train-splits", "Tr00", "Tr01", "--val-splits", "Va00",
                "--train-target", "8", "--val-target", "4", "--seed", "42",
            ],
            [
                PY, "builders/build_text_negative_dataset.py", "--name", "fx_textneg",
                "--out-dir", str(root / "textneg"), "--ibem", str(fixture),
                "--train-splits", "Tr00", "Tr01", "--val-splits", "Va00",
                "--train-samples", "10", "--val-samples", "6", "--seed", "42",
            ],
        ]

    cmds1 = ibem_cmds(r1)
    cmds2 = ibem_cmds(r2)
    for c in cmds1 + cmds2:
        run(c)

    # Variants: --keep-negatives and --train-target 0 --val-target 0
    run([
        PY, "builders/build_ibem.py", "--name", "fx_ibem_neg", "--out-dir", str(r1 / "ibem_neg"),
        "--ibem", str(fixture), "--train-splits", "Tr00", "Tr01", "--val-splits", "Va00",
        "--train-crops", "10", "--val-crops", "6", "--keep-negatives", "--seed", "42",
    ])
    run([
        PY, "builders/build_supplement.py", "--name", "fx_supp_full", "--out-dir", str(r1 / "supp_full"),
        "--ibem", str(fixture), "--base", str(r1 / "ibem"),
        "--train-splits", "Tr00", "Tr01", "--val-splits", "Va00",
        "--train-target", "0", "--val-target", "0", "--seed", "42",
    ])

    c_ibem = check_dataset(r1 / "ibem", "pos_only", "builders/build_ibem.py")
    c_supp = check_dataset(r1 / "supp", "pos_only", "builders/build_supplement.py")
    c_tn = check_dataset(r1 / "textneg", "neg_only", "builders/build_text_negative_dataset.py")
    c_neg = check_dataset(r1 / "ibem_neg", "mixed", "builders/build_ibem.py")
    assert c_neg["empty_lbls"] > 0 and c_neg["nonempty_lbls"] > 0
    c_full = check_dataset(r1 / "supp_full", "pos_only", "builders/build_supplement.py")
    assert c_full["train_imgs"] >= 8 and c_full["val_imgs"] >= 4
    supp_readme = (r1 / "supp" / "README.md").read_text(encoding="utf-8")
    for needle in (
        "bands with an edge pushed:",
        "bands that reached the cap:",
        "formulas painted out:",
    ):
        assert needle in supp_readme, f"missing {needle!r} in supplement README"

    run([
        PY, "builders/build_supplement.py", "--name", "fx_supp_cap", "--out-dir", str(r1 / "supp_cap"),
        "--ibem", str(fixture), "--base", str(r1 / "ibem"),
        "--train-splits", "Tr00", "Tr01", "--val-splits", "Va00",
        "--train-target", "0", "--val-target", "0", "--seed", "42",
        "--max-band-height", "80",
    ])
    c_cap = check_dataset(r1 / "supp_cap", "pos_only", "builders/build_supplement.py")
    cap_readme = (r1 / "supp_cap" / "README.md").read_text(encoding="utf-8")
    assert "bands that reached the cap:" in cap_readme
    print("IBEM pipeline checks: PASS", c_ibem, c_supp, c_tn, c_cap)

    # Overwrite refusal & file preservation
    for name, cmd in zip(("ibem", "supp", "textneg"), cmds1):
        before = snapshot(r1 / name)
        run(cmd, expect_ok=False)
        after = snapshot(r1 / name)
        assert before == after, f"Files changed after refused rerun for {name}"
    print("Overwrite refusal check: PASS")

    # Determinism across separate output dirs (all files except README.md which embeds CLI paths)
    for name in ("ibem", "supp", "textneg"):
        s1 = snapshot(r1 / name)
        s2 = snapshot(r2 / name)
        assert sorted(s1) == sorted(s2), f"File lists differ for {name}"
        for rel in s1:
            if rel != "README.md":
                assert s1[rel][0] == s2[rel][0], f"MD5 differs for {name}/{rel}"
    print("Determinism check: PASS")

    # Missing --ibem dir / missing split checks
    run([PY, "builders/build_ibem.py", "--name", "x", "--out-dir", str(tmp / "miss1"),
         "--ibem", str(tmp / "no_such_ibem")], expect_ok=False)
    run([PY, "builders/build_ibem.py", "--name", "x", "--out-dir", str(tmp / "miss2"),
         "--ibem", str(fixture), "--train-splits", "Tr99"], expect_ok=False)
    run([PY, "builders/build_supplement.py", "--name", "x", "--out-dir", str(tmp / "miss3"),
         "--ibem", str(tmp / "no_such_ibem"), "--base", str(r1 / "ibem")], expect_ok=False)
    run([PY, "builders/build_supplement.py", "--name", "x", "--out-dir", str(tmp / "miss4"),
         "--ibem", str(fixture), "--base", str(r1 / "ibem"), "--val-splits", "Va99"], expect_ok=False)
    run([PY, "builders/build_text_negative_dataset.py", "--name", "x", "--out-dir", str(tmp / "miss5"),
         "--ibem", str(tmp / "no_such_ibem")], expect_ok=False)
    run([PY, "builders/build_text_negative_dataset.py", "--name", "x", "--out-dir", str(tmp / "miss6"),
         "--ibem", str(fixture), "--val-splits", "Va99"], expect_ok=False)
    print("Missing dir/split check: PASS")

    # build_mix check (:repeat, :limit, exclude.txt, relative symlinks)
    tn_train = sorted((r1 / "textneg" / "images" / "train").glob("*.jpg"))
    tn_val = sorted((r1 / "textneg" / "images" / "val").glob("*.jpg"))
    excl_train, excl_val = tn_train[0], tn_val[0]
    (r1 / "textneg" / "exclude.txt").write_text(
        f"images/train/{excl_train.name}\nimages/val/{excl_val.name}\n", encoding="utf-8"
    )
    mix_cmd = [
        PY, "builders/build_mix.py", "--name", "mixed", "--data-root", str(r1),
        "--src", "ibem:2", "--src", "textneg:1:4", "--seed", "42",
    ]
    run(mix_cmd)
    run(mix_cmd, expect_ok=False)

    mixed = r1 / "mixed"
    check_dataset_yaml(mixed)
    mix_meta = json.loads((mixed / "mix.json").read_text(encoding="utf-8"))
    assert mix_meta["sources"]["ibem"] == {
        "repeat": 2,
        "limit": None,
        "excluded": 0,
        "train": 2 * c_ibem["train_imgs"],
        "val": c_ibem["val_imgs"],
    }
    assert mix_meta["sources"]["textneg"] == {
        "repeat": 1,
        "limit": 4,
        "excluded": 2,
        "train": 4,
        "val": c_tn["val_imgs"] - 1,
    }
    for split, exp_n in (
        ("train", 2 * c_ibem["train_imgs"] + 4),
        ("val", c_ibem["val_imgs"] + c_tn["val_imgs"] - 1),
    ):
        imgs = sorted((mixed / "images" / split).iterdir())
        lbls = sorted((mixed / "labels" / split).iterdir())
        assert len(imgs) == exp_n and len(lbls) == exp_n
        for p in imgs + lbls:
            assert p.is_symlink(), f"Expected symlink: {p}"
            assert not os.path.isabs(os.readlink(p)), f"Expected relative symlink: {p}"
            assert p.exists(), f"Broken symlink: {p}"
    assert not (mixed / "images" / "train" / f"textneg__{excl_train.name}").exists()
    assert not (mixed / "images" / "val" / f"textneg__{excl_val.name}").exists()

    # A source with train and test only (no val) adds its train split; test never enters the mix.
    tt = r1 / "trainonly"
    for split, src in (("train", tn_train[1:3]), ("test", tn_val[1:2])):
        (tt / "images" / split).mkdir(parents=True)
        (tt / "labels" / split).mkdir(parents=True)
        for img in src:
            shutil.copy(img, tt / "images" / split / img.name)
            (tt / "labels" / split / (img.stem + ".txt")).write_text("", encoding="utf-8")
    run([PY, "builders/build_mix.py", "--name", "mixed_tt", "--data-root", str(r1), "--src", "trainonly:2"])
    tt_meta = json.loads((r1 / "mixed_tt" / "mix.json").read_text(encoding="utf-8"))
    assert tt_meta["sources"]["trainonly"]["train"] == 4 and tt_meta["sources"]["trainonly"]["val"] == 0
    assert len(list((r1 / "mixed_tt" / "images" / "val").iterdir())) == 0
    (r1 / "noval").mkdir()
    run([PY, "builders/build_mix.py", "--name", "mixed_bad", "--data-root", str(r1), "--src", "noval"], expect_ok=False)
    print("build_mix check: PASS", mix_meta["sources"])

    # build_screenshot_tiles check
    groups_json = tmp / "screenspot_desktop_v2.json"
    groups_json.write_text(
        json.dumps([{"img_filename": "0003001-page01.jpg"}]), encoding="utf-8"
    )
    tiles_cmd = [
        PY, "builders/build_screenshot_tiles.py", "--name", "tiles",
        "--data-root", str(tmp), "--images", str(fixture / "Va00"),
        "--groups", str(groups_json), "--per-image", "3", "--split", "val", "--seed", "42",
    ]
    run(tiles_cmd)
    run(tiles_cmd, expect_ok=False)

    tiles = tmp / "tiles"
    check_dataset_yaml(tiles)
    rows = [
        json.loads(line)
        for line in (tiles / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    t_imgs = sorted((tiles / "images" / "val").glob("*.png"))
    t_lbls = sorted((tiles / "labels" / "val").glob("*.txt"))
    assert len(rows) == 9 and len(t_imgs) == 9 and len(t_lbls) == 9
    assert [p.stem for p in t_imgs] == [p.stem for p in t_lbls]
    assert {r["source_group"] for r in rows} == {"desktop", "other"}
    assert all(lp.read_text(encoding="utf-8") == "" for lp in t_lbls)
    print("build_screenshot_tiles check: PASS (9 empty-label tiles)")

    test_build_cnmfd(tmp)
    test_build_omnidocbench(tmp)
    test_build_data_runner(fixture, tmp)

    print("ALL BUILDER TESTS PASSED")
    return 0


def test_build_data_runner(fixture: Path, tmp: Path) -> None:
    """build_data.py: build in order, skip existing, --dry-run, fail early on a bad recipe."""
    ibem_args = ["--ibem", str(fixture), "--train-splits", "Tr00", "Tr01", "--val-splits", "Va00"]
    recipe = tmp / "runner_recipe.yaml"
    recipe.write_text(
        "sets:\n"
        "  - name: rt_ibem\n"
        "    builder: build_ibem\n"
        f"    args: {json.dumps(ibem_args + ['--train-crops', '10', '--val-crops', '6'])}\n"
        "  - name: rt_textneg\n"
        "    builder: build_text_negative_dataset\n"
        f"    args: {json.dumps(ibem_args + ['--train-samples', '10', '--val-samples', '6'])}\n"
        "mix:\n"
        "  name: rt_mix\n"
        "  seed: 42\n"
        "  src: [rt_ibem, 'rt_textneg:1:4']\n",
        encoding="utf-8",
    )
    runner = [PY, "build_data.py", "--recipe", str(recipe)]
    root = tmp / "runner_data"

    # --dry-run prints every command and builds nothing (the data root is not even created)
    dry = run(runner + ["--data-root", str(root), "--dry-run"])
    assert dry.stdout.count("+ ") == 3, dry.stdout
    assert not root.exists()

    # first run builds the sets in order, then the mix
    first = run(runner + ["--data-root", str(root)])
    assert first.stdout.count("+ ") == 3 and "skip" not in first.stdout, first.stdout
    for name in ("rt_ibem", "rt_textneg", "rt_mix"):
        assert (root / name / "dataset.yaml").is_file(), name
    assert (root / "rt_mix" / "mix.json").is_file()
    check_dataset(root / "rt_ibem", "pos_only", "builders/build_ibem.py")
    check_dataset(root / "rt_textneg", "neg_only", "builders/build_text_negative_dataset.py")
    snap = snapshot(root)

    # second run skips everything and changes nothing
    second = run(runner + ["--data-root", str(root)])
    assert second.stdout.count("skip ") == 3 and "+ " not in second.stdout, second.stdout
    assert snapshot(root) == snap

    # --only builds just the named step
    only_root = tmp / "runner_only"
    run(runner + ["--data-root", str(only_root), "--only", "rt_textneg"])
    assert sorted(p.name for p in only_root.iterdir()) == ["rt_textneg"]
    run(runner + ["--data-root", str(only_root), "--only", "nope"], expect_ok=False)

    # an unknown builder, key or --only fails before any build
    bad_root = tmp / "runner_bad"
    bad_builder = tmp / "runner_bad_builder.yaml"
    text = recipe.read_text(encoding="utf-8")
    bad_builder.write_text(text.replace("mix:\n", "  - name: rt_bad\n    builder: build_nothing\nmix:\n"), encoding="utf-8")
    proc = run([PY, "build_data.py", "--recipe", str(bad_builder), "--data-root", str(bad_root)], expect_ok=False)
    assert "build_nothing" in proc.stderr and not bad_root.exists(), proc.stderr
    bad_key = tmp / "runner_bad_key.yaml"
    bad_key.write_text(text + "extras: 1\n", encoding="utf-8")
    proc = run([PY, "build_data.py", "--recipe", str(bad_key), "--data-root", str(bad_root)], expect_ok=False)
    assert "extras" in proc.stderr and not bad_root.exists(), proc.stderr

    # a failing builder stops the run with its exit code
    fail_recipe = tmp / "runner_fail.yaml"
    fail_recipe.write_text(
        text.replace("--train-crops", "--no-such-option"),
        encoding="utf-8",
    )
    fail_root = tmp / "runner_fail_data"
    proc = run([PY, "build_data.py", "--recipe", str(fail_recipe), "--data-root", str(fail_root)], expect_ok=False)
    assert proc.returncode == 2 and not (fail_root / "rt_textneg").exists(), proc.stderr
    print("build_data runner check: PASS")


def test_build_cnmfd(tmp: Path) -> None:
    """Synthetic CnMFD test: 4-point box conversion, clipping/drop, font split, symlinks, determinism."""
    raw = tmp / "cnmfd_raw" / "data"
    fonts = ["FontA", "Font B"]
    page_w, page_h = 320, 400
    for fidx, font in enumerate(fonts):
        idir = raw / "images" / font
        ldir = raw / "labels" / font
        idir.mkdir(parents=True, exist_ok=True)
        ldir.mkdir(parents=True, exist_ok=True)
        for i in range(6):
            img = draw_synthetic_page(300 + fidx * 20 + i, [])
            img_small = cv2.resize(img, (page_w, page_h))
            stem = f"syndoc-page{i}"
            cv2.imwrite(str(idir / f"{stem}.jpg"), img_small, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            lines = [
                # Valid inline box (slightly outside left edge -> clipped to [0, 1])
                "0 -0.050000 0.100000 0.250000 0.100000 0.250000 0.160000 -0.050000 0.160000\n",
                # Valid isolated box
                "1 0.200000 0.400000 0.800000 0.400000 0.800000 0.550000 0.200000 0.550000\n",
            ]
            if fidx == 0 and i == 0:
                # Degenerate zero-width box -> must be dropped and counted
                lines.append("0 0.500000 0.200000 0.500000 0.200000 0.500000 0.250000 0.500000 0.250000\n")
            (ldir / f"{stem}.txt").write_text("".join(lines), encoding="utf-8")

    out1 = tmp / "cnmfd_out1" / "cnmfd"
    out2 = tmp / "cnmfd_out2" / "cnmfd"
    cmd1 = [
        PY, "builders/build_cnmfd.py", "--name", "cnmfd", "--out-dir", str(out1),
        "--input", str(raw), "--val-ratio", "0.2", "--seed", "42",
    ]
    cmd2 = [
        PY, "builders/build_cnmfd.py", "--name", "cnmfd", "--out-dir", str(out2),
        "--input", str(raw), "--val-ratio", "0.2", "--seed", "42",
    ]
    run(cmd1)
    run(cmd2)

    # Overwrite refusal
    before = snapshot(out1)
    run(cmd1, expect_ok=False)
    assert snapshot(out1) == before

    c_cnmfd = check_dataset(out1, "pos_only", "builders/build_cnmfd.py")
    assert c_cnmfd["train_imgs"] == 10 and c_cnmfd["val_imgs"] == 2
    assert c_cnmfd["cls0"] == 12 and c_cnmfd["cls1"] == 12
    readme = (out1 / "README.md").read_text(encoding="utf-8")
    assert "1 dropped boxes" in readme

    # Both fonts stratified into train and val; images are relative symlinks
    for split in ("train", "val"):
        imgs = sorted((out1 / "images" / split).iterdir())
        assert {p.name.split("__")[0] for p in imgs} == {"FontA", "Font_B"}
        for p in imgs:
            assert p.is_symlink()
            assert not os.path.isabs(os.readlink(p))
            assert p.exists()

    # Check clipped inline box on FontA__syndoc-page0: x0=0, x1=0.25 -> xc=0.125, w=0.25
    lbl_target = next((out1 / "labels").rglob("FontA__syndoc-page0.txt"))
    first_row = lbl_target.read_text(encoding="utf-8").splitlines()[0].split()
    assert first_row[0] == "0"
    assert abs(float(first_row[1]) - 0.125) < 1e-5
    assert abs(float(first_row[3]) - 0.25) < 1e-5

    # Byte-identical determinism including symlink targets and README.md
    s1 = snapshot(out1)
    s2 = snapshot(out2)
    assert sorted(s1) == sorted(s2)
    for rel in s1:
        assert s1[rel][0] == s2[rel][0], f"MD5 differs for cnmfd/{rel}"
        p1, p2 = out1 / rel, out2 / rel
        assert p1.is_symlink() == p2.is_symlink()
        if p1.is_symlink():
            assert os.readlink(p1) == os.readlink(p2)
    print("build_cnmfd check: PASS", c_cnmfd)


def test_build_omnidocbench(tmp: Path) -> None:
    """Synthetic OmniDocBench test: filtering, ignore painting, doc-level split, determinism."""
    raw = tmp / "omni_raw"
    imgs_dir = raw / "images"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    w, h = 400, 300

    def make_bg(name: str, paint_blue_box: tuple[int, int, int, int] | None = None) -> None:
        im = np.full((h, w, 3), 245, dtype=np.uint8)
        if paint_blue_box is not None:
            x0, y0, x1, y1 = paint_blue_box
            im[y0:y1, x0:x1] = (255, 0, 0)
        cv2.imwrite(str(imgs_dir / name), im)

    # 1) Multi-page document bookA (2 pages, must stay in the same split)
    make_bg("bookA_page_1.png")
    make_bg("bookA_page_2.png")
    # 2) Inline-labelled page with an equation_ignore region to paint
    make_bg("examB_1.png", paint_blue_box=(200, 100, 260, 140))
    # 3) Bad page with unboxed $x + 1$ -> must be dropped
    make_bg("badC_1.png")
    # 4) Bad page with 1 boxed inline AND 1 unboxed $y^2$ -> must be dropped
    make_bg("badD_1.png")
    # 5) Formula-free negative pages (one with organic_chemical_formula_mask painted)
    make_bg("neg1_1.png", paint_blue_box=(50, 50, 120, 90))
    make_bg("neg2_1.png")
    make_bg("neg3_1.png")

    def rect_poly(x0: float, y0: float, x1: float, y1: float) -> list[float]:
        return [x0, y0, x1, y0, x1, y1, x0, y1]

    pages = [
        {
            "page_info": {
                "page_no": 1, "width": w, "height": h, "image_path": "bookA_page_1.png",
                "page_attribute": {"language": "simplified_chinese", "data_source": "book"},
            },
            "layout_dets": [
                {
                    "category_type": "text_block",
                    "poly": rect_poly(20, 20, 380, 80),
                    "text": "设 $x=1$ 成立。",
                    "merge_list": [
                        {
                            "category_type": "text_block",
                            "text": "设 $x=1$ 成立。",
                            "line_with_spans": [
                                {"category_type": "text_span", "poly": rect_poly(20, 20, 60, 45), "text": "设"},
                                {"category_type": "equation_inline", "poly": rect_poly(65, 20, 125, 45), "latex": "$x=1$"},
                            ],
                        }
                    ],
                },
                {"category_type": "equation_isolated", "poly": rect_poly(80, 120, 300, 180), "latex": "$$a^2+b^2=c^2$$"},
                {"category_type": "equation_semantic", "poly": rect_poly(75, 115, 305, 185), "text": ""},
                {"category_type": "equation_caption", "poly": rect_poly(310, 140, 350, 160), "text": "(1)"},
            ],
        },
        {
            "page_info": {
                "page_no": 2, "width": w, "height": h, "image_path": "bookA_page_2.png",
                "page_attribute": {"language": "simplified_chinese", "data_source": "book"},
            },
            "layout_dets": [
                {
                    "category_type": "text_block",
                    "poly": rect_poly(20, 20, 380, 80),
                    "text": "由 $y=2$ 可得。",
                    "merge_list": [
                        {
                            "category_type": "text_block",
                            "text": "由 $y=2$ 可得。",
                            "line_with_spans": [
                                {"category_type": "equation_inline", "poly": rect_poly(50, 20, 110, 45), "latex": "$y=2$"},
                            ],
                        }
                    ],
                },
            ],
        },
        {
            "page_info": {
                "page_no": 1, "width": w, "height": h, "image_path": "examB_1.png",
                "page_attribute": {"language": "simplified_chinese", "data_source": "exam_paper"},
            },
            "layout_dets": [
                {
                    "category_type": "text_block",
                    "poly": rect_poly(20, 20, 380, 160),
                    "text": "已知 $z=3$。",
                    "merge_list": [
                        {
                            "category_type": "text_block",
                            "text": "已知 $z=3$。",
                            "line_with_spans": [
                                {"category_type": "equation_inline", "poly": rect_poly(60, 20, 120, 45), "latex": "$z=3$"},
                                {"category_type": "equation_ignore", "poly": rect_poly(200, 100, 260, 140), "text": "x"},
                            ],
                        }
                    ],
                },
            ],
        },
        {
            "page_info": {
                "page_no": 1, "width": w, "height": h, "image_path": "badC_1.png",
                "page_attribute": {"language": "simplified_chinese", "data_source": "book"},
            },
            "layout_dets": [
                {"category_type": "text_block", "poly": rect_poly(20, 20, 380, 80), "text": "计算 $x+1$ 的值。"},
            ],
        },
        {
            "page_info": {
                "page_no": 1, "width": w, "height": h, "image_path": "badD_1.png",
                "page_attribute": {"language": "simplified_chinese", "data_source": "book"},
            },
            "layout_dets": [
                {
                    "category_type": "text_block",
                    "poly": rect_poly(20, 20, 380, 80),
                    "text": "令 $a=0$。",
                    "merge_list": [
                        {
                            "category_type": "text_block",
                            "text": "令 $a=0$。",
                            "line_with_spans": [
                                {"category_type": "equation_inline", "poly": rect_poly(50, 20, 110, 45), "latex": "$a=0$"},
                            ],
                        }
                    ],
                },
                {"category_type": "text_block", "poly": rect_poly(20, 100, 380, 150), "text": "且 $y^2=4$。"},
            ],
        },
        {
            "page_info": {
                "page_no": 1, "width": w, "height": h, "image_path": "neg1_1.png",
                "page_attribute": {"language": "simplified_chinese", "data_source": "book"},
            },
            "layout_dets": [
                {"category_type": "text_block", "poly": rect_poly(20, 150, 300, 200), "text": "纯中文说明。"},
                {"category_type": "organic_chemical_formula_mask", "poly": rect_poly(50, 50, 120, 90), "text": ""},
            ],
        },
        {
            "page_info": {
                "page_no": 1, "width": w, "height": h, "image_path": "neg2_1.png",
                "page_attribute": {"language": "english", "data_source": "book"},
            },
            "layout_dets": [
                {"category_type": "text_block", "poly": rect_poly(20, 20, 300, 80), "text": "The budget is $100 million in total."},
            ],
        },
        {
            "page_info": {
                "page_no": 1, "width": w, "height": h, "image_path": "neg3_1.png",
                "page_attribute": {"language": "simplified_chinese", "data_source": "book"},
            },
            "layout_dets": [
                {"category_type": "text_block", "poly": rect_poly(20, 20, 300, 80), "text": "无公式文本页。"},
            ],
        },
    ]
    (raw / "OmniDocBench.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")

    out1 = tmp / "omni_out1" / "omnidocbench"
    out2 = tmp / "omni_out2" / "omnidocbench"
    cmd1 = [PY, "builders/build_omnidocbench.py", "--name", "omnidocbench", "--out-dir", str(out1), "--input", str(raw), "--seed", "42"]
    cmd2 = [PY, "builders/build_omnidocbench.py", "--name", "omnidocbench", "--out-dir", str(out2), "--input", str(raw), "--seed", "42"]
    run(cmd1)
    run(cmd2)

    # Overwrite refusal
    before = snapshot(out1)
    run(cmd1, expect_ok=False)
    assert snapshot(out1) == before

    yaml_text = (out1 / "dataset.yaml").read_text(encoding="utf-8")
    assert "path:" not in yaml_text
    assert "train: images/train" in yaml_text
    assert "val: images/test" in yaml_text
    assert "0: inline_formula" in yaml_text and "1: isolated_formula" in yaml_text

    readme = (out1 / "README.md").read_text(encoding="utf-8")
    assert "for research purposes only and not for commercial use" in readme
    assert "never be trained on" in readme

    manifest = [
        json.loads(line)
        for line in (out1 / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_name = {Path(r["image"]).name: r for r in manifest}
    assert set(by_name) == {"bookA_page_1.png", "bookA_page_2.png", "examB_1.png", "neg1_1.png", "neg2_1.png", "neg3_1.png"}
    assert "badC_1.png" not in by_name and "badD_1.png" not in by_name

    # Document-level split: bookA_page_1 and bookA_page_2 are on the same side
    assert by_name["bookA_page_1.png"]["split"] == by_name["bookA_page_2.png"]["split"]
    assert by_name["bookA_page_1.png"]["document_id"] == "bookA"
    # equation_caption not labelled; equation_semantic wrapper does not drop/paint equation_isolated
    assert by_name["bookA_page_1.png"]["inline_count"] == 1
    assert by_name["bookA_page_1.png"]["isolated_count"] == 1
    assert by_name["bookA_page_1.png"]["painted_regions"] == 0

    # Painted pages are real files with ignore box painted to background ~245; clean pages are relative symlinks
    for name in ("examB_1.png", "neg1_1.png"):
        r = by_name[name]
        assert r["painted_regions"] == 1
        out_img = out1 / r["image"]
        assert not out_img.is_symlink()
        arr = cv2.imread(str(out_img))
        patch = arr[105:135, 205:255] if name == "examB_1.png" else arr[55:85, 55:115]
        assert np.max(np.abs(patch.astype(np.int16) - 245)) <= 1
    for name in ("bookA_page_1.png", "bookA_page_2.png", "neg2_1.png", "neg3_1.png"):
        out_img = out1 / by_name[name]["image"]
        assert out_img.is_symlink()
        assert not os.path.isabs(os.readlink(out_img))
        assert out_img.exists()

    # Byte-identical determinism including symlink targets and README.md
    s1 = snapshot(out1)
    s2 = snapshot(out2)
    assert sorted(s1) == sorted(s2)
    for rel in s1:
        assert s1[rel][0] == s2[rel][0], f"MD5 differs for omnidocbench/{rel}"
        p1, p2 = out1 / rel, out2 / rel
        assert p1.is_symlink() == p2.is_symlink()
        if p1.is_symlink():
            assert os.readlink(p1) == os.readlink(p2)
    print("build_omnidocbench check: PASS", {r["image"]: (r["split"], r["inline_count"], r["isolated_count"], r["painted_regions"]) for r in manifest})


if __name__ == "__main__":
    raise SystemExit(main())
