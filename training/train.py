#!/usr/bin/env python3
"""Train the 2-class formula detector (0 inline_formula, 1 isolated_formula).

Supports both stage-1 rectangular-batch training (`--rect`, `--optimizer AdamW`,
`--cos-lr`) and mosaic square-batch fine-tuning (`--no-rect`). Refuses to reuse
an existing run name under `runs/train/`.

    python training/train.py --data datasets/mix_formula/dataset.yaml \
        --model models/pretrained/yolo26-document-layout/yolo26n_doc_layout.pt \
        --name yolo26n_formula_s1 --epochs 30 --rect --optimizer AdamW --cos-lr \
        --close-mosaic 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="dataset YAML")
    ap.add_argument("--model", required=True, help="starting checkpoint or pretrained weights")
    ap.add_argument("--name", required=True, help="new run name under runs/train/")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument(
        "--batch",
        type=int,
        default=24,
        help="batch size (24 fits in 24 GB VRAM at imgsz=1280)",
    )
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument(
        "--rect",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="rectangular batches (also disables shuffle and mosaic in Ultralytics; default: off)",
    )
    ap.add_argument("--fliplr", type=float, default=0.5)
    ap.add_argument("--mosaic", type=float, default=1.0, help="ignored by Ultralytics when --rect")
    ap.add_argument("--close-mosaic", type=int, default=5)
    ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--optimizer", default="auto", help="optimizer choice (e.g. auto, SGD, AdamW)")
    ap.add_argument(
        "--cos-lr",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="use cosine learning rate schedule (default: off)",
    )
    ap.add_argument("--warmup-epochs", type=float, default=3.0,
                    help="Ultralytics warmup epochs (default 3; lower it for short fine-tunes)")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument(
        "--workers",
        type=int,
        default=6,
        help="DataLoader worker processes (high counts can exhaust memory and crash some systems)",
    )
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.workers > 6:
        print(
            f"warning: --workers={args.workers} exceeds 6; high worker counts can exhaust memory and crash some systems",
            file=sys.stderr,
        )

    project = ROOT / "runs/train"
    if (project / args.name).exists():
        print(f"run {args.name} already exists; pick a new name", file=sys.stderr)
        return 1
    data = Path(args.data).resolve()
    model_path = Path(args.model).resolve()
    for p in (data, model_path):
        if not p.exists():
            print(f"not found: {p}", file=sys.stderr)
            return 1

    import cv2
    from ultralytics import YOLO

    cv2.setNumThreads(0)
    print(
        f"model {model_path}\ndata  {data}\nrun   {project / args.name}\n"
        f"rect={args.rect} fliplr={args.fliplr} mosaic={args.mosaic} "
        f"optimizer={args.optimizer} cos_lr={args.cos_lr} epochs={args.epochs} batch={args.batch}"
    )
    YOLO(str(model_path)).train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        rect=args.rect,
        fliplr=args.fliplr,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        lr0=args.lr0,
        optimizer=args.optimizer,
        cos_lr=args.cos_lr,
        warmup_epochs=args.warmup_epochs,
        device=args.device,
        workers=args.workers,
        project=str(project),
        name=args.name,
        exist_ok=False,
        patience=args.patience,
        max_det=500,
        save=True,
        save_period=5,
        seed=args.seed,
        plots=True,
        val=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
