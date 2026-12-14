#!/usr/bin/env python3
"""Snip benchmark: false positives on formula-free images and recall, per source.

Runs a model the way the exe does (square 1280 letterbox, i.e. the static ONNX
input, conf 0.25, NMS IoU 0.45) on
a YOLO-layout dataset and reports, per group:

- neg images with >= 1 detection / formula-free images (the number that hurts
  users: text snips sent to the formula recognizer),
- unmatched (false-positive) boxes,
- recall per class at IoU 0.5.

Only classes 0 and 1 (formulas) are predicted by default (`--classes`), so a
model with extra classes is scored on formulas alone. Images listed
in the dataset's `exclude.txt` are skipped (`--no-exclude` to keep them).

`--tile N` mirrors the app's planned tiling of large snips: an image whose
long side exceeds N is cut into N x N windows (smaller where the image is
smaller) at native scale, stepping by N - overlap along each axis, the last
window flush with the image edge. Each window is predicted like a whole snip.
Boxes that touch an interior window edge (within `--seam-margin` px) are set
aside, because with overlap >= the formula width the same formula lies whole
in a neighbouring window. The rest are merged by class-wise NMS and a
containment rule (a box > 70 % inside a larger same-class box is dropped).
Seam boxes then only fill gaps: same-class seam boxes from different windows
that overlap (vertical IoU > 0.5) are joined into their union, and a joined
box is added if it does not overlap a kept box. That recovers formulas wider
than the overlap, which no single window holds whole.

Groups come from `manifest.jsonl` (`source_group`, plus theme) when the dataset
has one (e.g. screenshot tiles); otherwise everything is one
group.

    python training/eval_snips.py --model runs/train/<run>/weights/best.pt \
        --data datasets/eval_snips --split all --out runs/eval/<run>_eval_snips.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.dataset import read_exclude  # noqa: E402
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_items(data: Path, split: str) -> list[dict]:
    splits = ("train", "val", "test") if split == "all" else (split,)
    manifest = data / "manifest.jsonl"
    if manifest.exists():
        rows = [json.loads(line) for line in manifest.open(encoding="utf-8") if line.strip()]
        items = []
        for r in rows:
            if r.get("split") not in splits:
                continue
            render = r.get("render") or {}
            theme = r.get("theme") or "{}/{}".format(render.get("theme_effective", "?"), render.get("theme_method", "?"))
            items.append({"image": data / r["image"], "label": data / r["label"],
                          "group": r.get("source_group", "all"), "theme": theme})
        return items
    items = []
    for s in splits:
        if not (data / "images" / s).is_dir():
            continue
        for img in sorted((data / "images" / s).iterdir()):
            if img.suffix.lower() in IMG_EXT:
                items.append({"image": img, "label": data / "labels" / s / (img.stem + ".txt"),
                              "group": "all", "theme": "?"})
    return items


def tile_starts(size: int, tile: int, step: int) -> list[int]:
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile, step))
    starts.append(size - tile)
    return sorted(set(starts))


def merge_tiles(boxes, confs, clss, iou_thr: float) -> list[int]:
    """Indices to keep: class-wise NMS, then drop boxes mostly inside a larger same-class box."""
    order = sorted(range(len(boxes)), key=lambda i: -confs[i])
    keep: list[int] = []
    for i in order:
        bi = boxes[i]; ai = (bi[2] - bi[0]) * (bi[3] - bi[1])
        ok = True
        for j in keep:
            if clss[j] != clss[i]:
                continue
            bj = boxes[j]
            if iou(bi, bj) > iou_thr:
                ok = False; break
            inter = max(0.0, min(bi[2], bj[2]) - max(bi[0], bj[0])) * max(0.0, min(bi[3], bj[3]) - max(bi[1], bj[1]))
            aj = (bj[2] - bj[0]) * (bj[3] - bj[1])
            if inter > 0.7 * min(ai, aj):
                ok = False; break
        if ok:
            keep.append(i)
    return keep


def predict_tiled(model, path: str, args) -> tuple[tuple[int, int], list, list]:
    import cv2
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    t, step, m = args.tile, args.tile - args.tile_overlap, args.seam_margin
    xs, ys = tile_starts(w, t, step), tile_starts(h, t, step)
    boxes, confs, clss, seam = [], [], [], []
    for y0 in ys:
        for x0 in xs:
            x1, y1 = min(w, x0 + t), min(h, y0 + t)
            r = model.predict(im[y0:y1, x0:x1], imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                              device=args.device, rect=False, verbose=False, classes=args.classes)[0]
            for b, c, k in zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist(),
                               r.boxes.cls.cpu().numpy().tolist()):
                if (x0 > 0 and b[0] <= m) or (y0 > 0 and b[1] <= m) or \
                        (x1 < w and b[2] >= x1 - x0 - m) or (y1 < h and b[3] >= y1 - y0 - m):
                    seam.append([[b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0], c, int(k)])
                    continue
                boxes.append([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]); confs.append(c); clss.append(int(k))
    keep = merge_tiles(boxes, confs, clss, args.iou)
    out_b, out_c = [boxes[i] for i in keep], [confs[i] for i in keep]
    out_k = [clss[i] for i in keep]
    # join overlapping same-class seam boxes (union), then fill gaps only
    joined: list[list] = []
    for b, c, k in sorted(seam, key=lambda x: -x[1]):
        for jb in joined:
            vb = max(0.0, min(b[3], jb[0][3]) - max(b[1], jb[0][1]))
            vu = max(b[3], jb[0][3]) - min(b[1], jb[0][1])
            hx = min(b[2], jb[0][2]) - max(b[0], jb[0][0])
            if jb[2] == k and vu > 0 and vb / vu > 0.5 and hx > 0:
                jb[0] = [min(b[0], jb[0][0]), min(b[1], jb[0][1]), max(b[2], jb[0][2]), max(b[3], jb[0][3])]
                break
        else:
            joined.append([b, c, k])
    for b, c, k in joined:
        ab = (b[2] - b[0]) * (b[3] - b[1])
        clash = False
        for q, qk in zip(out_b, out_k):
            inter = max(0.0, min(b[2], q[2]) - max(b[0], q[0])) * max(0.0, min(b[3], q[3]) - max(b[1], q[1]))
            if qk == k and (iou(b, q) > 0.3 or inter > 0.5 * min(ab, (q[2] - q[0]) * (q[3] - q[1]))):
                clash = True; break
        if not clash:
            out_b.append(b); out_c.append(c); out_k.append(k)
    return (h, w), out_b, out_c, out_k


def read_labels(path: Path, w: int, h: int) -> list[tuple[int, list[float]]]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
        out.append((c, [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="dataset folder (images/, labels/, optional manifest.jsonl)")
    ap.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", help="write the summary JSON here")
    ap.add_argument("--list-fp", help="write formula-free images with detections (path, max conf) here")
    ap.add_argument("--classes", type=int, nargs="+", default=[0, 1], help="classes to predict (formulas)")
    ap.add_argument("--no-exclude", action="store_true", help="also score images listed in exclude.txt")
    ap.add_argument("--tile", type=int, default=0, help="tile images whose long side exceeds this (0 = off)")
    ap.add_argument("--tile-overlap", type=int, default=640, help="overlap between neighbouring tiles, px")
    ap.add_argument("--seam-margin", type=float, default=2.0, help="px; boxes this close to an interior edge are dropped")
    ap.add_argument("--edge-punct", action="store_true",
                    help="report edge-punctuation rate of predicted inline boxes and signed edge offsets vs GT")
    args = ap.parse_args()

    from ultralytics import YOLO
    if args.edge_punct:
        import cv2
        from labelfix.edge_punct import edge_punct

    data = Path(args.data)
    items = load_items(data, args.split)
    excl = set() if args.no_exclude else read_exclude(data)
    n0 = len(items)
    items = [it for it in items if Path(it["image"]).resolve() not in excl]
    if n0 > len(items):
        print(f"excluded {n0 - len(items)} images (exclude.txt)")
    if not items:
        print("no images", file=sys.stderr)
        return 1
    model = YOLO(args.model)

    neg = collections.Counter(); neg_hit = collections.Counter()
    th_neg = collections.Counter(); th_hit = collections.Counter()
    fp_boxes = collections.Counter(); n_pred = collections.Counter()
    gt = collections.defaultdict(collections.Counter); tp = collections.defaultdict(collections.Counter)
    ep_m_tot = collections.Counter(); ep_m_hit = collections.Counter()
    ep_m_left = collections.Counter(); ep_m_right = collections.Counter()
    ep_u_tot = collections.Counter(); ep_u_hit = collections.Counter()
    ep_u_left = collections.Counter(); ep_u_right = collections.Counter()
    off_dl_px = collections.defaultdict(list); off_dr_px = collections.defaultdict(list)
    off_dl_h = collections.defaultdict(list); off_dr_h = collections.defaultdict(list)
    fp_list = []
    n_tiled = 0

    def predict_chunk(chunk):
        nonlocal n_tiled
        out = [None] * len(chunk)
        plain = []
        for k, it in enumerate(chunk):
            if args.tile:
                from PIL import Image
                with Image.open(it["image"]) as im:
                    if max(im.size) > args.tile:
                        out[k] = predict_tiled(model, str(it["image"]), args); n_tiled += 1
                        continue
            plain.append(k)
        if plain:
            results = model.predict([str(chunk[k]["image"]) for k in plain], imgsz=args.imgsz, conf=args.conf,
                                    iou=args.iou, device=args.device, rect=False, verbose=False,
                                    classes=args.classes)
            for k, res in zip(plain, results):
                out[k] = (
                    res.orig_shape,
                    res.boxes.xyxy.cpu().numpy().tolist(),
                    res.boxes.conf.cpu().numpy().tolist(),
                    [int(c) for c in res.boxes.cls.cpu().numpy().tolist()],
                )
        return out

    for start in range(0, len(items), args.batch):
        chunk = items[start:start + args.batch]
        for it, ((h, w), pred, confs, pred_cls) in zip(chunk, predict_chunk(chunk)):
            labels = read_labels(it["label"], w, h)
            g = it["group"]
            n_pred[g] += len(pred)
            if not labels:
                neg[g] += 1; th_neg[it["theme"]] += 1
                if pred:
                    neg_hit[g] += 1; th_hit[it["theme"]] += 1
                    fp_list.append((str(it["image"]), round(max(confs), 3)))
            used: set[int] = set()
            matched_gt: dict[int, tuple[int, list[float]]] = {}
            for c, box in labels:
                gt[g][c] += 1
                best, bj = 0.0, -1
                for j, q in enumerate(pred):
                    if j not in used:
                        v = iou(box, q)
                        if v > best:
                            best, bj = v, j
                if best >= 0.5:
                    tp[g][c] += 1; used.add(bj)
                    matched_gt[bj] = (c, box)
            fp_boxes[g] += len(pred) - len(used)

            if args.edge_punct and any(k == 0 for k in pred_cls):
                im = cv2.imread(str(it["image"]), cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    for j, (q, pk) in enumerate(zip(pred, pred_cls)):
                        if pk != 0:
                            continue
                        res = edge_punct(im, tuple(q))
                        lf = res.left.kind is not None
                        rf = res.right.kind is not None
                        hit = lf or rf
                        if j in matched_gt:
                            ep_m_tot[g] += 1
                            if hit:
                                ep_m_hit[g] += 1
                            if lf:
                                ep_m_left[g] += 1
                            if rf:
                                ep_m_right[g] += 1
                            gt_c, gt_box = matched_gt[j]
                            if gt_c == 0:
                                dl_px = q[0] - gt_box[0]
                                dr_px = q[2] - gt_box[2]
                                gt_h = max(1e-6, gt_box[3] - gt_box[1])
                                off_dl_px[g].append(dl_px)
                                off_dr_px[g].append(dr_px)
                                off_dl_h[g].append(dl_px / gt_h)
                                off_dr_h[g].append(dr_px / gt_h)
                        else:
                            ep_u_tot[g] += 1
                            if hit:
                                ep_u_hit[g] += 1
                            if lf:
                                ep_u_left[g] += 1
                            if rf:
                                ep_u_right[g] += 1

    groups = sorted(set(neg) | set(gt) | set(n_pred))
    summary = {"model": args.model, "data": str(data), "split": args.split, "conf": args.conf,
               "iou": args.iou, "imgsz": args.imgsz, "classes": args.classes, "excluded": n0 - len(items),
               "tile": args.tile, "tile_overlap": args.tile_overlap if args.tile else None, "tiled_images": n_tiled,
               "images": len(items), "groups": {}}
    if args.edge_punct:
        summary["edge_punct"] = True
        summary["edge_offset_sign"] = "pred - gt"
    print(f"{'group':14s} {'neg hit':>9s} {'FP boxes':>9s} {'inline R':>11s} {'isolated R':>11s}")
    for g in groups + ["TOTAL"]:
        sel = groups if g == "TOTAL" else [g]
        nn = sum(neg[x] for x in sel); nh = sum(neg_hit[x] for x in sel)
        fb = sum(fp_boxes[x] for x in sel)
        r = {c: (sum(tp[x][c] for x in sel), sum(gt[x][c] for x in sel)) for c in (0, 1)}
        grp_entry = {"neg_images": nn, "neg_with_detection": nh, "fp_boxes": fb,
                     "inline_tp_gt": r[0], "isolated_tp_gt": r[1]}
        if args.edge_punct:
            m_tot = sum(ep_m_tot[x] for x in sel)
            m_hit = sum(ep_m_hit[x] for x in sel)
            m_l = sum(ep_m_left[x] for x in sel)
            m_r = sum(ep_m_right[x] for x in sel)
            u_tot = sum(ep_u_tot[x] for x in sel)
            u_hit = sum(ep_u_hit[x] for x in sel)
            u_l = sum(ep_u_left[x] for x in sel)
            u_r = sum(ep_u_right[x] for x in sel)
            a_tot = m_tot + u_tot
            a_hit = m_hit + u_hit
            dl_px_vals = [v for x in sel for v in off_dl_px[x]]
            dr_px_vals = [v for x in sel for v in off_dr_px[x]]
            dl_h_vals = [v for x in sel for v in off_dl_h[x]]
            dr_h_vals = [v for x in sel for v in off_dr_h[x]]
            n_off = len(dl_px_vals)
            grp_entry["edge_punct"] = {
                "matched_inline": m_tot,
                "matched_flagged": m_hit,
                "matched_rate": round(m_hit / m_tot, 4) if m_tot else None,
                "matched_left_flagged": m_l,
                "matched_right_flagged": m_r,
                "unmatched_inline": u_tot,
                "unmatched_flagged": u_hit,
                "unmatched_rate": round(u_hit / u_tot, 4) if u_tot else None,
                "unmatched_left_flagged": u_l,
                "unmatched_right_flagged": u_r,
                "total_inline": a_tot,
                "total_flagged": a_hit,
                "total_rate": round(a_hit / a_tot, 4) if a_tot else None,
                "offset_count": n_off,
                "mean_dx_left_px": round(sum(dl_px_vals) / n_off, 3) if n_off else None,
                "mean_dx_right_px": round(sum(dr_px_vals) / n_off, 3) if n_off else None,
                "mean_dx_left_h": round(sum(dl_h_vals) / n_off, 4) if n_off else None,
                "mean_dx_right_h": round(sum(dr_h_vals) / n_off, 4) if n_off else None,
            }
        summary["groups"][g] = grp_entry
        print(f"{g:14s} {f'{nh}/{nn}':>9s} {fb:9d} {f'{r[0][0]}/{r[0][1]}':>11s} {f'{r[1][0]}/{r[1][1]}':>11s}")
    if args.edge_punct:
        print(f"\n{'group':14s} {'match ep':>15s} {'unmatch ep':>15s} {'all ep':>15s} {'dL(px/h)':>16s} {'dR(px/h)':>16s}")
        for g in groups + ["TOTAL"]:
            ep = summary["groups"][g]["edge_punct"]
            m_str = f"{ep['matched_flagged']}/{ep['matched_inline']} ({ep['matched_rate']*100:.1f}%)" if ep["matched_inline"] else "0/0 (n/a)"
            u_str = f"{ep['unmatched_flagged']}/{ep['unmatched_inline']} ({ep['unmatched_rate']*100:.1f}%)" if ep["unmatched_inline"] else "0/0 (n/a)"
            a_str = f"{ep['total_flagged']}/{ep['total_inline']} ({ep['total_rate']*100:.1f}%)" if ep["total_inline"] else "0/0 (n/a)"
            if ep["offset_count"]:
                dl_str = f"{ep['mean_dx_left_px']:+.2f}/{ep['mean_dx_left_h']:+.3f}"
                dr_str = f"{ep['mean_dx_right_px']:+.2f}/{ep['mean_dx_right_h']:+.3f}"
            else:
                dl_str = "n/a"
                dr_str = "n/a"
            print(f"{g:14s} {m_str:>15s} {u_str:>15s} {a_str:>15s} {dl_str:>16s} {dr_str:>16s}")
    summary["themes"] = {t: [th_hit[t], th_neg[t]] for t in sorted(th_neg)}
    if len(th_neg) > 1:
        print("neg hit by theme: " + ", ".join(f"{t} {th_hit[t]}/{th_neg[t]}" for t in sorted(th_neg)))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.list_fp:
        Path(args.list_fp).parent.mkdir(parents=True, exist_ok=True)
        Path(args.list_fp).write_text("".join(f"{p}\t{c}\n" for p, c in sorted(fp_list, key=lambda x: -x[1])),
                                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
