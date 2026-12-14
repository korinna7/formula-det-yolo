# Development

Build the data, train and export the model. Using the model only: [README.md](README.md).

```
build_data.py   builds every data set of a recipe in order, then the mix
configs/        recipes: public.yaml, the public part of the shipped model's training data
builders/       one builder per data source, and build_mix.py
labelfix/       label fixes for sets whose boxes come from rendered web pages
training/       train.py, export_onnx.py, eval_snips.py
common/         shared code: data root, YOLO labels, IBEM parsing
requirements.txt  direct dependencies, pinned (Python 3.12)
```

Not in git: `datasets/` (raw inputs and built sets), `models/pretrained/` (starting weights), `runs/train/` (training output).

## Setup

Requirements: Linux, Python 3.12 and an NVIDIA GPU. With the shipped settings (YOLO26s, 1280 px, batch 12) training peaks at about 20 GB of VRAM; a smaller `--batch` needs less.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the direct dependencies to the versions the published model was trained with. With [uv](https://docs.astral.sh/uv/), `uv venv --python 3.12` and `uv pip install -r requirements.txt` do the same.

Raw inputs, under `datasets/`:

| input | folder |
|---|---|
| [ICDAR 2021 MFD (IBEM)](https://zenodo.org/records/4757865) pages | `IBEM_dataset/` (train `Tr00`, `Tr01`, `Tr10`; val `Va00`, `Va01`) |
| [CnMFD](https://github.com/breezedeus/CnMFD_Dataset) | `external/CnMFD/data/` (`images/`, `labels/`) |
| [OmniDocBench](https://github.com/opendatalab/OmniDocBench) | `external/OmniDocBench/` (`OmniDocBench.json`, `images/`) |
| [OS-Atlas](https://huggingface.co/datasets/OS-Copilot/OS-Atlas-data) desktop screenshots (`desktop_domain/*`) | `external/os-atlas-desktop/images/` |
| [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) | `external/screenspot-v2/raw/` |

Starting weights: `yolo26s_doc_layout.pt` from [Armaggheddon/yolo26-document-layout](https://huggingface.co/Armaggheddon/yolo26-document-layout) in `models/pretrained/yolo26-document-layout/`.

## Reproduce

```bash
python build_data.py --recipe configs/public.yaml
python training/train.py --model models/pretrained/yolo26-document-layout/yolo26s_doc_layout.pt \
    --data datasets/mix_public/dataset.yaml --name <run> --epochs 30 --batch 12 --seed 7
python training/export_onnx.py runs/train/<run>/weights/best.pt --out mfd.onnx
python training/eval_snips.py --model mfd.onnx --data datasets/omnidocbench --split test
```

1. Build the data sets of the recipe and their mix.
2. Fine-tune the document-layout model with the settings of the shipped model.
3. Export to ONNX.
4. Score on the OmniDocBench test split, or on any other built set.

The public recipe is about half of the shipped model's training data (see [README.md](README.md#training-data)), so these steps give a similar model, not the shipped one.

## Data

`build_data.py` builds each set into `datasets/<name>`:

- A set that already exists is skipped; builders never overwrite.
- `--dry-run` prints the commands, and `--only <name>` builds a single set.
- Every builder also runs alone: `python builders/<builder>.py --help`.

| set in `configs/public.yaml` | builder | content (train / val images) |
|---|---|---|
| `ibem_crops` | `build_ibem.py` | snip-sized crops of the IBEM pages with their gold formula boxes (4,250 / 680) |
| `ibem_bands` | `build_supplement.py` | page-wide bands and dark copies of a quarter of the crops (2,500 / 500) |
| `ibem_textneg` | `build_text_negative_dataset.py` | formula-free text strips, half of them dark (2,000 / 400) |
| `cnmfd` | `build_cnmfd.py` | whole CnMFD pages, 5 % of each font as val |
| `omnidocbench` | `build_omnidocbench.py` | OmniDocBench pages whose inline formulas are all boxed, and pages without inline math, split 60 / 40 into train and test by document |
| `os-atlas_tiles` | `build_screenshot_tiles.py` | formula-free crops of OS-Atlas screenshots (train) |
| `screenspot-v2_tiles` | `build_screenshot_tiles.py` | formula-free crops of ScreenSpot-v2 (test only) |
| `mix_public` | `build_mix.py` | the sets above without ScreenSpot-v2: CnMFD capped at 3,000 pages, the OmniDocBench train split twice, 3,000 OS-Atlas tiles |

Labels:

- Anything rendered as math is a formula, including single letters. Bare numbers, dates, code identifiers, `[1]` and `(1)` are not.
- Boxes are tight to the math ink and stop before the punctuation that follows.
- Sets built from rendered web pages, which take their boxes from the browser layout, need two fixes. `labelfix/tighten_labels.py` shrinks each box to its ink, because layout boxes are as tall as the text line. `labelfix/trim_labels.py` cuts sentence punctuation off the edges of inline boxes. Both write a new set, and `labelfix/edge_punct.py audit` counts the boxes that still hold punctuation.

## Training

- `training/train.py --model <weights> --data <dataset.yaml> --name <run>` runs Ultralytics at `imgsz=1280` and writes to `runs/train/<run>`. An existing run name is refused.
- The shipped model is one 30-epoch run from the document-layout weights at batch 12, seed 7. The other options are at their defaults (`--help`).
- If a validation pass runs out of GPU memory, set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Export and evaluation

- `training/export_onnx.py <best.pt> --out mfd.onnx` writes ONNX like the shipped file: `imgsz=1280`, dynamic shape, opset 17, no NMS. It replaces the Ultralytics `description` metadata and fails if any metadata value holds a local path. `--clean <in.onnx>` cleans an existing file.
- `training/eval_snips.py --model <model> --data <set> --split <split>` scores like the app runs the model (1280 letterbox, conf 0.25, NMS IoU 0.45). It reports formula-free images with a detection, false boxes, and recall per class at IoU 0.5. `--edge-punct` also counts predicted inline boxes that hold punctuation, and `--tile 1280` cuts large snips into windows.
