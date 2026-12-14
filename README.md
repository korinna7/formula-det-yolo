# formula-det-yolo

A small YOLO detector that finds math formulas in screenshots and document snips. It returns one box per formula, so that a formula recognizer can turn each box into LaTeX. It is used by [snipocr-formula](https://github.com/korinna7/snipocr-formula). To rebuild the data or retrain, see [DEVELOPMENT.md](DEVELOPMENT.md).

| | |
|---|---|
| File | `mfd.onnx` (38 MB) |
| Version | `v9e` (YOLO26s), called `mfd-yolo26s-v9e` in snipocr-formula |
| Architecture | Ultralytics YOLO26s, 9.5 M parameters |
| Base | fine-tuned from the YOLO26s model of [yolo26-document-layout](https://huggingface.co/Armaggheddon/yolo26-document-layout) (document layout, trained on DocLayNet) |
| Input | RGB image, letterboxed to 1280 x 1280 (dynamic shape) |
| Classes | `0` = `inline_formula` (wrap as `$...$`), `1` = `isolated_formula` (wrap as `$$...$$`) |
| Output | `output0`, shape `[batch, 6, anchors]` (4 box values, 2 class scores). Not end-to-end: NMS has to be applied separately. |

Text lines are not detected. Single letters and symbols typeset as math count as formulas; plain numbers, dates, code identifiers, citation labels like `[1]` and equation tags like `(1)` do not. Boxes end before the punctuation that follows a formula. The surrounding text can be English, Chinese, Japanese or Korean.

## Download

Get `mfd.onnx` from the [latest release](https://github.com/korinna7/formula-det-yolo/releases/latest). The repo itself holds no weights or data. The same file (`mfd.onnx` of `v9e`, sha256 `963337ee312aa79bec462dabdcf01d29502f96a8e719ba8f55cc569cc7041a4a`) is an asset of this repo's releases and is pinned in the `models-v2` release of [snipocr-formula](https://github.com/korinna7/snipocr-formula).

## Use

With `pip install ultralytics onnxruntime`:

```python
from ultralytics import YOLO

model = YOLO("mfd.onnx", task="detect")
result = model.predict("snip.png", imgsz=1280, conf=0.25, iou=0.45, rect=False)[0]

for box in result.boxes:
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(result.names[int(box.cls)], round(float(box.conf), 2), (x1, y1, x2, y2))
```

Without Ultralytics, scale the image so its long side is 1280, pad it to 1280 x 1280 with grey (114), and run NMS (confidence 0.25, IoU 0.45). The settings the model needs are in the ONNX `metadata_props` (`task`, `imgsz`, `names`, `stride`, `end2end`):

```python
import onnx

meta = {p.key: p.value for p in onnx.load("mfd.onnx").metadata_props}
print(meta["imgsz"], meta["names"], meta["end2end"])
```

## Results

Untiled, with the settings above ([training/eval_snips.py](training/eval_snips.py)). A formula counts as found at IoU 0.5. Test pages are held out from training by source URL, document or site.

| Test set | Formula-free images hit | Inline found | Isolated found |
|---|---|---|---|
| ScreenSpot-v2 screenshot tiles (2,250 crops, no formulas) | 13 / 2,250 | n/a | n/a |
| OmniDocBench, our test split ¹ (400 pages) | 2 / 381 | 43 / 124 | 22 / 25 |
| Rendered English web pages, among them math.stackexchange.com posts (944 images, unpublished) | 3 / 425 | 1,876 / 1,978 | 497 / 504 |
| Rendered Chinese, Japanese and Korean web pages (194 images, unpublished) | 0 / 100 | 809 / 838 | 107 / 110 |
| Forum pages in English, Chinese, Japanese and Korean from sites never trained on (450 images, unpublished) | 6 / 446 | 13 / 14 | 1 / 1 |
| 7 real high-DPI screen captures (unpublished) | 0 / 1 | 33 / 33 | 33 / 33 |

¹ Detection on our own selection and split of the OmniDocBench pages ([builders/build_omnidocbench.py](builders/build_omnidocbench.py)), not the benchmark's official scores, which rate whole document parsers. The 124 inline labels sit on 11 pages. Most misses are things our rules do not count as formulas (circled numbers like ①, Roman numerals, "100 ℃"), one handwritten notebook page, and stacked fractions standing alone as answer options.

## Limitations

- Snips larger than 1280 px are shrunk, so small text gets hard to read. Blurred text, UI icons and thumbnails can also trigger false boxes.
- Inline formulas in Chinese documents are found less often than in English ones. Stacked fractions standing alone, such as multiple-choice options, are often missed.
- Handwritten math is not supported.
- Chinese, Japanese and Korean text lines sometimes produce false formula boxes.
- A display formula over two lines with words in between is sometimes split or half missed. Coloured ink and highlighted words are less reliable.

## Training data

| Source | Used for | License |
|---|---|---|
| [ICDAR 2021 Mathematical Formula Detection (IBEM)](https://zenodo.org/records/4757865) | training data and text negatives | CC BY 4.0 |
| [CnMFD](https://github.com/breezedeus/CnMFD_Dataset) (synthetic Chinese pages) | training data | CC BY 4.0 |
| [OmniDocBench](https://github.com/opendatalab/OmniDocBench) | training data (train split), test (test split) | research only, not for commercial use |
| [Marmot Chinese math set](https://www.icst.pku.edu.cn/cpdp/sjzy/) (Peking University) | training data, on page images we rendered from its CEB e-books (the set ships none) | free for research |
| [OS-Atlas](https://huggingface.co/datasets/OS-Copilot/OS-Atlas-data) screenshots | training negatives | Apache-2.0 |
| [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) screenshots | test only | Apache-2.0 |
| [yolo26-document-layout](https://huggingface.co/Armaggheddon/yolo26-document-layout) | starting weights (trained on [DocLayNet](https://github.com/DS4SD/DocLayNet), CDLA-Permissive-1.0) | MIT |

About half of the 34,000 training images (repeats counted) come from these public sets. The rest are our own renders of web pages in English, Chinese, Japanese and Korean, partly CC BY-SA content. Testing also used a small set of real-use snips. These are not published.

## License

Copyright (C) 2026 korinna7. The code and the model are AGPL-3.0-only, because they build on Ultralytics YOLO (AGPL-3.0); see [LICENSE](LICENSE). The training sets keep their own licenses, listed above.
