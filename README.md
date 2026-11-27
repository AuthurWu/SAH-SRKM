# SAH + SRKM: Left–Right Semantics-Aware Instance Segmentation

**Public repository:** https://github.com/AuthurWu/SAH-SRKM  
**Private core submodule:** https://github.com/AuthurWu/SAH-SRKM-core (private until publication)

## Embargo notice

This public repository contains the documentation, class configuration, one public example image, and the standalone inference CLI. The core implementation (`src/sah_flip.py`, `src/sah_pairs.py`, `src/srkm.py`) and the trained checkpoint (`src/best.pt`) are hosted in a **private** submodule and will be released publicly together with the paper. Reviewers may request access from the corresponding author (wuzifeng@xujc.com).

## Getting the code

```bash
git clone --recurse-submodules https://github.com/AuthurWu/SAH-SRKM.git
```

If you do not have access to the private submodule, the checkout still works but `src/` stays empty; inference cannot run until access is granted. After publication, fetch the core with `git submodule update --init --recursive`.

## Quick start (after access to the core)

```bash
python -m pip install -r requirements.txt
python predict.py --image examples/sample.jpg --out output.jpg
```

`predict.py` prints a JSON list of instances (category, side, confidence, bounding box, mask flag) and writes an annotated image. CPU inference is supported.

> **Important:** the checkpoint contains a custom `SRKMNeck` class. `predict.py` adds `src/` to `sys.path` before calling `YOLO(...)`, which is required for deserialisation. Any external script loading this checkpoint must import `src/srkm.py` first.

## Repository layout

| Path | Content |
| --- | --- |
| `src/` (private submodule) | SAH flip-time label remapping, left/right pair discovery, SRKM module, and `best.pt` checkpoint |
| `predict.py` | Standalone inference CLI (requires the private submodule) |
| `configs/classes.yaml` | 59 class names (no images or annotations) |
| `examples/sample.jpg` | One image from the **public** VS10K dataset |
| `LICENSE`, `requirements.txt`, `.gitignore` | License, dependencies, ignore rules |

## Interactive demo

Try the deployed model without installing anything:
<https://modelscope.cn/studios/OctoberW/carparts-det2.0>

## Data availability

The primary dataset (VP59) was collected under an insurance-company partnership and is **privacy-restricted; it cannot be released**. No VP59 images or annotations are distributed. To reproduce and verify the reported paired gains, the paper additionally evaluates three **public** vehicle-part datasets:

- **carparts-seg** — [dataset page and download](https://docs.ultralytics.com/datasets/segment/carparts-seg/) (3,833 images, 23 classes; source: Gianmarco Russo, 2023).
- **VehicleSeg10K (VS10K)** — [official project page](https://github.com/Event-AHU/SAV) with [Baidu Drive](https://pan.baidu.com/s/1v0_VfTfzvdxqWw0TG4Ifsw?pwd=8bfb) and [Dropbox](https://www.dropbox.com/scl/fi/tgtdboa4pxa7rtfg9ag52/VehicleSeg10K.zip?rlkey=ex4ssmgb21agqyvg0rysbl9pv&st=o14a1fo3&dl=0) downloads; see also the [paper](https://arxiv.org/abs/2508.04260).
- **DSMLR** — [Car-Parts-Segmentation repository](https://github.com/dsmlr/Car-Parts-Segmentation) (500 images, 18 classes, COCO annotations; [paper](https://doi.org/10.1007/s40747-021-00397-8)).

The source code and trained weights in this repository are sufficient to run inference and to repeat the training protocol on those public datasets.

## Citation

Citation details will be added once the paper is published.

## License

MIT — see `LICENSE`. The trained weights are released for research use only.
