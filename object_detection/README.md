# Fixed object detector for the nighttime restoration project

Use pretrained **YOLO11s**, with the same weights and settings for every condition. No detector training is required. The default COCO road-user classes are person (`0`), bicycle (`1`), car (`2`), motorcycle (`3`), bus (`5`), and truck (`7`); use `--classes 0` for people only. This implementation is independent of restoration: pass any method's output folder, including combined pipelines, to the same runner.

## Setup and first run

Run from the Nighttime-Object-Detection repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r object_detection/requirements.txt
New-Item -ItemType Directory -Force object_detection/models
.\.venv\Scripts\python.exe object_detection/compare.py --variant raw=low_light_enhancement/data/LOL/test/low --variant enhanced=low_light_enhancement/results/ablations/E5 --model object_detection/models/yolo11s.pt --device 0 --output object_detection/results/lol_demo
```

The first run downloads the official checkpoint. Use `--device cpu` without a supported GPU. Output must be a new directory. The pinned package was tested with this repo's existing PyTorch 2.11.0+cu128 environment; `environment-lock.txt` records the installed environment. Ultralytics is AGPL-3.0 licensed; see its licensing terms for distribution/commercial use.

The existing LOL images are a software smoke test only. Detection counts and confidence are NOT accuracy. The paired low-light evaluator supports smartphone inputs at a 600-pixel longest edge; the separate enhancement exporter supports native dimensions. Deblur and defog integration is deferred; pass their exported images to this runner when ready.

## Shared data and annotations

Suggested layout (not populated with invented experimental data):

```text
object_detection/data/shared/test/
  raw/scene001.png
  enhanced/scene001.png
  deblurred/scene001.png
  defogged/scene001.png
  combined/scene001.png
  labels/scene001.txt
```

Each folder must contain exactly the same filenames and dimensions. Outputs must preserve geometry; equal dimensions cannot detect a crop, shift or warp. Normalize phone EXIF orientation before annotation and restoration. Use one reviewed human annotation file per image, including an empty file for each verified negative. The runner refuses missing labels. Annotate every instance of the selected classes, including hard examples; do not use model predictions as ground truth.

YOLO label format is `class_id center_x center_y width height`, normalized by image width/height. **Preserve original COCO IDs: person=0, bicycle=1, car=2, motorcycle=3, bus=5, truck=7.** Some labeling tools renumber a two-class project to 0/1; remap car labels to 2 before evaluation. The runner checks selected class membership, but cannot detect semantically mislabeled IDs. Verify the mapping manually. For other classes use the pretrained model's IDs consistently. Boxes must lie within image bounds.

```powershell
.\.venv\Scripts\python.exe object_detection/compare.py --variant raw=object_detection/data/shared/test/raw --variant combined=object_detection/data/shared/test/combined --labels object_detection/data/shared/test/labels --classes 0 1 2 3 5 7 --model object_detection/models/yolo11s.pt --device 0 --output object_detection/results/shared_test_v1
```

Add more `--variant NAME=FOLDER` arguments for individual methods and processing orders. Run each artifact condition separately (A, B, C, AB, AC, BC, ABC), and keep captured and synthetic conditions in separate runs. Labels can be shared across synthetic/restored variants only when geometry and object identities are unchanged. Independently captured frames with moving people/cars need their own labels; do not assume a longer-exposure reference is aligned.

## Outputs and interpretation

- `summary.csv` / `summary.json`: one row per method, fixed-threshold precision/recall at box IoU 0.5, mAP50, mAP50-95, and detector time.
- Each variant: bounding-box JPEGs, full predictions JSON, and per-class AP when annotations are supplied.
- `run.json`: settings, class mapping, package versions, checkpoint SHA256, image and annotation hashes.
- Precision/recall use confidence >=0.25 by default and confidence-ordered class-aware one-to-one matching. Freeze this threshold on development data; do not tune it on the final test scenes.
- AP uses the official Ultralytics validator with confidence floor 0.001, NMS IoU 0.7, max 300 detections, FP32, square 640 input, batch 1. The validator's internally optimized precision/recall are not used in the summary.
- mAP averages classes represented by ground truth. Classes with no ground truth have null AP/recall in the per-class output, and the summary records which class IDs enter mAP. A warning identifies missing classes. Do not claim performance for absent classes or compare aggregate mAP across different class sets. On small sets, report per-class AP and object/scene counts alongside aggregate mAP.
- Timings cover detector preprocessing/inference/postprocessing after a warm-up, excluding restoration, model loading and disk I/O. They are a smoke-level measurement, not a full end-to-end runtime benchmark. Measure restoration and total runtime separately for the presentation.

## Collection and experiment plan

Your proposal targets roughly 30-50 scenes, subject to feasibility. The selected scope is all six road-user classes above. Try to represent each in the held-out set; document any absent class. Bicycles/motorcycles and people are separate boxes, not a dedicated rider class. Include varied distances, backgrounds, object sizes, illumination and some negative scenes. Photograph stationary subjects from fixed positions for approximate reference pairs. Preserve originals and record scene ID, capture ID, split, real/synthetic origin, A/B/C presence, exposure/ISO if available, reference filename, and processing parameters.

Keep all photographs and synthetic derivatives of one scene in the same development/test split. Select restoration strength, processing order and detector threshold on development scenes, then freeze them. Collect genuine combined-artifact nighttime photos where feasible; use explicitly labeled synthetic blur/fog on reference scenes for controlled A+B+C comparisons. Synthetic scattering is a supplement, not evidence of real fog performance. Report captured and synthetic results separately. PSNR/SSIM require aligned suitable references; detection evaluation requires bounding-box annotations but not a clean reference photo.

Compare degraded input, each individual method, and the integrated pipeline on the same test images. Choose the best processing order using development data. For the presentation, show the same scene with raw/restored detector boxes and a table of fixed P/R, mAP50, mAP50-95 and runtime. A negative result (better visual quality but worse detection) is a valid finding.

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s object_detection -p test_compare.py
```

`results/lol_smoke` is qualitative integration output. `results/validator_smoke` uses artificial blank images and fabricated boxes solely to exercise validation; its metrics must never be presented as project evidence.

## Primary references

- YOLO11 pretrained detection models: https://docs.ultralytics.com/models/yolo11/
- Prediction API: https://docs.ultralytics.com/modes/predict/
- Validation and metric definitions: https://docs.ultralytics.com/modes/val/
- COCO class IDs: https://docs.ultralytics.com/datasets/detect/coco/
- License: https://www.ultralytics.com/license

## Current collected-data results

[Apartment and road comparison](results/collected_apartment_road/README.md) contains original/Zero-DCE/E5 confidence scores, annotated images, and settings. The `inputs/` copies are retained because the detection run manifest references their exact paths and hashes.

Earlier online demos and CLAHE/gamma experiments have been removed. Use the current collected-data results for the presentation.
