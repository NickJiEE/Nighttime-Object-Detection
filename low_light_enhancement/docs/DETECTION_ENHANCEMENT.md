# Low-light enhancement for object detection

## Finding

The original E5 pipeline is correctly implemented and its output was reproduced pixel-for-pixel in this ablation. No image resizing caused the earlier confidence drop. Frozen E5 settings are NLM h=5, tau=0.5, blending=1, followed by eight-step pretrained Zero-DCE.

On the selected pedestrian, denoising alone scored 0.8438, raw scored 0.8475, Zero-DCE alone scored 0.7399, and E5 scored 0.4681. This supports a harmful interaction between the denoising and full enhancement on this example, not a claim that denoising alone caused the drop.

## Implemented candidate

`src/detection_enhance.py` provides native-resolution inference with optional denoising and a blend of original and enhanced RGB pixels. The exploratory default is no denoising and strength=0.25:

`output = 0.75 * original + 0.25 * ZeroDCE(original)`

No detector score is used at inference to select outputs. Original E5 scripts and frozen parameters are unchanged. Strength=1, denoise_strength=5 reproduces the frozen E5 configuration. Strength=0 is identity. This is an experimental candidate, not a validated replacement for raw input.

## Results

Ten configurations were compared on five previously viewed development images. The best mean confidence proxy was blend_25. That setting was recorded in `test_low_light_detection/ablation/selection.json`, then tested without retuning on five additional public samples from the same repository mirror.

| Input | Development mean confidence | Additional-sample mean confidence |
| --- | ---: | ---: |
| Raw | 0.6668 | 0.6522 |
| Original E5 | 0.5892 | 0.5565 |
| No denoising, 25% Zero-DCE blend | 0.6714 | 0.6293 |

Each mean uses 15 fixed raw-image detections across five images. Candidates are matched one-to-one by class and IoU >= 0.5. Raw anchors require confidence >= 0.25; candidate predictions are retained down to 0.001, with unmatched anchors scored zero. All use identical YOLO11s weights, 640 square preprocessing, FP32, NMS IoU=0.7, max_det=300. Raw-anchor means are not detection accuracy and ignore potentially useful new detections. The same denominator avoids falsely improving the mean by dropping difficult detections.

In the additional sample, both E5 and the candidate retain only 13 of 15 raw anchors above confidence 0.25. Thus the candidate is better than E5 on mean confidence but does not consistently improve on raw input. The original pedestrian remains slightly below raw (0.8392 versus 0.8475).

These are small, unlabeled convenience samples, not a representative held-out benchmark. Images and source URLs/hashes are recorded under `object_detection/data/online_demo` and `online_holdout`. Full outputs, candidate configurations and confidence comparisons are under `test_low_light_detection/ablation`, with additional-sample results in its `holdout` subfolder.

## Use

From the repository root:

```powershell
.\.venv\Scripts\python.exe low_light_enhancement/scripts/enhance_for_detection.py --input object_detection/data/online_demo --output test_low_light_detection/new_gentle_run --device cuda:0
.\.venv\Scripts\python.exe object_detection/compare.py --variant raw=test_low_light_detection/new_gentle_run/raw --variant gentle=test_low_light_detection/new_gentle_run/enhanced --model object_detection/models/yolo11s.pt --device 0 --output test_low_light_detection/new_gentle_detections
```

Choose fresh output directories. Use `--device cpu` for the enhancer and `--device cpu` for the detector without CUDA. Input files must have unique stems and normalized EXIF orientation. The exporter creates matched raw/enhanced lossless PNG pairs, preserving pixel dimensions. `--strength` changes the enhancement blend; `--denoise-strength` optionally enables adaptive NLM. Do not tune these on final test scenes.

## Next experiment

Annotate a larger collection of night road scenes, with scene-disjoint development and final test sets. Compare raw, original E5, and the frozen gentle variant using per-class AP, fixed-threshold precision and recall. Retain raw as a baseline. More aggressive confidence optimization on these same images would overfit and could raise scores for false positives. If preprocessing still fails, detector fine-tuning on labeled night images is a separate experiment that changes the original fixed-detector study.

## Verification

Three tests cover exact identity, native dimensions/range, blend arithmetic and invalid parameters. The exporter output matches the ablation output pixel-for-pixel, and the refactored E5 configuration matches the previous one-image experiment pixel-for-pixel.

## Archive notice

This document records the previous Zero-DCE experiment. Its test folders and online inputs now live under `experiments/archive/2026-12-03_prior_tests/` with their former relative paths preserved. Historical commands above require updated input paths. The current independent CLAHE/gamma experiment is documented in `experiments/contrast_restart/README.md` at repository root.
