# Nighttime Object Detection

Low-light enhancement, motion deblurring, and defogging for nighttime object detection.

## Final low-light results

- [Collected low-light evaluation](low_light_enhancement/results/collected_lowlight/README.md): six scenes processed with E0-E5; four aligned pairs scored. Includes metrics, comparison images, and slide examples.
- Previous LOL-v1 benchmark: [baseline protocol](low_light_enhancement/results/baselines/PROTOCOL.md) and [E2-E5 ablation protocol](low_light_enhancement/results/ablations/PROTOCOL.md). Retained for the previous-results slide and reproducibility.
- [Apartment and road detection comparison](object_detection/results/collected_apartment_road/README.md): original, plain Zero-DCE, and adaptive E5 with fixed YOLO11s settings.

## Code and setup

- [Low-light enhancement](low_light_enhancement/README.md)
- [Object detection](object_detection/README.md)
- [Motion deblurring](motion_deblurring/README.md)
- [Python defogging](defogging_python/defogging/README.md); MATLAB implementation in `defogging_matlab/`.

Collected originals are preserved in `low_light_enhancement/results/collected_lowlight/data/` and `object_detection/data/`. Model weights, third-party dependencies, dataset provenance, and frozen experiment configurations are retained.
