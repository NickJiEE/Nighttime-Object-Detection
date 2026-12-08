# Enhancement exporter for detection

`src/detection_enhance.py` supplies `LowLightEnhancer`, also used by the paired-data evaluator. Keep this module and its Zero-DCE checkpoint.

`enhance_for_detection.py` exports matched raw/enhanced PNG folders at native dimensions. It requires normalized EXIF orientation, unique input stems, and a new output directory.

- `--strength 1 --denoise-strength 0`: plain Zero-DCE.
- `--strength 1 --denoise-strength 5`: adaptive E5 (tau=0.5, blending=1).
- Default: 25% Zero-DCE blend without denoising; an exploratory setting, not the final E5 experiment.
- `--device cuda:0` enables GPU enhancement; the detector runner uses `--device 0`.

Supply `--input` and `--output` paths explicitly. Run `python low_light_enhancement/scripts/enhance_for_detection.py --help` for options. Native-resolution phone images may require substantial GPU memory.

The final [apartment and road comparison](../../object_detection/results/collected_apartment_road/README.md) instead reuses the paired evaluation's 600-pixel-longest-edge E0/E2/E5 outputs. It records fixed YOLO settings, confidence scores, and annotated images. Confidence changes on these two images are not detection accuracy or mAP.

Old online-sample experiments and their obsolete paths are no longer part of the current results.
