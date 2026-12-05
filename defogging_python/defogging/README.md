# Defogging: DCP + Local Atmospheric Light (50/50 blend)

## Quick start
```
pip install -r requirements.txt
```
1. Put foggy images in `input/`
2. Run `python defog.py`
3. Results are saved in `output/` (same file names as PNG, same size as the input)

## Options
```
python defog.py --input path/to/foggy --output path/to/results
python defog.py --blend 1.0     # 100% local A (no blend)
python defog.py --method dcp    # plain DCP baseline
```

## What it does
1. Dark Channel Prior (He et al.) estimates the transmission map.
2. Atmospheric light A is estimated locally: max filter (121x121, per color) -> Gaussian smoothing -> 50/50 blend with global A (removes halos around lights).
3. The scattering model I = J t + A (1 - t) is inverted to recover J.

Window sizes scale automatically with image size. Python port of the MATLAB code (`DCPLocalA.m`).
