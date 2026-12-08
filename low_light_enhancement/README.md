# Low-light environment

Run commands from the repository root in VS Code's terminal.

## Use the environment

```powershell
.\.venv\Scripts\Activate.ps1
python low_light_enhancement/scripts/check_environment.py
```

If PowerShell blocks activation, use the interpreter directly (no policy change needed):

```powershell
.\.venv\Scripts\python.exe low_light_enhancement/scripts/check_environment.py
```

Workspace settings nominate `.venv/Scripts/python.exe`. If VS Code already has an interpreter selected, run **Python: Select Interpreter** and choose this environment. New terminals can activate it automatically.

## Layout and removal

- `.venv/`: isolated Python packages and temporary installer files; no global Python packages were installed.
- `low_light_enhancement/third_party/`: unmodified downloaded source, bundled sample data, and Zero-DCE checkpoint; ignored by Git.
- `low_light_enhancement/scripts/check_environment.py`: repeatable synthetic compatibility check.
- `low_light_enhancement/results/environment/`: local verification record; ignored by Git.
- `requirements.txt`: direct scientific Python dependencies.
- `requirements-lock.txt`: exact installed packages, including CUDA PyTorch, after validation.

To remove installed packages later, close processes using this environment and delete only the repository's `.venv` folder. Downloaded sources/checkpoints can be removed separately by deleting `low_light_enhancement/third_party`. Your project source and global Python remain intact. Remove or update `.vscode/settings.json` if you stop using this environment.

## Recreate

Use Python 3.13 on Windows x64. The GPU build uses the official CUDA 12.8 wheel index; a separate CUDA toolkit is not needed for this inference setup.

```powershell
python -m venv .venv
New-Item -ItemType Directory -Force .venv/tmp
$env:TEMP = Join-Path $PWD '.venv/tmp'
$env:TMP = $env:TEMP
.\.venv\Scripts\python.exe -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu128 -r low_light_enhancement/requirements-lock.txt

git clone https://github.com/Li-Chongyi/Zero-DCE.git low_light_enhancement/third_party/Zero-DCE
git -C low_light_enhancement/third_party/Zero-DCE checkout e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd
git clone https://github.com/pvnieo/Low-light-Image-Enhancement.git low_light_enhancement/third_party/LIME-python
git -C low_light_enhancement/third_party/LIME-python checkout a5ce883268b97d1dac09b82cadc6668fb4db9bc2
.\.venv\Scripts\python.exe low_light_enhancement/scripts/check_environment.py
```

## Sources and scope

- Zero-DCE: https://github.com/Li-Chongyi/Zero-DCE at `e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd`. Authors' code; academic/noncommercial use under the upstream stated CC BY-NC 4.0 license.
- Checkpoint: `Zero-DCE_code/snapshots/Epoch99.pth`; SHA256 `a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612`.
- Modern compatibility check imports the original network unchanged, loads the state dictionary with `weights_only=True`, uses evaluation/inference mode, and checks CPU/GPU agreement. It preserves all eight curve iterations and the upstream curve sign convention.
- LIME Python: https://github.com/pvnieo/Low-light-Image-Enhancement at `a5ce883268b97d1dac09b82cadc6668fb4db9bc2`; independent MIT-licensed implementation, not the authors' official code.
- Authors' LIME project: https://sites.google.com/view/xjguo/lime . Its official demo is MATLAB-based; the linked Drive archive was inaccessible through the web tool.
- The Python LIME candidate solves a sparse illumination-refinement system and must be called with `dual=False` (its default is DUAL). Its Sobel/weight/boundary choices and uint8 output require a paper-level fidelity review before reporting it as the experimental baseline. No such fidelity claim is made by the environment check.

Environment checks use synthetic inputs. Completed real-image results are in `results/baselines/`, `results/ablations/`, and [results/collected_lowlight](results/collected_lowlight/README.md). Preserve the baseline metrics and frozen ablation configuration: the evaluation scripts use them.

## Collected-data evaluation

Run `.\.venv\Scripts\python.exe low_light_enhancement/scripts/evaluate_collected_pairs.py` from the repository root. The compatibility entry point `evaluate_collected.py` runs the same evaluator. This regenerates E0-E5 outputs and metrics in `results/collected_lowlight/` using the paired images in its `data/` folder.

## Detection-oriented enhancement

[Exporter usage](docs/DETECTION_ENHANCEMENT.md) documents the optional configurable enhancement API. The final [apartment/road comparison](../object_detection/results/collected_apartment_road/README.md) uses the collected E0/E2/E5 outputs, not the exporter's default 25% blend.
