# LOL-v1 download and verification

Downloaded on November 12, 2026 from the public Hugging Face mirror because the authors' Google Drive link returned a download-quota error.

- Authors and official download link: https://daooshee.github.io/BMVC2018website/
- Mirror: https://huggingface.co/datasets/geekyrakshit/LoL-Dataset/blob/main/lol_dataset.zip
- SHA256: `419fddc48958cd0f5599939ee0248852a37ceb8bb738c9b9525e95b25a89de9a`
- This hash verifies the mirror download, not independent equivalence to an official archive.

## Run from VS Code PowerShell

```powershell
Set-Location 'C:\Users\nickj\Documents\GitHub\Nighttime-Object-Detection'
.\.venv\Scripts\python.exe low_light_enhancement/scripts/check_environment.py
.\.venv\Scripts\python.exe low_light_enhancement/scripts/verify_lol.py
Invoke-Item low_light_enhancement/results/dataset_verification/test_pairs_contact_sheet.png
```

Activation is optional when using the explicit virtual-environment interpreter above. Both scripts must exit successfully. The dataset check should print `PASS: 1000 images; 485 training pairs and 15 test pairs.`

The verifier checks all PNG files by fully decoding them, confirms RGB mode and 600x400 dimensions, matching low/high filenames and dimensions, split counts, and absence of exact file duplicates across splits. It writes per-file hashes to `manifest.csv` and a summary to `verification.json` under `low_light_enhancement/results/dataset_verification`.

The contact sheet shows all 15 test pairs, with low-light input on the left and normal-light reference on the right. Check corresponding objects and framing. This supports visual pairing checks; it does not prove pixel-perfect geometric registration. Only preview thumbnails are resized; dataset files are unchanged. Do not tune model parameters using test references.

## Dataset layout

```text
low_light_enhancement/data/
  downloads/LOLdataset.zip
  LOL/
    provenance.json
    train/low/    (485 PNGs; original our485/low)
    train/high/   (485 PNGs; original our485/high)
    test/low/     (15 PNGs; original eval15/low)
    test/high/    (15 PNGs; original eval15/high)
```

## Re-download if necessary

The dataset is already downloaded and extracted; these commands are only for recreating it. They require network access. The preparation script validates the archive SHA256, checks member paths, maps folder names, and refuses to overwrite different image bytes.

```powershell
New-Item -ItemType Directory -Force low_light_enhancement/data/downloads
curl.exe -L --fail --retry 2 --output low_light_enhancement/data/downloads/LOLdataset.zip https://huggingface.co/datasets/geekyrakshit/LoL-Dataset/resolve/main/lol_dataset.zip
.\.venv\Scripts\python.exe low_light_enhancement/scripts/prepare_lol.py
.\.venv\Scripts\python.exe low_light_enhancement/scripts/verify_lol.py
```

Dataset and generated results are ignored by Git. Downloaded source data is outside `.venv` so rebuilding the environment does not require downloading it again. No enhancement experiments or parameter tuning are performed by these scripts.
