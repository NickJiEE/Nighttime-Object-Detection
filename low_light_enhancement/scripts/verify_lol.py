"""Validate LOL-v1 without modifying images or selecting model parameters."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(root, output):
    rows, errors, splits, seen = [], [], {}, {}
    for split, expected in [('train', 485), ('test', 15)]:
        folders = {level: root / split / level for level in ('low', 'high')}
        for folder in folders.values():
            if not folder.is_dir():
                raise ValueError(f'Missing dataset folder: {folder}')
        files = {level: {p.name: p for p in folder.glob('*.png')} for level, folder in folders.items()}
        low_names, high_names = set(files['low']), set(files['high'])
        if low_names != high_names:
            errors.append(f'{split}: unmatched filenames: {sorted(low_names ^ high_names)}')
        if len(low_names) != expected or len(high_names) != expected:
            errors.append(f'{split}: expected {expected} pairs, got {len(low_names)} low / {len(high_names)} high')
        splits[split] = {'low_images': len(low_names), 'high_images': len(high_names), 'pairs': len(low_names & high_names)}
        for name in sorted(low_names & high_names):
            pair = {}
            for level in ('low', 'high'):
                path = files[level][name]
                try:
                    with Image.open(path) as im:
                        im.load()
                        if im.mode != 'RGB' or im.size != (600, 400):
                            errors.append(f'{split}/{level}/{name}: unexpected mode/size {im.mode}/{im.size}')
                        array = np.asarray(im)
                        pair[level] = im.size
                        sha = digest(path)
                        if sha in seen and seen[sha][0] != split:
                            errors.append(f'Exact file duplicate across splits: {path} and {seen[sha][1]}')
                        seen[sha] = (split, str(path))
                        rows.append({'split': split, 'filename': name, 'kind': level,
                                     'relative_path': path.relative_to(root).as_posix(),
                                     'width': im.width, 'height': im.height, 'mode': im.mode,
                                     'dtype': str(array.dtype), 'minimum': int(array.min()),
                                     'maximum': int(array.max()), 'sha256': sha})
                except (OSError, ValueError) as exc:
                    errors.append(f'{path}: {exc}')
            if pair.get('low') != pair.get('high'):
                errors.append(f'{split}/{name}: mismatched pair dimensions')
        print(f'{split}: {splits[split]}', flush=True)
    if set(p.name for p in (root/'train/low').glob('*.png')) & set(p.name for p in (root/'test/low').glob('*.png')):
        errors.append('Filename overlap between training and test splits')
    output.mkdir(parents=True, exist_ok=True)
    if rows:
        with (output/'manifest.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = {'status': 'FAIL' if errors else 'PASS', 'splits': splits, 'images_checked': len(rows),
              'errors': errors, 'checks': ['split counts', 'paired filenames', 'full image decoding',
              'RGB mode', '600x400 dimensions', 'paired dimensions', 'cross-split exact-file duplicates', 'filename split overlap'],
              'limitation': 'Matching names and dimensions do not prove pixel-perfect registration. Inspect the contact sheet; no alignment or resizing is applied to dataset files.'}
    (output/'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if errors:
        raise ValueError('\n'.join(errors))
    names = sorted(p.name for p in (root/'test/low').glob('*.png'))
    # Thumbnail resizing applies only to this preview, never to dataset images.
    sheet = Image.new('RGB', (960, 5 * 255), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, name in enumerate(names):
        x, y = (i % 3)*320, (i // 3)*255
        draw.text((x+4, y+4), f'{name}: low | reference', fill='black')
        for j, level in enumerate(('low', 'high')):
            with Image.open(root/'test'/level/name) as im:
                thumb = ImageOps.contain(im, (156, 208))
                sheet.paste(thumb, (x+j*160, y+25))
    sheet.save(output/'test_pairs_contact_sheet.png')
    print(f'PASS: {len(rows)} images; 485 training pairs and 15 test pairs.')
    print(f'Reports and contact sheet: {output}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'data/LOL')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results/dataset_verification')
    args = parser.parse_args()
    try:
        verify(args.data_root.resolve(), args.output_dir.resolve())
    except (ValueError, OSError) as exc:
        parser.exit(1, f'FAIL: {exc}\n')
