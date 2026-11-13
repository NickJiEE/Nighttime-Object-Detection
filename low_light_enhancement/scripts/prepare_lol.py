"""Extract verified mirror archive into train/test folders without overwriting data."""
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
archive = ROOT/'data/downloads/LOLdataset.zip'
expected = '419fddc48958cd0f5599939ee0248852a37ceb8bb738c9b9525e95b25a89de9a'
actual = hashlib.sha256(archive.read_bytes()).hexdigest()
if actual != expected:
    raise SystemExit(f'Archive SHA256 mismatch: {actual}')
destination = ROOT/'data/LOL'
count = 0
with ZipFile(archive) as bundle:
    for info in bundle.infolist():
        parts = PurePosixPath(info.filename).parts
        if info.is_dir() or not info.filename.endswith('.png'):
            continue
        if len(parts) != 4 or parts[0] != 'lol_dataset' or parts[1] not in ('our485', 'eval15') or parts[2] not in ('low', 'high') or '..' in parts:
            raise ValueError(f'Unexpected image member: {info.filename}')
        split = {'our485': 'train', 'eval15': 'test'}[parts[1]]
        target = destination/split/parts[2]/parts[3]
        data = bundle.read(info)  # validates ZIP CRC
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError(f'Refusing to overwrite different image: {target}')
        else:
            target.write_bytes(data)
        count += 1
if count != 1000:
    raise ValueError(f'Expected 1000 images in archive, found {count}')
provenance = {
    'dataset': 'LOL-v1',
    'authors_project': 'https://daooshee.github.io/BMVC2018website/',
    'official_drive_id': '157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB',
    'official_download_status': 'Download quota exceeded on 2026-11-12',
    'download_source': 'https://huggingface.co/datasets/geekyrakshit/LoL-Dataset/resolve/main/lol_dataset.zip',
    'archive_sha256': actual, 'archive_bytes': archive.stat().st_size,
    'mapping': {'lol_dataset/our485': 'train', 'lol_dataset/eval15': 'test'},
    'transformations': 'Folder mapping only; image bytes unchanged',
    'caveat': 'Mirror archive hash verified against mirror metadata, not against an independently obtained official archive.'
}
(destination/'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
print(f'Prepared {count} images in {destination}')
