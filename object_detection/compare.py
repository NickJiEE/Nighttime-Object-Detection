"""Compare fixed YOLO predictions on matching restoration output folders."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def images_in(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTENSIONS)
    if not files:
        raise ValueError(f'No images in {folder}')
    if len({p.stem for p in files}) != len(files):
        raise ValueError(f'Duplicate image stems in {folder}')
    return {p.name: p for p in files}


def read_labels(path, classes):
    if not path.is_file():
        raise ValueError(f'Missing annotation: {path}. Use an empty file for verified negatives.')
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        if len(values) != 5 or not all(math.isfinite(v) for v in values):
            raise ValueError(f'Invalid label: {path}: {line}')
        cls, x, y, w, h = values
        if cls != int(cls) or int(cls) not in classes:
            raise ValueError(f'Use selected COCO class IDs {classes}, not remapped IDs: {path}')
        if not (0 < w <= 1 and 0 < h <= 1 and x-w/2 >= -1e-6 and y-h/2 >= -1e-6 and x+w/2 <= 1+1e-6 and y+h/2 <= 1+1e-6):
            raise ValueError(f'Box outside image or empty: {path}: {line}')
        rows.append((int(cls), [x-w/2, y-h/2, x+w/2, y+h/2]))
    return rows


def iou(a, b):
    overlap = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def match_counts(predictions, targets, threshold=0.5):
    """Confidence-ordered, class-aware one-to-one matching at a fixed box IoU."""
    matched = set()
    for pred in sorted(predictions, key=lambda p: p['confidence'], reverse=True):
        candidates = [(iou(pred['xyxyn'], box), j) for j, (cls, box) in enumerate(targets)
                      if j not in matched and cls == pred['class_id']]
        if candidates:
            score, j = max(candidates)
            if score >= threshold:
                matched.add(j)
    tp = len(matched)
    return tp, len(predictions)-tp, len(targets)-tp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', action='append', required=True, metavar='NAME=FOLDER')
    parser.add_argument('--labels', type=Path, help='Shared YOLO labels with original COCO IDs; enables evaluation')
    parser.add_argument('--classes', type=int, nargs='+', default=[0, 1, 2, 3, 5, 7], help='COCO road users: person, bicycle, car, motorcycle, bus, truck')
    parser.add_argument('--model', default='yolo11s.pt')
    parser.add_argument('--device', default='cpu', help='cpu or CUDA device number, e.g. 0')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.25, help='Fixed threshold for overlays and precision/recall')
    parser.add_argument('--nms-iou', type=float, default=0.7)
    parser.add_argument('--output', type=Path, required=True, help='New output folder; existing folders are rejected')
    args = parser.parse_args()
    if not 0.001 <= args.conf <= 1 or not 0 < args.nms_iou <= 1 or args.imgsz <= 0:
        parser.error('Invalid confidence, NMS IoU, or image size')
    variants = {}
    for item in args.variant:
        name, sep, folder = item.partition('=')
        if not sep or not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name) or name in variants:
            parser.error('Each variant must have a unique simple NAME=FOLDER')
        variants[name] = images_in(folder)
    first = next(iter(variants.values()))
    from PIL import Image
    sizes = {}
    for name, files in variants.items():
        if files.keys() != first.keys():
            raise ValueError(f'{name}: image filenames differ; comparisons require identical scene sets')
        for filename, path in files.items():
            with Image.open(path) as im:
                if im.getexif().get(274, 1) != 1:
                    raise ValueError(f'Normalize EXIF orientation before labeling: {path}')
                if filename in sizes and sizes[filename] != im.size:
                    raise ValueError(f'{path}: size differs; shared boxes require unchanged geometry')
                sizes[filename] = im.size
    labels = None
    if args.labels:
        labels = {n: read_labels(args.labels / (p.stem+'.txt'), args.classes) for n, p in first.items()}
        absent = set(args.classes) - {c for boxes in labels.values() for c, _ in boxes}
        if len(absent) == len(set(args.classes)):
            raise ValueError('At least one annotated target is needed for AP evaluation')
        if absent:
            print(f'No ground truth for class IDs {sorted(absent)}: their AP is undefined, not zero.')
    if args.output.exists():
        raise ValueError(f'Output already exists: {args.output}; choose a new run name')
    from ultralytics import YOLO, __version__
    import torch
    import yaml
    model = YOLO(args.model)
    if model.task != 'detect' or any(c not in model.names for c in args.classes):
        raise ValueError('Use a detection model and valid class IDs')
    args.output.mkdir(parents=True)
    checkpoint = Path(model.ckpt_path)
    manifest = {**vars(args), 'output': str(args.output.resolve()), 'labels': str(args.labels.resolve()) if args.labels else None,
                'ultralytics': __version__, 'torch': torch.__version__,
                'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                'class_names': {c: model.names[c] for c in args.classes},
                'files': {v: {n: {'path': str(p.resolve()), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for n,p in files.items()} for v,files in variants.items()},
                'label_sha256': {n: hashlib.sha256((args.labels/(p.stem+'.txt')).read_bytes()).hexdigest() for n,p in first.items()} if labels is not None else None,
                'metrics_note': 'Fixed P/R uses confidence threshold and class-aware greedy IoU >= 0.5. AP uses Ultralytics val at confidence floor 0.001. Detector timings exclude restoration, disk I/O and model load.'}
    (args.output/'run.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    summary = []
    for variant, files in variants.items():
        out = args.output/variant
        out.mkdir()
        records = []
        totals = [0, 0, 0]
        # Warm up once before collecting timings; same square preprocessing as val.
        common = dict(imgsz=args.imgsz, device=args.device, classes=args.classes,
                      iou=args.nms_iou, quantize=None, max_det=300, rect=False, verbose=False)
        model.predict(str(next(iter(files.values()))), conf=args.conf, **common)
        for filename, path in files.items():
            result = model.predict(str(path), conf=args.conf, **common)[0]
            predictions = [{'class_id': int(c), 'confidence': float(s), 'xyxyn': box}
                           for c,s,box in zip(result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist(), result.boxes.xyxyn.cpu().tolist())]
            result.save(filename=str(out/(path.stem+'.jpg')))
            record = {'image': filename, 'predictions': predictions, 'speed_ms': result.speed}
            if labels is not None:
                counts = match_counts(predictions, labels[filename])
                totals = [a+b for a,b in zip(totals, counts)]
                record.update(zip(['tp','fp','fn'], counts))
            records.append(record)
        (out/'predictions.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
        row = {'variant': variant, 'images': len(files), 'detections': sum(len(r['predictions']) for r in records),
               'detector_pipeline_ms_mean': sum(sum(r['speed_ms'].values()) for r in records)/len(records)}
        if labels is not None:
            tp, fp, fn = totals
            row.update(tp=tp, fp=fp, fn=fn, precision_at_conf=tp/(tp+fp) if tp+fp else 0., recall_at_conf=tp/(tp+fn))
            # A separate dataset per variant prevents label-cache or image-list leakage.
            with tempfile.TemporaryDirectory(prefix='detection_eval_') as tmp:
                root = Path(tmp)
                (root/'images/val').mkdir(parents=True)
                (root/'labels/val').mkdir(parents=True)
                for filename,path in files.items():
                    shutil.copy2(path, root/'images/val'/filename)
                    shutil.copy2(args.labels/(path.stem+'.txt'), root/'labels/val'/(path.stem+'.txt'))
                data = root/'data.yaml'
                data.write_text(yaml.safe_dump({'path': root.as_posix(), 'train': 'images/val', 'val': 'images/val', 'names': model.names}), encoding='utf-8')
                metrics = model.val(data=str(data), split='val', conf=0.001, batch=1, workers=0,
                                    plots=False, save_json=False, project=str(out.resolve()), name='validation',
                                    exist_ok=False, **common)
                row.update(map50=float(metrics.box.map50), map50_95=float(metrics.box.map))
                ap_index = {int(c): i for i,c in enumerate(metrics.box.ap_class_index)}
                per_class = []
                for c in args.classes:
                    support = sum(cls == c for boxes in labels.values() for cls, _ in boxes)
                    counts = [match_counts([p for p in r['predictions'] if p['class_id'] == c], [t for t in labels[r['image']] if t[0] == c]) for r in records]
                    ctp, cfp, cfn = [sum(t[i] for t in counts) for i in range(3)]
                    index = ap_index.get(c)
                    per_class.append({'class_id': c, 'name': model.names[c], 'ground_truth_objects': support,
                                      'tp': ctp, 'fp': cfp, 'fn': cfn,
                                      'precision_at_conf': ctp/(ctp+cfp) if ctp+cfp else 0.,
                                      'recall_at_conf': ctp/support if support else None,
                                      'ap50': float(metrics.box.ap50[index]) if index is not None else None,
                                      'ap50_95': float(metrics.box.ap[index]) if index is not None else None})
                row['map_class_ids'] = ','.join(str(c) for c in args.classes if c not in absent)
                (out/'per_class_ap.json').write_text(json.dumps(per_class, indent=2), encoding='utf-8')
        summary.append(row)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (args.output/'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
