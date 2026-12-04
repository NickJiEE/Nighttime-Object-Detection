"""Export conservative Zero-DCE enhancements for the fixed object detector."""
from pathlib import Path
import argparse, json, sys, hashlib
import numpy as np
from PIL import Image
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from detection_enhance import LowLightEnhancer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--strength',type=float,default=.25)
    parser.add_argument('--denoise-strength',type=float,default=0.)
    parser.add_argument('--device',default='cpu',help='cpu or cuda:0')
    args=parser.parse_args()
    files=sorted(p for p in args.input.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'})
    if not files or len({p.stem for p in files})!=len(files):
        parser.error('Input must contain images with unique stems')
    if args.output.exists(): parser.error('Output must be a new folder')
    if not 0<=args.strength<=1 or not np.isfinite(args.denoise_strength) or args.denoise_strength<0: parser.error('Invalid strengths')
    enhancer=LowLightEnhancer(args.device)
    torch.manual_seed(253);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    args.output.mkdir(parents=True)
    records=[]
    for path in files:
        with Image.open(path) as im:
            if im.getexif().get(274,1)!=1: raise ValueError(f'Normalize EXIF orientation first: {path}')
            rgb=im.convert('RGB');x=np.asarray(rgb,dtype=np.float32)/255
        y=enhancer.enhance(x,strength=args.strength,denoise_strength=args.denoise_strength)
        # Paired PNG arms make filenames match and avoid extra JPEG artifacts.
        for name,array in [('raw',x),('enhanced',y)]:
            folder=args.output/name;folder.mkdir(exist_ok=True)
            Image.fromarray(np.rint(array*255).astype(np.uint8)).save(folder/(path.stem+'.png'))
        records.append({'source':str(path.resolve()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'size':rgb.size})
    (args.output/'enhancement.json').write_text(json.dumps({'strength':args.strength,'denoise_strength':args.denoise_strength,'steps':8,'checkpoint_sha256':hashlib.sha256(enhancer.checkpoint.read_bytes()).hexdigest(),'inputs':records},indent=2))
    print(f'Wrote {len(files)} raw/enhanced PNG pairs to {args.output}')

if __name__=='__main__': main()
