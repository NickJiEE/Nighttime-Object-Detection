"""Development selection followed by frozen E3-E5 evaluation."""
from pathlib import Path
import sys, json, csv, time, importlib.util, hashlib
import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from denoise import denoise, adaptive_blend
OUT=ROOT/'results/ablations'; OUT.mkdir(parents=True,exist_ok=True)
def save(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
def read(path):
    with Image.open(path) as im:
        assert im.mode=='RGB' and im.size==(600,400)
        return np.asarray(im,dtype=np.float32)/255
spec=importlib.util.spec_from_file_location('official',ROOT/'third_party/Zero-DCE/Zero-DCE_code/model.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
checkpoint=ROOT/'third_party/Zero-DCE/Zero-DCE_code/snapshots/Epoch99.pth'
torch.manual_seed(253); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
net=mod.enhance_net_nopool().cuda().eval(); net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
def zero(im):
    with torch.inference_mode():
        x=torch.from_numpy(np.ascontiguousarray(im)).permute(2,0,1).unsqueeze(0).cuda()
        return net(x)[1].squeeze(0).permute(1,2,0).cpu().numpy()
def metrics(gt,y):
    assert y.shape==gt.shape and np.isfinite(y).all() and y.min()>=0 and y.max()<=1
    return dict(psnr_db=float(peak_signal_noise_ratio(gt,y,data_range=1)),ssim=float(structural_similarity(gt,y,channel_axis=-1,data_range=1,win_size=7,gaussian_weights=False,use_sample_covariance=True)))
# Meaningful blending boundary checks before any experiments.
x=np.full((8,9,3),0.1,dtype=np.float32); d=np.full_like(x,0.05)
assert np.array_equal(adaptive_blend(x,d,0.3,0)[0],x)
assert np.allclose(adaptive_blend(x,d,0.2,1)[0],0.075)
assert np.array_equal(adaptive_blend(x,d,0.05,1)[0],x)
assert np.array_equal(adaptive_blend(np.zeros_like(x),d,0.2,1)[0],d)
train=sorted((ROOT/'data/LOL/train/low').glob('*.png'))
chosen=sorted(np.random.default_rng(253).choice(len(train),10,replace=False))
dev=[train[i] for i in chosen]
plan={'seed':253,'development_images':[p.name for p in dev],'strengths':[1.,3.,5.],'tau':[.2,.3,.4,.5],'blending':[.25,.5,.75,1.], 'selection':'maximize mean development SSIM; break ties by PSNR. First select common h using E3, then select tau/blending for E5. E4 uses same h without separate tuning.', 'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
save('development_plan.json',plan); print('DEV PLAN',json.dumps(plan),flush=True)
strength_rows=[]
for path in dev:
    im=read(path); gt=read(ROOT/'data/LOL/train/high'/path.name)
    for h in plan['strengths']:
        strength_rows.append({'image':path.name,'h':h,**metrics(gt,zero(denoise(im,h)))})
    print('strength sweep',path.name,flush=True)
save('development_strengths.json',strength_rows)
def rank(rows,keys):
    groups={}
    for row in rows: groups.setdefault(tuple(row[k] for k in keys),[]).append(row)
    return sorted([dict(zip(keys,k),mean_ssim=float(np.mean([r['ssim'] for r in v])),mean_psnr=float(np.mean([r['psnr_db'] for r in v]))) for k,v in groups.items()],key=lambda r:(r['mean_ssim'],r['mean_psnr']),reverse=True)
h=rank(strength_rows,['h'])[0]['h']; adaptive_rows=[]
for path in dev:
    im=read(path); gt=read(ROOT/'data/LOL/train/high'/path.name); candidate=denoise(im,h)
    for tau in plan['tau']:
        for blending in plan['blending']:
            y=zero(adaptive_blend(im,candidate,tau,blending)[0])
            adaptive_rows.append({'image':path.name,'tau':tau,'blending':blending,**metrics(gt,y)})
    print('adaptive sweep',path.name,flush=True)
save('development_adaptive.json',adaptive_rows)
ranked=rank(adaptive_rows,['tau','blending']); best=ranked[0]; tau=best['tau']; blending=best['blending']
config={'h':h,'hColor':h,'tau':tau,'blending':blending,'NLM_template':7,'NLM_search':21,'strength_ranking':rank(strength_rows,['h']),'adaptive_ranking':ranked,'timing':'3 repeats; CPU NLM, CUDA Zero-DCE; synchronization and transfers included; I/O, metrics and model init excluded','quality':'RGB float32 before save; E4 necessarily quantizes enhanced input for OpenCV NLM; no resizing or reference correction'}
save('frozen_config.json',config); print('FROZEN',h,tau,blending,flush=True)
# Test references are first read only after the above selection and file write.
def pipeline(im,method):
    if method=='E2': return zero(im)
    if method=='E3': return zero(denoise(im,h))
    if method=='E4': return denoise(zero(im),h)
    return zero(adaptive_blend(im,denoise(im,h),tau,blending)[0])
warm=read(dev[0])
for m in ['E2','E3','E4','E5']: pipeline(warm,m)
rows=[]; prior=json.loads((ROOT/'results/baselines/per_image.json').read_text())
for path in sorted((ROOT/'data/LOL/test/low').glob('*.png')):
    im=read(path); gt=read(ROOT/'data/LOL/test/high'/path.name)
    for method in ['E2','E3','E4','E5']:
        times=[]
        for _ in range(3):
            torch.cuda.synchronize(); t=time.perf_counter(); y=pipeline(im,method); torch.cuda.synchronize(); times.append((time.perf_counter()-t)*1000)
        metric=metrics(gt,y)
        if method=='E2':
            old=next(r for r in prior if r['image']==path.name and r['method']=='E2')
            assert abs(old['psnr_db']-metric['psnr_db'])<1e-5 and abs(old['ssim']-metric['ssim'])<1e-6
        row={'image':path.name,'method':method,**metric,'runtime_ms':float(np.mean(times)),'timing_samples_ms':times}; rows.append(row)
        (OUT/method).mkdir(exist_ok=True); Image.fromarray(np.rint(y*255).astype(np.uint8)).save(OUT/method/path.name)
    save('per_image.json',rows); print('TEST',path.name,json.dumps(rows[-3:]),flush=True)
summary=[]
for method in ['E2','E3','E4','E5']:
    group=[r for r in rows if r['method']==method]; s={'method':method,'n':len(group)}
    for k in ['psnr_db','ssim','runtime_ms']:
        s[k+'_mean']=float(np.mean([r[k] for r in group])); s[k+'_sd']=float(np.std([r[k] for r in group],ddof=1))
    summary.append(s)
save('summary.json',summary); print('SUMMARY',json.dumps(summary),flush=True)
with (OUT/'per_image.csv').open('w',newline='') as f:
    keys=[k for k in rows[0] if k!='timing_samples_ms']; wr=csv.DictWriter(f,fieldnames=keys); wr.writeheader(); wr.writerows({k:r[k] for k in keys} for r in rows)
names=sorted((ROOT/'data/LOL/test/low').glob('*.png')); sheet=Image.new('RGB',(1500,150*15),'white'); draw=ImageDraw.Draw(sheet)
for i,path in enumerate(names):
    for j,m in enumerate(['E2','E3','E4','E5','GT']):
        q=ROOT/'data/LOL/test/high'/path.name if m=='GT' else OUT/m/path.name
        with Image.open(q) as im: sheet.paste(im.resize((210,140)),(j*300,i*150+10))
        draw.text((j*300+212,i*150+10),f'{path.stem} {m}',fill='black')
sheet.save(OUT/'comparison_all.png')
