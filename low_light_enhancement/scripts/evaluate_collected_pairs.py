"""Frozen E0-E5 comparison on all named low/reference pairs.
Scores are exploratory registered-reference agreement, not controlled restoration accuracy.
"""
from pathlib import Path
import sys,json,csv,time,hashlib,importlib.util
import numpy as np
import cv2,torch
from PIL import Image,ImageOps,ImageDraw,ImageFont
from scipy.sparse import coo_matrix,eye
from scipy.sparse.linalg import spsolve
from skimage.metrics import structural_similarity
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/collected_lowlight';DATA=OUT/'data'
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'third_party/LIME-python'))
from denoise import denoise,adaptive_blend
from detection_enhance import LowLightEnhancer
import exposure_enhancement as lime_up

def read(p,maximum=600):
    with Image.open(p) as im:
        im=ImageOps.exif_transpose(im).convert('RGB');native=im.size
        im.thumbnail((maximum,maximum),Image.Resampling.LANCZOS)
        return np.asarray(im,np.float32)/255,native

def save(x,p):
    p.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(np.rint(np.clip(x,0,1)*255).astype(np.uint8)).save(p)

def lime(x):
    t=x.max(axis=2).astype(np.float64);h,w=t.shape;n=h*w;k=lime_up.create_spacial_affinity_kernel(2)
    wx=lime_up.compute_smoothness_weights(t,1,k);wy=lime_up.compute_smoothness_weights(t,0,k)
    idx=np.arange(n).reshape(h,w);u=np.concatenate([idx[:,:-1].ravel(),idx[:-1,:].ravel()]);v=np.concatenate([idx[:,1:].ravel(),idx[1:,:].ravel()])
    weights=np.concatenate([wx[:,:-1].ravel(),wy[:-1,:].ravel()])
    lap=coo_matrix((np.concatenate([weights,weights,-weights,-weights]),(np.concatenate([u,v,u,v]),np.concatenate([u,v,v,u]))),shape=(n,n)).tocsr()
    a=eye(n,format='csr')+.15*lap;refined=spsolve(a,t.ravel()).reshape(h,w)
    assert np.linalg.norm(a@refined.ravel()-t.ravel())/max(np.linalg.norm(t),1e-12)<1e-6
    return np.clip(x/np.clip(refined,1e-3,1)[...,None]**.6,0,1).astype(np.float32)

def register(x,ref,output_shape=None):
    def features(z):
        g=cv2.cvtColor(np.rint(z*255).astype(np.uint8),cv2.COLOR_RGB2GRAY)
        return cv2.createCLAHE(2,(8,8)).apply(g)
    sift=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.01)
    kr,dr=sift.detectAndCompute(features(ref),None);kx,dx=sift.detectAndCompute(features(x),None)
    if dr is None or dx is None: raise ValueError('No reference features')
    matches=cv2.BFMatcher().knnMatch(dr,dx,k=2)
    good=[m for pair in matches if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance]
    if len(good)<12:raise ValueError('Insufficient reference matches')
    src=np.float32([kr[m.queryIdx].pt for m in good]);dst=np.float32([kx[m.trainIdx].pt for m in good])
    H,inliers=cv2.findHomography(src,dst,cv2.RANSAC,3,maxIters=10000,confidence=.999)
    if H is None:raise ValueError('Registration failed')
    inliers=inliers.ravel().astype(bool);errors=np.linalg.norm(cv2.perspectiveTransform(src[:,None],H)[:,0]-dst,axis=1)
    h,w=output_shape or x.shape[:2];H=np.diag([w/x.shape[1],h/x.shape[0],1.0])@H;aligned=cv2.warpPerspective(ref,H,(w,h),flags=cv2.INTER_LINEAR)
    valid=cv2.warpPerspective(np.ones(ref.shape[:2],np.uint8),H,(w,h),flags=cv2.INTER_NEAREST)
    # Exclude interpolation boundaries and SSIM's3px support from the fixed overlap.
    mask=cv2.erode(valid,np.ones((9,9),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    count=int(inliers.sum());coverage=float(mask.mean());error=float(np.median(errors[inliers]))
    if count<12 or coverage<.5 or error>2:raise ValueError(f'Unreliable registration: {count=}, {coverage=}, {error=}')
    return aligned,mask,dict(homography=H.tolist(),matches=len(good),inliers=count,overlap_fraction=coverage,median_inlier_error_px=error)

def metric(ref,y,mask):
    mse=float(np.mean((ref[mask].astype(np.float64)-y[mask])**2));psnr=-10*np.log10(mse) if mse else float('inf')
    _,ss=structural_similarity(ref,y,channel_axis=-1,data_range=1,win_size=7,gaussian_weights=False,use_sample_covariance=True,full=True)
    return dict(psnr_db=float(psnr),ssim=float(ss[mask].mean()))

def main():
    torch.manual_seed(253);cv2.setRNGSeed(253);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    names=sorted(p for p in DATA.glob('*.jpg') if not p.stem.endswith('_ref'))
    assert names and all((DATA/(p.stem+'_ref.jpg')).exists() for p in names)
    assert len(list(DATA.glob('*_ref.jpg')))==len(names),'Orphan references'
    cfg=json.loads((ROOT/'results/ablations/frozen_config.json').read_text());enhancer=LowLightEnhancer('cuda:0')
    def zero(x):
        with torch.inference_mode():
            t=torch.from_numpy(np.ascontiguousarray(x)).permute(2,0,1).unsqueeze(0).cuda()
            return np.clip(enhancer.net(t)[1].squeeze(0).permute(1,2,0).cpu().numpy(),0,1)
    def pipeline(x,m):
        if m=='E0':return x
        if m=='E1':return lime(x)
        if m=='E2':return zero(x)
        if m=='E3':return zero(denoise(x,cfg['h']))
        if m=='E4':return denoise(zero(x),cfg['h'])
        return zero(adaptive_blend(x,denoise(x,cfg['h']),cfg['tau'],cfg['blending'])[0])
    warm=np.random.default_rng(253).random((400,300,3),dtype=np.float32)*.2
    for m in ['E1','E2','E3','E4','E5']:pipeline(warm,m)
    rows=[];pairs=[]
    for path in names:
        rp=DATA/(path.stem+'_ref.jpg');x,native=read(path);xreg,_=read(path,1200);r,rnative=read(rp,1200)
        try:
            ref,mask,reg=register(xreg,r,x.shape[:2]);reg['scored']=True
            save(ref,OUT/'reference_aligned'/(path.stem+'.png'));save(mask.astype(np.float32),OUT/'masks'/(path.stem+'.png'))
        except ValueError as exc:
            ref=None;mask=None;reg=dict(scored=False,reason=str(exc))
        save(r,OUT/'reference_original'/(path.stem+'.png'))
        pairs.append(dict(image=path.name,reference=rp.name,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),reference_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),native_size=native,reference_native_size=rnative,evaluation_size=[x.shape[1],x.shape[0]],registration=reg))
        print('REGISTRATION',path.stem,json.dumps(reg),flush=True)
        for m in ['E0','E1','E2','E3','E4','E5']:
            times=[]
            for _ in range(1 if m=='E0' else 3):
                torch.cuda.synchronize();start=time.perf_counter();y=pipeline(x,m);torch.cuda.synchronize()
                if m!='E0':times.append((time.perf_counter()-start)*1000)
            assert y.shape==x.shape and np.isfinite(y).all() and y.min()>=0 and y.max()<=1
            row=dict(image=path.name,method=m,**(metric(ref,y,mask) if ref is not None else dict(psnr_db=None,ssim=None)),runtime_ms=float(np.mean(times)) if times else None,timing_samples_ms=times)
            rows.append(row);save(y,OUT/m/(path.stem+'.png'));print(json.dumps(row),flush=True)
            (OUT/'per_image.json').write_text(json.dumps(rows,indent=2))
        (OUT/'pairs.json').write_text(json.dumps(pairs,indent=2))
    summary=[]
    for m in ['E0','E1','E2','E3','E4','E5']:
        group=[r for r in rows if r['method']==m];s=dict(method=m,n_processed=len(group),n_scored=sum(r['ssim'] is not None for r in group))
        for key in ['psnr_db','ssim','runtime_ms']:
            vals=[r[key] for r in group if r[key] is not None]
            s[key+'_mean']=float(np.mean(vals)) if vals else None;s[key+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
        summary.append(s)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    for name,data in [('per_image.csv',[{k:v for k,v in r.items() if k!='timing_samples_ms'} for r in rows]),('summary.csv',summary)]:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    selected=sorted([r for r in rows if r['method']=='E5' and r['ssim'] is not None],key=lambda r:(r['ssim'],r['psnr_db']),reverse=True)[:2]
    (OUT/'selected_examples.json').write_text(json.dumps(dict(rule='Top2 E5 SSIM against registered reference; PSNR tie-break. Illustrative selection only; summary scores include every successfully registered pair; all6 processed, no method-specific exclusions.',examples=selected),indent=2))
    (OUT/'protocol.json').write_text(json.dumps(dict(pair_count=len(names),resolution='EXIF oriented; inputs downsampled preserving aspect ratio to longest edge600px; registration inputs/refs to1200px for feature registration. Same evaluation grid for every method.',registration='SIFT on CLAHE grayscale, Lowe0.75, homography RANSAC3px. One raw-input-derived reference-to-input mapping shared by every method. RGB refs unchanged photometrically. Fixed overlap mask eroded4px. All scene content in overlap retained including moving/absent objects. No enhancement-dependent alignment or brightness matching.',quality='Exploratory registered-reference agreement. Viewpoint, parallax, day/night lighting and changed scene content limit interpretation. Not directly comparable with controlled LOL scores.',metrics='RGB float32 before save; PSNR from RGB MSE on mask; SSIM uniform7x7 sample covariance/data_range1, mean full SSIM map over fixed eroded mask. Sample SD across images. No best-example filtering of summary.',frozen_config={k:cfg[k] for k in ['h','tau','blending']},methods={'E0':'Original','E1':'Same independent LIME implementation as prior baseline, symmetric sparse Laplacian alpha.15 gamma.6 sigma2','E2':'Unchanged pretrained Zero-DCE','E3':'Uniform NLM then Zero-DCE','E4':'Zero-DCE then NLM','E5':'Adaptive NLM then Zero-DCE'},checkpoint_sha256=hashlib.sha256(enhancer.checkpoint.read_bytes()).hexdigest(),runtime='Mean3 synchronized repeats after warmup; includes CPU-GPU transfers; excludes alignment, I/O, metrics, model init. CUDA Zero-DCE and CPU NLM/LIME. Different image sizes/background load from LOL.',gpu=torch.cuda.get_device_name(0)),indent=2))
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    methods=['E0','E1','E2','E3','E4','E5','reference_aligned'];canvas=Image.new('RGB',(7*210,len(names)*300),'white');draw=ImageDraw.Draw(canvas)
    for i,p in enumerate(names):
        for j,m in enumerate(methods):
            q=OUT/m/(p.stem+'.png')
            if not q.exists():q=OUT/'reference_original'/(p.stem+'.png')
            with Image.open(q) as im:
                im.thumbnail((204,260));canvas.paste(im,(j*210+(210-im.width)//2,i*300+32))
            draw.text((j*210+3,i*300+6),p.stem+' '+('Ref' if m=='reference_aligned' else m),font=font,fill='black')
    canvas.save(OUT/'comparison_all.jpg',quality=95)
    print('COMPLETE',json.dumps(summary),flush=True)
if __name__=='__main__':main()


