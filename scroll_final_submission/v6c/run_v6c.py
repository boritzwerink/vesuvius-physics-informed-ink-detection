"""Frozen V6b refinement evaluated on official aligned validation regions."""
import os, sys, subprocess, json, shutil
from pathlib import Path
import numpy as np
import zarr, tifffile
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
ROOT=Path('/kaggle/working'); REPO=ROOT/'villa/ink-detection'; OUT=ROOT/'scroll_v6c_outputs'; OUT.mkdir(exist_ok=True)
os.chdir(REPO)
SOURCES={
 'pherc0139-w016': 'PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr',
 'pherc0814-46527': 'PHerc0814/segments/20260226000000-46527_2um_try2/surface-volumes/2.399um-0.22m-78keV-volume-20260309142202.zarr',
 'pherc1667-w029': 'PHerc1667/segments/20251212185248-w029_20251212185248662_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048.zarr'}
CHECKPOINT=ROOT/'models/hybrid_3d2d-seed42/step-075000.pth'
TRAIN=['w035','w039','w040','w041']
def run(cmd):
 print('Running:', ' '.join(map(str,cmd)),flush=True); subprocess.run(list(map(str,cmd)),check=True)
def local_features(image):
 image=image.astype(np.float32); f=[]
 for sigma in (2,5,10):
  mean=gaussian_filter(image,sigma); std=np.sqrt(np.maximum(gaussian_filter(image*image,sigma)-mean*mean,0)); f.extend([std,(image-mean)/(std+1e-4)])
 gy,gx=np.gradient(image); return f+[np.sqrt(gx*gx+gy*gy)]
def features(p,raw):
 control=[p]+[gaussian_filter(p,s) for s in (2,5,10)]+local_features(p)
 lo,hi=np.percentile(raw,[1,99]); raw=np.clip((raw-lo)/max(hi-lo,1e-6),0,1)
 physical=[raw.mean(0),raw.std(0),raw.max(0)-raw.min(0),np.abs(np.diff(raw,axis=0)).mean(0)]
 for a in raw: physical.extend(local_features(a))
 return control+physical

def main():
 assert CHECKPOINT.exists(), 'Reuse existing Kaggle session with checkpoint and V6b outputs.'
 cache=ROOT/'scroll_v6b_outputs'
 if not all((cache/f'{s}_features.npz').exists() for s in TRAIN):
  import zipfile
  with zipfile.ZipFile(ROOT/'scroll_v6b_outputs.zip') as archive:
   cache.mkdir(exist_ok=True)
   for s in TRAIN:
    name=f'{s}_features.npz'; (cache/name).write_bytes(archive.read(name))
 xs=[];ys=[]
 for s in TRAIN:
  with np.load(cache/f'{s}_features.npz') as d: xs.append(d['X']);ys.append(d['y'])
 X=np.concatenate(xs); y=np.concatenate(ys); assert X.shape[1]==50 and np.isfinite(X).all()
 models={}
 for name,n in [('control',11),('physical_hybrid',50)]:
  model=HistGradientBoostingClassifier(max_iter=200,max_leaf_nodes=31,learning_rate=.08,l2_regularization=1.,early_stopping=False,random_state=42)
  model.fit(X[:,:n],y); models[name]=(model,n)
 del X,y,xs,ys
 results={'training_segments':TRAIN,'scope':'Official online-validation regions; not unseen to checkpoint development. Frozen V6b features and hyperparameters.','checkpoint':str(CHECKPOINT),'segments':{}}
 for i,(name,source) in enumerate(SOURCES.items()):
  print('\nEvaluating',name,flush=True)
  labels_dir=ROOT/'aligned_validation_labels'/name
  run([REPO/'.venv/bin/hf','buckets','sync',f'hf://buckets/scrollprize/datasets/ink_9um/labels/aligned-scrollprizeorg-21slices/{name}',labels_dir])
  def plane(suffix):
   path=next(labels_dir.rglob(f'{name}_{suffix}.zarr')); arr=zarr.open(str(path),mode='r')['0']; assert arr.ndim==3 and arr.shape[0]==21,arr.shape
   a=arr[10]; assert np.isin(a,[0,1,255]).all(), (suffix,np.unique(a)); return a>0
  label=plane('inklabels'); sup=plane('supervision_mask'); val=plane('validation_mask'); assert label.shape==sup.shape==val.shape
  mask=val.copy(); eligible=np.flatnonzero(mask); assert len(eligible)>0,'Empty validation mask'
  print('Mask counts:',int(sup.sum()),int(val.sum()),len(eligible),flush=True)
  rng=np.random.default_rng(42+i); selected=rng.choice(eligible,min(len(eligible),150000),replace=False); yy,xx=np.unravel_index(selected,mask.shape); yt=label[yy,xx].astype(np.uint8); assert len(np.unique(yt))==2
  pooled=ROOT/f'{name}_pooled.zarr'; predpath=ROOT/f'{name}_official_v6c.tif'
  url='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/'+source
  if not pooled.exists():
   assert shutil.disk_usage(ROOT).free>2*1024**3,'Insufficient disk space'
   run([sys.executable,REPO/'scripts/prepare_9um_isotropic_input.py',url,pooled])
  volume=zarr.open(str(pooled),mode='r')['0']; assert volume.shape==(21,*label.shape),(volume.shape,label.shape)
  if not predpath.exists():
   run([sys.executable,'-m','koine_machines.inference.infer',pooled,CHECKPOINT,predpath,'--batch-size','2','--num-workers','0','--gpus','0','--amp-dtype','fp16','--overlap','.5','--blend-mode','hann','--no-compile'])
  p=tifffile.imread(predpath); assert p.dtype==np.uint8 and p.shape==label.shape,(p.shape,label.shape,p.dtype); p=p.astype(np.float32)/255
  H,W=label.shape; tile=256; halo=40; ids=(yy//tile)*((W+tile-1)//tile)+xx//tile; Xt=np.empty((len(yy),50),np.float32)
  for tid in np.unique(ids):
   ix=np.where(ids==tid)[0]; y0=yy[ix[0]]//tile*tile;x0=xx[ix[0]]//tile*tile
   a=max(0,y0-halo);b=min(H,y0+tile+halo);c=max(0,x0-halo);d=min(W,x0+tile+halo)
   raw=np.stack([np.asarray(volume[z,a:b,c:d],np.float32) for z in (2,6,10,14,18)])
   Xt[ix]=np.stack([f[yy[ix]-a,xx[ix]-c] for f in features(p[a:b,c:d],raw)],axis=1)
  assert np.isfinite(Xt).all()
  preds={'official':p[yy,xx]}
  for key,(model,n) in models.items(): preds[key]=model.predict_proba(Xt[:,:n])[:,1]
  metrics={k:{'AP':float(average_precision_score(yt,v)),'ROC_AUC':float(roc_auc_score(yt,v))} for k,v in preds.items()}
  results['segments'][name]={'samples':len(yt),'ink_fraction':float(yt.mean()),'supervised_pixels':int(sup.sum()),'validation_pixels':int(val.sum()),'intersection_pixels':len(eligible),'shape':list(label.shape),'metrics':metrics}
  np.savez_compressed(OUT/f'{name}_scores.npz',coords=np.column_stack([yy,xx]),labels=yt,**preds)
  (OUT/'results.json').write_text(json.dumps(results,indent=2)); print(json.dumps(results['segments'][name],indent=2),flush=True)
  # Retain official TIFF; release only generated pooled CT after successful evaluation.
  del volume,p,Xt,label,sup,val,mask,eligible
  shutil.rmtree(pooled)
  shutil.make_archive(str(ROOT/'scroll_v6c_outputs'),'zip',root_dir=OUT)
 print('Completed:',ROOT/'scroll_v6c_outputs.zip',flush=True)
if __name__=='__main__': main()
