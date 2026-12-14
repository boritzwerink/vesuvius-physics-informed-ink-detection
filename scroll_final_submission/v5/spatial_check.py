"""Descriptive AP sensitivity to spatial block resampling, not independent-scroll inference."""
import io,zipfile,json,sys
import numpy as np
from sklearn.metrics import average_precision_score
z=zipfile.ZipFile(sys.argv[1]); rng=np.random.default_rng(2026); out={}
for k in '123':
    def get(m,s):
        with np.load(io.BytesIO(z.read(f'fold_{k}_{m}_{s}_scores.npz'))) as f:return {x:f[x] for x in f.files}
    a=get('raw_cnn',42); y=a['y']; raw=(a['p']+get('raw_cnn',43)['p'])/2; hy=(get('hybrid',42)['p']+get('hybrid',43)['p'])/2
    for size in (128,256):
        xy=np.stack([a['r']//size,a['c']//size],axis=1); _,inv=np.unique(xy,axis=0,return_inverse=True); groups=[np.flatnonzero(inv==i) for i in range(inv.max()+1)]; dif=[]
        for _ in range(150):
            idx=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))]); dif.append(average_precision_score(y[idx],hy[idx])-average_precision_score(y[idx],raw[idx]))
        out[f'{k}_{size}']={'blocks':len(groups),'AP_difference_percentiles':np.percentile(dif,[2.5,50,97.5]).tolist(),'positive_resamples':int(np.sum(np.array(dif)>0)),'resamples':len(dif)}
print(json.dumps(out,indent=2));open(sys.argv[2],'w').write(json.dumps(out,indent=2))
