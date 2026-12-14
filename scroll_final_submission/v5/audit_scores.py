"""Recalculate V5 metrics from archived scores; no training or labels outside archive."""
import argparse, io, json, zipfile
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

def audit(path):
    z=zipfile.ZipFile(path); reported=json.loads(z.read('results_v5.json')); rows=[]
    for k in ('1','2','3'):
        a={}
        for model in ('raw_cnn','hybrid'):
            for sd in (42,43):
                with np.load(io.BytesIO(z.read(f'fold_{k}_{model}_{sd}_scores.npz')),allow_pickle=False) as f: a[model,sd]={key:f[key] for key in ('r','c','y','p')}
        ref=a['raw_cnn',42]; y=ref['y']; assert len(y)==50000
        for x in a.values():
            for key in ('r','c','y'): np.testing.assert_array_equal(x[key],ref[key])
            assert np.isfinite(x['p']).all() and ((x['p']>=0)&(x['p']<=1)).all()
        assert len(np.unique(np.stack([ref['r'],ref['c']],axis=1),axis=0))==len(y)
        p={m:np.mean([a[m,s]['p'] for s in (42,43)],axis=0) for m in ('raw_cnn','hybrid')}; p['ensemble']=(p['raw_cnn']+p['hybrid'])/2
        for (m,s),x in a.items(): p[f'{m}_{s}']=x['p']
        metrics={m:{'AP':float(average_precision_score(y,v)), 'ROC_AUC':float(roc_auc_score(y,v))} for m,v in p.items()}
        for m,v in metrics.items():
            target=reported['folds'][k]['runs'][m] if m.endswith(('42','43')) else reported['folds'][k][m]
            for key in v: np.testing.assert_allclose(v[key],target[key],atol=1e-7,rtol=0)
        rows.append({'fragment':k,'n':len(y),'ink_fraction':float(y.mean()),'metrics':metrics})
    mean={m:{key:float(np.mean([r['metrics'][m][key] for r in rows])) for key in ('AP','ROC_AUC')} for m in ('raw_cnn','hybrid','ensemble')}
    return {'folds':rows,'mean':mean,'relative_AP_gain':mean['hybrid']['AP']/mean['raw_cnn']['AP']-1,'absolute_AP_gain':mean['hybrid']['AP']-mean['raw_cnn']['AP'],'all_reported_metrics_match':True,'coordinates_labels_match':True}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--out',default='audit.json');a=p.parse_args(); result=audit(a.archive);open(a.out,'w').write(json.dumps(result,indent=2));print(json.dumps(result['mean'],indent=2))
