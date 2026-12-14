from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import json
results={}
for path in sorted(Path(__file__).parent.glob('*_scores.npz')):
    with np.load(path,allow_pickle=False) as d:
        y=d['labels']; assert len(np.unique(y))==2
        results[path.stem]={k:{'AP':float(average_precision_score(y,d[k])), 'ROC_AUC':float(roc_auc_score(y,d[k]))} for k in ('official','control','physical_hybrid')}
print(json.dumps(results,indent=2))
