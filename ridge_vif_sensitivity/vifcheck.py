import os
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np, sys
sys.path.insert(0,"/home/sandbox/vifridge")
import fari
rng=np.random.default_rng(1)
Z=rng.normal(size=(5000,3))
X=np.column_stack([Z[:,0],Z[:,1],Z[:,2],Z[:,0],Z[:,1]+0.05*rng.normal(size=5000),np.zeros(5000)])
import importlib
for w in (0.001,0.01,0.05):
    print(w, np.round(fari.vif_all(X,w),2))
# old (pinv) for comparison
c=np.corrcoef(X[:,:5],rowvar=False); print("pinv",np.round(np.diag(np.linalg.pinv(c)),2))
