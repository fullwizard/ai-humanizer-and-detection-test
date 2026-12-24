import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from han import HAN, train, predict
import splits
torch.set_num_threads(4)
mf = pd.read_csv('/tmp/mf.csv'); mf['text']=mf['text'].astype(str)
vecs = torch.load('research/han/cache/mf.pt', weights_only=False)['sents']
tr_idx, tr_y, te_idx, te_y = splits.in_family(mf)
tr=[vecs[i] for i in tr_idx]; te=[vecs[i] for i in te_idx]
rng=np.random.RandomState(42); ya=np.array(tr_y); vm=np.zeros(len(tr),bool)
for lab in (0,1):
    ix=np.where(ya==lab)[0]; vm[rng.choice(ix,max(1,int(0.1*len(ix))),replace=False)]=True
fi=np.where(~vm)[0]; vi=np.where(vm)[0]
fit=[tr[i] for i in fi]; fy=[tr_y[i] for i in fi]; val=[tr[i] for i in vi]; vy=[tr_y[i] for i in vi]
for ep in (5, 15, 30, 60):
    torch.manual_seed(42)
    m=HAN()
    train(m, fit, fy, val, vy, epochs=ep, patience=ep+1, verbose=False)
    p,_=predict(m, te, te_y)
    acc=float(((p>0.5).astype(int)==np.array(te_y)).mean())
    print(f"epochs={ep}: test_acc={acc:.4f}")
