import numpy as np, torch, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from han import HAN, train, predict, collate
torch.manual_seed(0)
rng = np.random.RandomState(0)
# synthetic: class 1 = sentences drawn from a fixed "signal" direction, class 0 = noise
def make(n):
    vecs=[]; ys=[]
    for i in range(n):
        y = i % 2
        ns = rng.randint(3, 12)
        sents=[]
        for _ in range(ns):
            nt = rng.randint(5, 30)
            v = rng.randn(nt, 768).astype(np.float32)
            if y==1: v = v + 0.6   # shift mean -> separable
            sents.append(torch.tensor(v).half())
        vecs.append(sents); ys.append(y)
    return vecs, ys
tr, tr_y = make(200); te, te_y = make(80)
m = HAN()
hist, bvl = train(m, tr, tr_y, te, te_y, epochs=3, bs=16, verbose=True)
p,_ = predict(m, te, te_y)
print("smoke acc", float(((p>0.5).astype(int)==np.array(te_y)).mean()))
# check attention masking: ragged shapes
docs, tm, sm = collate(tr[:4])
print("docs", docs.shape, "tm", tm.shape, "sm", sm.shape)
print("OK")
