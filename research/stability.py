"""Multi-seed stability check for the key cross-set combos (feature sets b and d)."""
import warnings, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")

combined = pd.read_csv("Combined_Dataset.csv")[["text","type"]].dropna(); combined["text"]=combined["text"].astype(str)
ds = pd.read_csv("deepseek_dataset.csv").dropna(); ds["text"]=ds["text"].astype(str)
ds_abs = ds[ds.source.isin(["AIGTxt-abstract","deepseek-4.1-flash-abstract"])][["text","type"]]
ds_sto = ds[ds.source.isin(["reddit-writingprompts","deepseek-4.1-flash-story"])][["text","type"]]
ds_all = ds[["text","type"]]

def balance(df, rng):
    n = df["type"].value_counts().min()
    return pd.concat([df[df.type==t].sample(n=n, random_state=rng) for t in (0,1)]).sample(frac=1.0, random_state=rng).reset_index(drop=True)

def dedup(tr, te):
    return te[~te.text.isin(set(tr.text))].reset_index(drop=True)

def vec(k):
    if k=="b": return TfidfVectorizer(ngram_range=(1,2), min_df=3, sublinear_tf=True)
    return FeatureUnion([("w",TfidfVectorizer(ngram_range=(1,2),min_df=3,sublinear_tf=True)),
                         ("c",TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=3,sublinear_tf=True))])

def acc(tr, te, k, seed):
    te = balance(dedup(tr, te), seed)
    v = vec(k); Xtr=v.fit_transform(tr.text); Xte=v.transform(te.text)
    clf = LogisticRegression(max_iter=1000, random_state=seed).fit(Xtr, tr.type.values)
    return clf.score(Xte, te.type.values)

combos = [
    ("2. Cross-generator", "Combined -> DeepSeek", combined, ds_all),
    ("2. Cross-generator", "DeepSeek -> Combined", ds_all, combined),
    ("3. Cross-domain", "abstract -> story", ds_abs, ds_sto),
    ("3. Cross-domain", "story -> abstract", ds_sto, ds_abs),
]
seeds = [42, 1, 7, 123, 2024]
print("| Combo | b: word 1-2 (mean±sd) | d: word+char (mean±sd) |")
print("|---|---|---|")
for cat, label, tr0, te0 in combos:
    rb=[]; rd=[]
    for s in seeds:
        tr=balance(tr0,s); te=balance(te0,s)
        rb.append(acc(tr,te,"b",s)); rd.append(acc(tr,te,"d",s))
    print(f"| {label} | {np.mean(rb):.3f}±{np.std(rb):.3f} | {np.mean(rd):.3f}±{np.std(rd):.3f} |")
# mixed-training stability
rb=[]; rd=[]
for s in seeds:
    tr=balance(pd.concat([combined,ds_abs]).reset_index(drop=True),s); te=balance(ds_sto,s)
    rb.append(acc(tr,te,"b",s)); rd.append(acc(tr,te,"d",s))
print(f"| 4. Mixed Combined+abstract -> story | {np.mean(rb):.3f}±{np.std(rb):.3f} | {np.mean(rd):.3f}±{np.std(rd):.3f} |")
