"""Genuine variance where it exists: in-distribution 70/30 splits vary with the seed."""
import warnings, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
warnings.filterwarnings("ignore")

combined = pd.read_csv("Combined_Dataset.csv")[["text","type"]].dropna(); combined["text"]=combined["text"].astype(str)
ds = pd.read_csv("deepseek_dataset.csv").dropna(); ds["text"]=ds["text"].astype(str)
ds_abs = ds[ds.source.isin(["AIGTxt-abstract","deepseek-4.1-flash-abstract"])][["text","type"]]
ds_sto = ds[ds.source.isin(["reddit-writingprompts","deepseek-4.1-flash-story"])][["text","type"]]
ds_all = ds[["text","type"]]

def vec(k):
    return {"a":lambda:TfidfVectorizer(),
            "b":lambda:TfidfVectorizer(ngram_range=(1,2),min_df=3,sublinear_tf=True),
            "c":lambda:TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=3,sublinear_tf=True),
            "d":lambda:FeatureUnion([("w",TfidfVectorizer(ngram_range=(1,2),min_df=3,sublinear_tf=True)),
                                     ("c",TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=3,sublinear_tf=True))]),
            "e":lambda:TfidfVectorizer(ngram_range=(1,3),min_df=2)}[k]()

seeds=[42,1,7,123,2024,99,555]
sets=[("Combined",combined),("DeepSeek-all",ds_all),("DeepSeek-abstract",ds_abs),("DeepSeek-story",ds_sto)]
print("| Dataset | " + " | ".join(k for k in "abcde") + " |")
print("|---|" + "---|"*5)
for name,df in sets:
    line=[]
    for k in "abcde":
        accs=[]
        for s in seeds:
            tr,te=train_test_split(df,test_size=0.30,stratify=df.type,random_state=s)
            v=vec(k); Xtr=v.fit_transform(tr.text); Xte=v.transform(te.text)
            accs.append(LogisticRegression(max_iter=1000,random_state=42).fit(Xtr,tr.type.values).score(Xte,te.type.values))
        line.append(f"{np.mean(accs):.3f}±{np.std(accs):.3f}")
    print(f"| {name} | " + " | ".join(line) + " |")
# binomial SE for the fixed cross-set tests
print()
for n in (10000,5000):
    print(f"n_test={n}: binomial SE at p=0.5 = {np.sqrt(0.25/n):.4f}; at p=0.6 = {np.sqrt(0.6*0.4/n):.4f}")
