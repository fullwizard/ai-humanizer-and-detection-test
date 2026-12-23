"""Word-TFIDF -> LogisticRegression baseline on the SAME splits as HAN."""
import os, sys, json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import splits  # noqa

SEED = 42

def vec():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)

def fit_eval(tr_texts, tr_y, te_texts, te_y):
    v = vec()
    Xtr = v.fit_transform(tr_texts); Xte = v.transform(te_texts)
    clf = LogisticRegression(max_iter=1000, random_state=SEED).fit(Xtr, tr_y)
    return clf.score(Xte, te_y)

def main():
    mf = pd.read_csv("/tmp/mf.csv"); mf["text"] = mf["text"].astype(str)
    comb = pd.read_csv("Combined_Dataset.csv"); comb["text"] = comb["text"].astype(str)
    res = {}
    tr_idx, tr_y, te_idx, te_y = splits.in_family(mf)
    res["in_family"] = fit_eval(mf.text.values[tr_idx], tr_y, mf.text.values[te_idx], te_y)
    lofo = {}
    for f in splits.FAMILIES:
        tr_idx, tr_y, te_idx, te_y = splits.lofo(mf, f)
        lofo[f] = fit_eval(mf.text.values[tr_idx], tr_y, mf.text.values[te_idx], te_y)
    res["lofo"] = lofo; res["lofo_mean"] = float(np.mean(list(lofo.values())))
    tr_idx, tr_y, te_idx, te_y = splits.cross(mf, comb)
    res["cross_pipeline"] = fit_eval(mf.text.values[tr_idx], tr_y, comb.text.values[te_idx], te_y)
    print(json.dumps(res, indent=2))
    json.dump(res, open("research/han/cache/baseline_tfidf.json", "w"), indent=2)

if __name__ == "__main__":
    main()
