"""
Broad experiment matrix for the AI-text detector, using ONLY the two NEW datasets:
  - Combined_Dataset.csv        (text, type)           0=human 1=AI
  - deepseek_dataset.csv        (text, type, source)
      human(0): AIGTxt-abstract, reddit-writingprompts
      AI(1):    deepseek-4.1-flash-abstract, deepseek-4.1-flash-story

Model: TF-IDF -> LogisticRegression.
Feature sets:
  (a) unigram TfidfVectorizer()
  (b) word (1,2) min_df=3 sublinear_tf=True
  (c) char (3,5) min_df=3 sublinear_tf=True
  (d) union of (b)+(c)
  (e) word (1,3) min_df=2

All sets class-balanced; overlapping human texts (train ∩ test) dropped from test (no leakage).
Run from the project directory.
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ----------------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------------
combined = pd.read_csv("Combined_Dataset.csv")[["text", "type"]].dropna()
combined["text"] = combined["text"].astype(str)

ds = pd.read_csv("deepseek_dataset.csv").dropna()
ds["text"] = ds["text"].astype(str)

def dom(df, keep_sources):
    out = df[df["source"].isin(keep_sources)][["text", "type"]].copy()
    return out

ds_abs = dom(ds, ["AIGTxt-abstract", "deepseek-4.1-flash-abstract"])
ds_sto = dom(ds, ["reddit-writingprompts", "deepseek-4.1-flash-story"])
ds_all = ds[["text", "type"]].copy()

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def balance(df, rng):
    """Subsample the majority class so the frame is 50/50."""
    n = df["type"].value_counts().min()
    parts = []
    for t in (0, 1):
        sub = df[df["type"] == t]
        if len(sub) > n:
            sub = sub.sample(n=n, random_state=rng)
        parts.append(sub)
    return pd.concat(parts).sample(frac=1.0, random_state=rng).reset_index(drop=True)

def drop_leak(train_df, test_df):
    """Remove test rows whose exact text appears in the training texts (leakage guard)."""
    train_texts = set(train_df["text"])
    mask = ~test_df["text"].isin(train_texts)
    dropped = int((~mask).sum())
    return test_df[mask].reset_index(drop=True), dropped

def split_70_30(df, rng):
    df = balance(df, rng)
    tr, te = train_test_split(df, test_size=0.30, stratify=df["type"], random_state=rng)
    return tr.reset_index(drop=True), te.reset_index(drop=True)

# ----------------------------------------------------------------------------
# Feature sets
# ----------------------------------------------------------------------------
def fs_a():
    return TfidfVectorizer()

def fs_b():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)

def fs_c():
    return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True)

def fs_d():
    return FeatureUnion([
        ("w", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)),
        ("c", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])

def fs_e():
    return TfidfVectorizer(ngram_range=(1, 3), min_df=2)

FEATURES = {"a": fs_a, "b": fs_b, "c": fs_c, "d": fs_d, "e": fs_e}
FEATURE_LABELS = {
    "a": "a: unigram",
    "b": "b: word 1-2",
    "c": "c: char 3-5",
    "d": "d: word+char",
    "e": "e: word 1-3",
}

# ----------------------------------------------------------------------------
# Surface-only features (NO words)
# ----------------------------------------------------------------------------
import re

def surface_features(texts):
    rows = []
    for t in texts:
        n_chars = len(t)
        words = t.split()
        n_words = len(words)
        n_commas = t.count(",")
        n_periods = t.count(".")
        n_digits = sum(ch.isdigit() for ch in t)
        n_upper = sum(ch.isupper() for ch in t)
        n_lower = sum(ch.islower() for ch in t)
        n_excl = t.count("!")
        n_quest = t.count("?")
        n_newlines = t.count("\n")
        denom = max(n_chars, 1)
        wdenom = max(n_words, 1)
        rows.append([
            n_chars, n_words, n_commas, n_periods, n_digits, n_upper, n_lower,
            n_excl, n_quest, n_newlines,
            n_upper / denom, n_digits / denom, n_lower / denom,
            n_commas / wdenom, n_periods / wdenom,
            n_chars / wdenom,  # avg word length (chars per word)
            sum(w[0].isupper() for w in words) / wdenom,  # capitalised-word ratio
        ])
    return np.array(rows, dtype=float)

def run_surface(train_df, test_df):
    Xtr = surface_features(train_df["text"].tolist())
    Xte = surface_features(test_df["text"].tolist())
    clf = Pipeline([("sc", StandardScaler()),
                    ("lr", LogisticRegression(max_iter=1000, random_state=SEED))])
    clf.fit(Xtr, train_df["type"].values)
    return clf.score(Xte, test_df["type"].values)

# ----------------------------------------------------------------------------
# Core evaluator
# ----------------------------------------------------------------------------
def run(train_df, test_df, fs_key):
    vec = FEATURES[fs_key]()
    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    Xtr = vec.fit_transform(train_df["text"])
    Xte = vec.transform(test_df["text"])
    clf.fit(Xtr, train_df["type"].values)
    return clf.score(Xte, test_df["type"].values)

def eval_combo(name, train_df, test_df):
    test_df, dropped = drop_leak(train_df, test_df)
    test_df = balance(test_df, SEED)  # keep test 50/50 after any drops
    res = {}
    for k in FEATURES:
        res[k] = run(train_df, test_df, k)
    return res, len(train_df), len(test_df), dropped

# ----------------------------------------------------------------------------
# Build the experiment matrix
# ----------------------------------------------------------------------------
results = []  # (category, label, {fs: acc}, n_train, n_test, dropped)

def add(cat, label, tr, te):
    res, ntr, nte, dr = eval_combo(label, tr, te)
    results.append((cat, label, res, ntr, nte, dr))
    print(f"[{cat}] {label:45s} n_tr={ntr:5d} n_te={nte:5d} leak_drop={dr}  "
          + " ".join(f"{k}={res[k]:.3f}" for k in FEATURES))

# --- 1. In-distribution (70/30) ---
add("1. In-distribution (70/30)", "Combined", *split_70_30(combined, SEED))
add("1. In-distribution (70/30)", "DeepSeek-all", *split_70_30(ds_all, SEED))
add("1. In-distribution (70/30)", "DeepSeek-abstract", *split_70_30(ds_abs, SEED))
add("1. In-distribution (70/30)", "DeepSeek-story", *split_70_30(ds_sto, SEED))

# --- 2. Cross-generator ---
add("2. Cross-generator", "Combined -> DeepSeek", balance(combined, SEED), balance(ds_all, SEED))
add("2. Cross-generator", "DeepSeek -> Combined", balance(ds_all, SEED), balance(combined, SEED))

# --- 3. Cross-domain within DeepSeek ---
add("3. Cross-domain (DeepSeek)", "abstract -> story", balance(ds_abs, SEED), balance(ds_sto, SEED))
add("3. Cross-domain (DeepSeek)", "story -> abstract", balance(ds_sto, SEED), balance(ds_abs, SEED))

# --- 4. Mixed-training ---
add("4. Mixed-training", "abstract -> story", balance(ds_abs, SEED), balance(ds_sto, SEED))
mixed = balance(pd.concat([combined, ds_abs]).reset_index(drop=True), SEED)
add("4. Mixed-training", "Combined+abstract -> story", mixed, balance(ds_sto, SEED))

# --- 5. Surface-only baseline ---
surf = []
for label, df in [("Combined", combined), ("DeepSeek-all", ds_all),
                  ("DeepSeek-abstract", ds_abs), ("DeepSeek-story", ds_sto)]:
    tr, te = split_70_30(df, SEED)
    te, _ = drop_leak(tr, te)
    te = balance(te, SEED)
    acc = run_surface(tr, te)
    surf.append((label, acc))
    print(f"[5. Surface-only] {label:20s} acc={acc:.3f}")

# ----------------------------------------------------------------------------
# Emit markdown tables
# ----------------------------------------------------------------------------
print("\n\n===MARKDOWN===\n")

order = ["a", "b", "c", "d", "e"]
header = "| Category | Train → Test | n_train | n_test | " + " | ".join(FEATURE_LABELS[k] for k in order) + " |"
sep = "|" + "---|" * (4 + len(order))
lines = [header, sep]
cur_cat = None
for cat, label, res, ntr, nte, dr in results:
    cat_cell = cat if cat != cur_cat else ""
    cur_cat = cat
    cells = " | ".join(f"{res[k]:.3f}" for k in order)
    lines.append(f"| {cat_cell} | {label} | {ntr} | {nte} | {cells} |")
print("\n".join(lines))

print("\n### Surface-only baseline (no words)\n")
print("| Dataset | Surface-only acc |")
print("|---|---|")
for label, acc in surf:
    print(f"| {label} | {acc:.3f} |")

# best feature set per category (mean)
print("\n### Mean accuracy by feature set (all text combos)\n")
print("| Feature set | Mean acc |")
print("|---|---|")
for k in order:
    m = np.mean([r[2][k] for r in results])
    print(f"| {FEATURE_LABELS[k]} | {m:.3f} |")
