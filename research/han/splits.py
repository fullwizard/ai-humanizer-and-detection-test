"""Shared, deterministic train/test index builders so HAN and TF-IDF baselines
see byte-identical splits. Each function reseeds a fresh RandomState(seed)."""
import numpy as np

SEED = 42
FAMILIES = ["claude-sonnet-5", "gpt-4o", "glm-4.6", "qwen-3.8-max", "kimi-k3",
            "minimax-m3", "nemotron-3-ultra", "deepseek-4.1-flash"]


def family_indices(mf):
    t = mf["type"].values
    m = mf["model"].values
    hum_all = np.where(t == 0)[0]
    fam_idx = {f: np.where((t == 1) & (m == f))[0] for f in FAMILIES}
    k = min(len(v) for v in fam_idx.values())
    return hum_all, fam_idx, k


def _label(n_ai, n_h):
    return [1] * n_ai + [0] * n_h


def in_family(mf, family="claude-sonnet-5", seed=SEED):
    hum_all, fam_idx, _ = family_indices(mf)
    rng = np.random.RandomState(seed)
    idx = fam_idx[family].copy(); rng.shuffle(idx)
    half = len(idx) // 2
    tr_ai, te_ai = idx[:half], idx[half:]
    h = hum_all.copy(); rng.shuffle(h)
    tr_h = h[:len(tr_ai)]
    te_h = h[len(tr_ai):len(tr_ai) + len(te_ai)]
    tr_idx = list(tr_ai) + list(tr_h); te_idx = list(te_ai) + list(te_h)
    return tr_idx, _label(len(tr_ai), len(tr_h)), te_idx, _label(len(te_ai), len(te_h))


def lofo(mf, family, seed=SEED):
    hum_all, fam_idx, k = family_indices(mf)
    rng = np.random.RandomState(seed)
    tr_ai = []
    for g in FAMILIES:
        if g == family:
            continue
        gi = fam_idx[g].copy(); rng.shuffle(gi)
        tr_ai += list(gi[:k])
    te_ai = fam_idx[family].copy(); rng.shuffle(te_ai); te_ai = list(te_ai[:k])
    h = hum_all.copy(); rng.shuffle(h)
    need = len(tr_ai) + len(te_ai)
    h = h[:need]
    tr_h = h[:len(tr_ai)]; te_h = h[len(tr_ai):]
    tr_idx = list(tr_ai) + list(tr_h); te_idx = list(te_ai) + list(te_h)
    return tr_idx, _label(len(tr_ai), len(tr_h)), te_idx, _label(len(te_ai), len(te_h))


def cross(mf, comb, seed=SEED):
    rng = np.random.RandomState(seed)
    t = mf["type"].values
    ai = np.where(t == 1)[0]; hu = np.where(t == 0)[0]
    n = min(len(ai), len(hu))
    ai = list(rng.choice(ai, n, replace=False)); hu = list(rng.choice(hu, n, replace=False))
    tr_idx = ai + hu; tr_y = _label(len(ai), len(hu))
    c0 = np.where(comb["type"].values == 0)[0]; c1 = np.where(comb["type"].values == 1)[0]
    m = min(len(c0), len(c1))
    c0 = list(rng.choice(c0, m, replace=False)); c1 = list(rng.choice(c1, m, replace=False))
    te_idx = c1 + c0; te_y = _label(len(c1), len(c0))
    return tr_idx, tr_y, te_idx, te_y
