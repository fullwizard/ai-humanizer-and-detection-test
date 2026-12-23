"""Run the HAN experiments (in-family, LOFO, cross-pipeline).

Run from the repo directory. Reads caches produced by encode.py.
Uses splits.py so the TF-IDF baselines see identical splits.
"""
import os, sys, json, time, argparse
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from han import HAN, train, predict  # noqa
import splits  # noqa

torch.set_num_threads(8)
SEED = 42


def load_cache(path):
    return torch.load(path, weights_only=False)["sents"]


def run_exp(tr_all, tr_idx, tr_y, te_all, te_idx, te_y, name, epochs=5, log=print):
    tr_vecs = [tr_all[i] for i in tr_idx]
    te_vecs = [te_all[i] for i in te_idx]
    rng = np.random.RandomState(SEED)
    tr_y_arr = np.array(tr_y)
    val_mask = np.zeros(len(tr_idx), dtype=bool)
    for lab in (0, 1):
        idx = np.where(tr_y_arr == lab)[0]
        n_val = max(1, int(0.1 * len(idx)))
        val_mask[rng.choice(idx, size=n_val, replace=False)] = True
    fit_idx = np.where(~val_mask)[0]; val_idx = np.where(val_mask)[0]
    fit_vecs = [tr_vecs[i] for i in fit_idx]; fit_y = [tr_y[i] for i in fit_idx]
    val_vecs = [tr_vecs[i] for i in val_idx]; val_y = [tr_y[i] for i in val_idx]
    log(f"  [{name}] train={len(fit_vecs)} val={len(val_vecs)} test={len(te_vecs)}")
    model = HAN()
    torch.manual_seed(SEED)
    t0 = time.time()
    hist, bvl = train(model, fit_vecs, fit_y, val_vecs, val_y, epochs=epochs, verbose=True)
    preds, _ = predict(model, te_vecs, te_y)
    acc = float(((preds > 0.5).astype(int) == np.array(te_y)).mean())
    log(f"  [{name}] acc={acc:.4f}  ({time.time()-t0:.0f}s, best_val={bvl:.4f})")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="1,2,3")
    ap.add_argument("--strip", action="store_true")
    ap.add_argument("--out", default="research/han/cache/results.json")
    args = ap.parse_args()
    stages = set(args.stages.split(","))
    tag = "_strip" if args.strip else ""
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}

    def log(*a):
        print(*a, flush=True)

    mf = pd.read_csv("/tmp/mf.csv"); mf["text"] = mf["text"].astype(str)
    mf_vecs = load_cache(f"research/han/cache/mf{tag}.pt")
    assert len(mf_vecs) == len(mf)

    if "1" in stages:
        tr_idx, tr_y, te_idx, te_y = splits.in_family(mf)
        acc = run_exp(mf_vecs, tr_idx, tr_y, mf_vecs, te_idx, te_y, "in-family:claude-sonnet-5", log=log)
        results["in_family"] = {"family": "claude-sonnet-5", "acc": acc,
                                "n_train": len(tr_idx), "n_test": len(te_idx)}
        json.dump(results, open(args.out, "w"), indent=2)

    if "2" in stages:
        lofo = {}
        for f in splits.FAMILIES:
            tr_idx, tr_y, te_idx, te_y = splits.lofo(mf, f)
            acc = run_exp(mf_vecs, tr_idx, tr_y, mf_vecs, te_idx, te_y, f"LOFO:{f}", log=log)
            lofo[f] = acc
            results["lofo"] = lofo
            results["lofo_mean"] = float(np.mean(list(lofo.values())))
            json.dump(results, open(args.out, "w"), indent=2)
        log(f"  LOFO MEAN = {np.mean(list(lofo.values())):.4f}")

    if "3" in stages:
        comb = pd.read_csv("Combined_Dataset.csv"); comb["text"] = comb["text"].astype(str)
        comb_vecs = load_cache(f"research/han/cache/combined{tag}.pt")
        assert len(comb_vecs) == len(comb)
        tr_idx, tr_y, te_idx, te_y = splits.cross(mf, comb)
        acc = run_exp(mf_vecs, tr_idx, tr_y, comb_vecs, te_idx, te_y, "cross:mf->combined", log=log)
        results["cross_pipeline"] = {"acc": acc, "n_train": len(tr_idx), "n_test": len(te_idx)}
        json.dump(results, open(args.out, "w"), indent=2)

    log("RESULTS " + json.dumps(results))
    json.dump(results, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
