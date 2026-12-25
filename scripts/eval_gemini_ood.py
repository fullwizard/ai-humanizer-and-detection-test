"""Evaluate detectors on the Gemini OOD eval set, through the frozen-harness
pattern (threshold_for_fpr on the human-score distribution, fixed 1%/5% FPR).

Detectors:
  - champion DistilBERT  (models/pools_b weights, path passed with --bert)
  - TF-IDF baseline      (phase1_tfidf_baseline_replica.joblib, --tfidf)

Outputs evaluation/results/gemini_ood/{results_<det>.json, scores_<det>.csv}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "evaluation"))
from harness import threshold_for_fpr  # noqa: E402  frozen harness helper

DATA = REPO / "data" / "gemini_ood" / "dataset.csv"
OUT = REPO / "evaluation" / "results" / "gemini_ood"


def load_bert(path: Path):
    import os

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "16")))
    tok = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForSequenceClassification.from_pretrained(str(path))
    model.eval()

    def score(texts):
        probs = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                enc = tok(list(texts[i:i + 32]), truncation=True,
                          max_length=320, padding=True, return_tensors="pt")
                logits = model(**enc).logits
                probs.extend(torch.softmax(logits, -1)[:, 1].tolist())
        return np.array(probs)

    return "distilbert_pools_b", score


def load_tfidf(path: Path):
    pipe = joblib.load(path)

    def score(texts):
        return pipe.predict_proba(list(texts))[:, 1]

    return "tfidf_baseline", score


def fixed_fpr_metrics(human_scores: np.ndarray, ai_scores: np.ndarray):
    out = {}
    for tgt in (0.01, 0.05):
        thr = float(threshold_for_fpr(human_scores, tgt))
        flag = ai_scores >= thr
        fp = float((human_scores >= thr).mean())
        prec = float(flag.sum() / (flag.sum() + (human_scores >= thr).sum())) \
            if flag.sum() else 0.0
        out[f"recall_{int(tgt*1000)}0fpr"] = float(flag.mean())
        out[f"precision_{int(tgt*1000)}0fpr"] = prec
        out[f"realized_fpr_{int(tgt*1000)}0fpr"] = fp
        out[f"thr_{int(tgt*1000)}0fpr"] = thr
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bert", required=True)
    ap.add_argument("--tfidf", required=True)
    ap.add_argument("--detector-slug", default=None)
    args = ap.parse_args()

    df = pd.read_csv(DATA)
    humans = df[df.type == 0].reset_index(drop=True)
    print(f"dataset: {len(df)} rows | AI {int((df.type == 1).sum())} "
          f"/ human {len(humans)}", flush=True)
    print("Gemini models:", df[df.type == 1].model.value_counts().to_dict(), flush=True)
    print("domains:", df.domain.value_counts().to_dict(), flush=True)

    loaders = [load_bert(Path(args.bert)), load_tfidf(Path(args.tfidf))]
    if args.detector_slug:
        loaders[0] = (args.detector_slug, loaders[0][1])

    for slug, scorer in loaders:
        print(f"\n=== {slug} ===", flush=True)
        df["score"] = scorer(df["text"].tolist())
        h = df[df.type == 0]["score"].to_numpy()

        res = {"detector": slug,
               "n_human": int(len(h)),
               "pooled": fixed_fpr_metrics(h, df[df.type == 1]["score"].to_numpy())}
        res["pooled"]["auc"] = float(roc_auc_score(df.type, df.score))
        res["pooled"]["mean_p_ai_ai"] = float(df[df.type == 1].score.mean())
        res["pooled"]["mean_p_ai_human"] = float(h.mean())

        # per Gemini model (AUC vs all humans; recall at global thresholds)
        for gmodel, sub in df[df.type == 1].groupby("model"):
            s = sub["score"].to_numpy()
            m = fixed_fpr_metrics(h, s)
            m.update({
                "n": int(len(s)),
                "auc": float(roc_auc_score(
                    np.r_[np.ones(len(s)), np.zeros(len(h))],
                    np.r_[s, h])),
                "mean_p_ai": float(s.mean()),
            })
            res.setdefault("per_model", {})[gmodel] = m

        # per register within each Gemini model
        res["per_model_register"] = {}
        for (gmodel, dom), sub in df[df.type == 1].groupby(["model", "domain"]):
            s = sub["score"].to_numpy()
            m = fixed_fpr_metrics(h, s)
            m.update({
                "n": int(len(s)),
                "auc": float(roc_auc_score(
                    np.r_[np.ones(len(s)), np.zeros(len(h))],
                    np.r_[s, h])),
                "mean_p_ai": float(s.mean()),
            })
            res["per_model_register"][f"{gmodel}/{dom}"] = m

        # evasion cases: lowest-scoring Gemini texts overall
        ai = df[df.type == 1].nsmallest(5, "score")[
            ["model", "domain", "score", "text", "source"]]
        res["evasion_examples"] = [
            {"model": r.model, "domain": r.domain, "p_ai": float(r.score),
             "source": r.source, "text": r.text}
            for r in ai.itertuples()]

        od = OUT / slug
        od.mkdir(parents=True, exist_ok=True)
        (od / "results.json").write_text(json.dumps(res, indent=1))
        df[["text", "type", "source", "model", "domain", "score"]].to_csv(
            od / "scores.csv", index=False)
        print(json.dumps({k: v for k, v in res.items()
                          if k in ("pooled", "per_model")}, indent=1), flush=True)
        print(f"saved {od}/results.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
