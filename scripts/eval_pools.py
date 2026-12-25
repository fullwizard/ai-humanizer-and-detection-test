#!/usr/bin/env python
"""Evaluate a detector on the frozen Phase-0 benchmark — pools-integration
variant of scripts/eval_register.py: same six headline numbers, plus pooled
per-length-bin recall at the frozen thresholds.

  1. pooled frozen benchmark (AUC, recall/precision @1%/5% FPR)
  2. per-genre fixed-FPR recall
  3. per-length-bin fixed-FPR recall (<200 / 200-400 / >400 words)
  4. base-LM generator breakdown (per-generator AUC/recall + aggregate)
  5. chat-model aggregate
  6. humanized-text robustness (data/humanized/dataset.csv — frozen probe)
  7. ESL false positives at the pooled thresholds
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
EVAL = REPO / "data" / "phase0" / "eval_sets"
OUT = REPO / "data" / "pools_train"

BASE_LMS = {"gpt2", "gpt2-117M", "mpt", "mistral", "cohere", "gpt3", "davinci",
            "grover", "bloomz", "flant5", "ctrl",
            "TT_gpt2_small", "TT_gpt2_medium", "TT_gpt2_large", "TT_gpt2_xl",
            "TT_ctrl", "TT_grover_base", "TT_gpt3", "TT_xlnet", "TT_fair_wmt19"}
CHAT_MODELS = {"chatgpt", "gpt4", "llama-chat", "cohere-chat", "mistral-chat",
               "mpt-chat", "gpt3-chat"}


def load_detector(slug: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    d = REPO / "models" / slug
    tok = AutoTokenizer.from_pretrained(str(d))
    model = AutoModelForSequenceClassification.from_pretrained(str(d))
    model.eval()
    import os
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "16")))

    def score(texts):
        probs = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                enc = tok(list(texts[i:i + 32]), truncation=True,
                          max_length=320, padding=True, return_tensors="pt")
                logits = model(**enc).logits
                probs.extend(torch.softmax(logits, -1)[:, 1].tolist())
        return np.array(probs)
    return score


def recall_at_fpr(scores, labels, thr):
    ai = scores[labels == 1]
    return float((ai >= thr).mean())


def length_bin(n_words: int) -> str:
    if n_words < 200:
        return "<200"
    if n_words <= 400:
        return "200-400"
    return ">400"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True,
                    help="model dir under models/")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    scorer = load_detector(args.detector)

    rows = []
    for p in sorted(EVAL.glob("*.jsonl")):
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    r["genre"] = p.stem
                    rows.append(r)
    ev = pd.DataFrame(rows)
    print(f"eval rows: {len(ev)} (incl esl {sum(ev.genre == 'esl_human')})",
          flush=True)

    ev["score"] = scorer(ev["text"].tolist())
    pooled = ev[ev.genre != "esl_human"]

    sys.path.insert(0, str(REPO / "evaluation"))
    from harness import threshold_for_fpr  # frozen harness helper
    human_scores = pooled[pooled.label == 0]["score"].to_numpy()
    thr1 = float(threshold_for_fpr(human_scores, 0.01))
    thr5 = float(threshold_for_fpr(human_scores, 0.05))

    pooled_auc = float(roc_auc_score(pooled.label, pooled.score))

    # ---- per-generator breakdown ----
    per_gen = {}
    for model, sub in pooled[pooled.label == 1].groupby("model"):
        s = sub["score"].to_numpy()
        per_gen[model] = {
            "n": int(len(sub)),
            "mean_p_ai": float(s.mean()),
            "auc": float(roc_auc_score(
                np.r_[np.ones(len(sub)), np.zeros(len(human_scores))],
                np.r_[s, human_scores])),
            "recall_1fpr": float((s >= thr1).mean()),
            "recall_5fpr": float((s >= thr5).mean()),
            "register": "base" if model in BASE_LMS else
                        ("chat" if model in CHAT_MODELS else "other"),
        }

    base_models = [m for m, v in per_gen.items() if v["register"] == "base"]
    chat_models = [m for m, v in per_gen.items() if v["register"] == "chat"]

    def agg(models):
        ys, ss = [], []
        for m in models:
            sub = pooled[(pooled.label == 1) & (pooled.model == m)]
            ss.append(sub.score.to_numpy())
        if not ss:
            return {}
        s = np.concatenate(ss)
        return {"n": int(len(s)),
                "auc": float(roc_auc_score(
                    np.r_[np.ones(len(s)), np.zeros(len(human_scores))],
                    np.r_[s, human_scores])),
                "recall_1fpr": float((s >= thr1).mean()),
                "recall_5fpr": float((s >= thr5).mean())}

    # ---- per-genre fixed-FPR recall ----
    per_genre = {}
    for genre, sub in pooled.groupby("genre"):
        per_genre[genre] = {
            "n": int(len(sub)),
            "recall_1fpr": float((sub.score.to_numpy() >= thr1).mean()),
            "recall_5fpr": float((sub.score.to_numpy() >= thr5).mean()),
        }

    # ---- per-length-bin fixed-FPR recall (pooled) ----
    bins = pooled["length_words"].map(length_bin)
    per_len = {}
    for b in ("<200", "200-400", ">400"):
        sub = pooled[bins == b]
        per_len[b] = {
            "n": int(len(sub)),
            "recall_1fpr": float((sub.score.to_numpy() >= thr1).mean()),
            "recall_5fpr": float((sub.score.to_numpy() >= thr5).mean()),
        }

    # ---- humanized robustness ----
    hum = None
    hum_path = REPO / "data" / "humanized" / "dataset.csv"
    if hum_path.exists():
        hd = pd.read_csv(hum_path)
        if "label" not in hd.columns and "type" in hd.columns:
            hd = hd.rename(columns={"type": "label"})
        hd["score"] = scorer(hd["text"].astype(str).tolist())
        hum = {}
        for key, sub in hd.groupby("label"):
            hum[str(key)] = {"n": int(len(sub)),
                             "mean_p_ai": float(sub.score.mean()),
                             "flag_1fpr": float((sub.score >= thr1).mean()),
                             "flag_5fpr": float((sub.score >= thr5).mean())}

    # ---- ESL false positives ----
    esl = ev[ev.genre == "esl_human"]
    esl_fp = {"n": int(len(esl)),
              "fp_1fpr": float((esl.score >= thr1).mean()),
              "fp_5fpr": float((esl.score >= thr5).mean())}

    out = Path(args.out or OUT / f"eval_{args.detector}.json")

    def rate_at(scores_all, labels_all, thr):
        """Recall / precision / realized FPR at a fixed threshold."""
        s = scores_all.to_numpy()
        y = labels_all.to_numpy()
        pred = s >= thr
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        return {"recall": tp / (tp + fn) if tp + fn else None,
                "precision": tp / (tp + fp) if tp + fp else None,
                "realized_fpr": fp / max(1, int((y == 0).sum()))}

    r1 = rate_at(pooled.score, pooled.label, thr1)
    r5 = rate_at(pooled.score, pooled.label, thr5)

    # per-text pooled scores (for offline re-analysis / precision checks)
    scores_path = out.parent / f"scores_{args.detector}.jsonl"
    with open(scores_path, "w", encoding="utf-8") as fh:
        for rid, sc, lb in zip(pooled["id"], pooled["score"], pooled["label"]):
            fh.write(json.dumps({"id": str(rid), "score": float(sc),
                                 "label": int(lb)}) + "\n")

    report = {
        "detector": args.detector,
        "pooled_auc": pooled_auc,
        "pooled_recall_1fpr": r1["recall"],
        "pooled_recall_5fpr": r5["recall"],
        "pooled_precision_1fpr": r1["precision"],
        "pooled_precision_5fpr": r5["precision"],
        "pooled_realized_fpr_1fpr": r1["realized_fpr"],
        "pooled_realized_fpr_5fpr": r5["realized_fpr"],
        "thresholds": {"1fpr": thr1, "5fpr": thr5},
        "per_genre": per_genre,
        "per_length_bin": per_len,
        "base_lm_agg": agg(base_models),
        "base_lm_models": base_models,
        "chat_agg": agg(chat_models),
        "per_generator": per_gen,
        "humanized": hum,
        "esl_fp": esl_fp,
    }
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
