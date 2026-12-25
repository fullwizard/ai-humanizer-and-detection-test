#!/usr/bin/env python
"""Aggregate OOD family-holdout results into the report tables.

Reads:
  evaluation/results/ood/pools_b_ood.json          champion on held-out texts
  evaluation/results/ood/holdout_<fam>_ood.json    holdout models on same
  data/ood/eval_frozen_holdout_<fam>.json          frozen-benchmark pooled
  data/pools_train/eval_b.json                     champion frozen benchmark
Writes evaluation/results/ood/summary.md + prints the tables.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "evaluation" / "results" / "ood"
FAMS = [("glm", "GLM (Zhipu)"), ("moonshot", "Kimi (Moonshot)"),
        ("deepseek", "DeepSeek")]


def load(p):
    f = REPO / p
    return json.loads(f.read_text()) if f.exists() else None


def main() -> int:
    lines = ["# OOD family-holdout round — summary\n"]
    champ = load("evaluation/results/ood/pools_b_ood.json")
    if champ is None:
        print("champion OOD results not found yet")
        return 1
    lines.append("## Generalization gap (champion seen-family vs holdout unseen-family)\n")
    lines.append("| family | pipeline | n_AI | champ AUC | holdout AUC | gap | champ rec@5% | holdout rec@5% |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for fam, label in FAMS:
        h = load(f"evaluation/results/ood/holdout_{fam}_ood.json")
        if h is None:
            continue
        for key, r in h["eval_sets"].items():
            c = champ["eval_sets"].get(key)
            if not c:
                continue
            lines.append(
                f"| {label} | {key.split('/')[1]} | {r['n_ai']} | "
                f"{c['auc']:.3f} | {r['auc']:.3f} | **{c['auc'] - r['auc']:+.3f}** | "
                f"{c['recall_at_5pct_fpr']:.1%} | {r['recall_at_5pct_fpr']:.1%} |")
    lines.append("")
    lines.append("## Frozen-benchmark pooled survival\n")
    lines.append("| model | pooled AUC | rec@1% FPR | rec@5% FPR |")
    lines.append("|---|---|---|---|")

    def pooled_row(name, j):
        if not j:
            return
        lines.append(f"| {name} | {j['pooled_auc']:.3f} | "
                     f"{j['pooled_recall_1fpr']:.1%} | {j['pooled_recall_5fpr']:.1%} |")

    pooled_row("champion (pools_b)", load("data/pools_train/eval_b.json"))
    for fam, label in FAMS:
        pooled_row(f"holdout-{fam}", load(f"data/ood/eval_frozen_holdout_{fam}.json"))
    txt = "\n".join(lines) + "\n"
    (OUT / "summary.md").write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
