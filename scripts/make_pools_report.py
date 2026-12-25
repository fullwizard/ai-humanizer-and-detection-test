#!/usr/bin/env python
"""Assemble the pools-integration results table from eval JSONs + training
metadata. Reads data/pools_train/eval_*.json and models/pools_*/training_metadata.json,
prints a markdown summary to stdout (and writes results_summary.md)."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "pools_train"

ARMS = [
    ("a", "(a) PR#10 replication control"),
    ("b", "(b) (a) + 8k pools-human"),
    ("b_matched", "(b-matched) size-matched pools-human swap"),
    ("c", "(c) (b) + multifamily humanized hard negs"),
]


def f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def pct(x, nd=2):
    return "-" if x is None else f"{100 * x:.{nd}f}%"


def main() -> int:
    lines = []
    lines.append("| arm | rows | AI/human | wall min | pooled AUC | rec@1% FPR | prec@1% | rec@5% FPR | prec@5% |"
                 " base-LM AUC range | chat AUC | ESL FP @1%/5% | humanized P(AI) (AI / human) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for slug, label in ARMS:
        ej = OUT / f"eval_{slug}.json"
        mj = REPO / "models" / f"pools_{slug}" / "training_metadata.json"
        if not ej.exists():
            lines.append(f"| {label} | — | — | — | *missing* | | | | | | | | |")
            continue
        e = json.loads(ej.read_text())
        m = json.loads(mj.read_text()) if mj.exists() else {}
        base = [v["auc"] for v in e["per_generator"].values() if v["register"] == "base"]
        chat = e.get("chat_agg", {}).get("auc")
        hum = e.get("humanized") or {}
        h_ai = hum.get("1", {}).get("mean_p_ai")
        h_hu = hum.get("0", {}).get("mean_p_ai")
        esl = e["esl_fp"]
        rows = m.get("train_rows", "?")
        comp = f"{m.get('train_ai', '?')}/{rows - m.get('train_ai', 0)}" if rows != "?" else "?"
        prec1 = e.get("pooled_precision_1fpr")
        prec5 = e.get("pooled_precision_5fpr")
        lines.append(
            f"| {label} | {rows} | {comp} | {m.get('wall_minutes', '-')} "
            f"| {f(e['pooled_auc'])} | {pct(e['pooled_recall_1fpr'])} | {pct(prec1, 1)} "
            f"| {pct(e['pooled_recall_5fpr'])} | {pct(prec5, 1)} "
            f"| {f(min(base))}–{f(max(base))} | {f(chat)} "
            f"| {pct(esl['fp_1fpr'], 1)} / {pct(esl['fp_5fpr'], 1)} "
            f"| {f(h_ai)} / {f(h_hu)} |")

    lines.append("")
    lines.append("### Per-length-bin pooled recall @5% FPR")
    lines.append("| arm | <200 | 200-400 | >400 |")
    lines.append("|---|---|---|---|")
    for slug, label in ARMS:
        ej = OUT / f"eval_{slug}.json"
        if not ej.exists():
            continue
        e = json.loads(ej.read_text())["per_length_bin"]
        lines.append(f"| {label} | " + " | ".join(
            f"{pct(e[b]['recall_5fpr'])} (n={e[b]['n']})" for b in ("<200", "200-400", ">400")) + " |")

    text = "\n".join(lines)
    (OUT / "results_summary.md").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
