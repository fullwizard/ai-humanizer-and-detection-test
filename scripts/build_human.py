"""Build the 5,000-text human pool (type 0).

Sources:
  * Repo CSVs at the root: type-0 rows, two domains.
      - science abstracts  -> originally AIGTxt (Alhijawi et al. 2024)
      - Reddit r/WritingPrompts fiction -> ratthachat/writing-prompts
  * AIGTxt GitHub repo (no login): fresh science abstracts to top the
    science domain up to 2,500 so the pool is a clean 2,500/2,500 split.

Output: data/deepseek/human_5000.csv with columns text,type,source
"""
import glob
import json
import re
import sys

import pandas as pd

REPO = "."
AIGTXT_DIR = "/tmp/aigtxt/DataSet"
OUT = "data/deepseek/human_5000.csv"

SCI_SOURCE = "AIGTxt-abstract"          # Alhijawi et al. 2024, scientific abstracts
WP_SOURCE = "reddit-writingprompts"     # ratthachat/writing-prompts

SCI_TARGET = 2500
WP_TARGET = 2500


def norm(s: str) -> str:
    """Case/whitespace-normalised key for dedupe."""
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def clean(s: str) -> str:
    """Collapse internal newlines/tabs to single spaces; strip ends."""
    return re.sub(r"\s+", " ", str(s)).strip()


def load_repo_human() -> tuple[list[str], list[str]]:
    """Return (science_texts, wp_texts), deduped, in first-seen order."""
    sci, wp, seen = [], [], set()
    for f in sorted(glob.glob(f"{REPO}/*.csv")):
        df = pd.read_csv(f)
        domain = "wp" if "WritingPrompts" in f else "sci"
        for _, r in df[df["type"] == 0].iterrows():
            key = norm(r["text"])
            if key in seen:
                continue
            seen.add(key)
            (wp if domain == "wp" else sci).append(clean(r["text"]))
    return sci, wp


def load_aigtxt_fresh(repo_sci_keys: set[str]) -> list[tuple[str, str]]:
    """AIGTxt human abstracts not already present in the repo science set."""
    out, seen = [], set()
    path = f"{AIGTXT_DIR}/AIGTxt_DataSet_3Labels.csv"
    df = pd.read_csv(path)
    for _, r in df.iterrows():
        txt = r.get("Human-Generated")
        if not isinstance(txt, str) or not txt.strip():
            continue
        key = norm(txt)
        if key in repo_sci_keys or key in seen:
            continue
        seen.add(key)
        out.append((clean(txt), str(r.get("Domain", "")).strip()))
    return out


def spread_by_domain(fresh: list[tuple[str, str]], n: int) -> list[str]:
    """Pick n texts spread proportionally across AIGTxt domains."""
    by_dom: dict[str, list[str]] = {}
    for txt, dom in fresh:
        by_dom.setdefault(dom, []).append(txt)
    total = len(fresh)
    picks: list[str] = []
    # largest-remainder allocation
    quotas = {d: n * len(v) / total for d, v in by_dom.items()}
    base = {d: int(q) for d, q in quotas.items()}
    rem = n - sum(base.values())
    order = sorted(quotas, key=lambda d: quotas[d] - base[d], reverse=True)
    for d in order[:rem]:
        base[d] += 1
    for d, q in base.items():
        picks.extend(by_dom[d][:q])
    assert len(picks) == n, (len(picks), n)
    return picks


def main() -> None:
    sci, wp = load_repo_human()
    print(f"repo human: science={len(sci)} wp={len(wp)}")

    if len(sci) < SCI_TARGET:
        repo_keys = {norm(t) for t in sci}
        fresh = load_aigtxt_fresh(repo_keys)
        print(f"AIGTxt fresh abstracts available: {len(fresh)}")
        need = SCI_TARGET - len(sci)
        if len(fresh) < need:
            print(f"NOT ENOUGH fresh human texts: need {need}, have {len(fresh)}",
                  file=sys.stderr)
        sci = sci + spread_by_domain(fresh, need)

    if len(wp) > WP_TARGET:
        wp = wp[:WP_TARGET]

    rows = (
        [{"text": t, "type": 0, "source": SCI_SOURCE} for t in sci[:SCI_TARGET]]
        + [{"text": t, "type": 0, "source": WP_SOURCE} for t in wp[:WP_TARGET]]
    )
    df = pd.DataFrame(rows)
    assert df["text"].map(norm).is_unique, "human pool not unique"
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(df)} rows "
          f"(sci={(df.source == SCI_SOURCE).sum()}, wp={(df.source == WP_SOURCE).sum()})")


if __name__ == "__main__":
    main()
