"""Perplexity + burstiness baseline (GPTZero-style proxy), same splits as HAN.

Per passage under GPT-2: perplexity = exp(mean per-token NLL);
burstiness = std of per-SENTENCE mean token log-probability (the classic definition).
Features: [log(perplexity), burstiness] -> LogisticRegression.
Batched, length-bucketed GPT-2 forwards. Caches features to disk.
"""
import os, sys, json, time
import numpy as np
import pandas as pd
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from nltk.tokenize import sent_tokenize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import splits  # noqa

torch.set_num_threads(18)
SEED = 42
MAXLEN = 512
BS = 24
CACHE = "research/han/cache/ppl_feats2"


def feats_for(texts, name):
    path = f"{CACHE}_{name}.pt"
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2"); model.eval()
    encs = []       # ids per passage
    offs = []       # char offsets per passage
    for t in texts:
        e = tok(t, return_offsets_mapping=True, truncation=True, max_length=MAXLEN)
        encs.append(e["input_ids"])
        offs.append(e["offset_mapping"])
    # sentence char ranges per passage
    sranges = []
    for t, o in zip(texts, offs):
        pos = 0; rr = []
        for s in sent_tokenize(t):
            j = t.find(s, pos)
            if j < 0:
                j = pos
            rr.append((j, j + len(s))); pos = j + len(s)
        sranges.append(rr)
    order = sorted(range(len(encs)), key=lambda i: len(encs[i]))
    out = [None] * len(encs)
    t0 = time.time(); done = 0
    for i in range(0, len(order), BS):
        idx = order[i:i + BS]
        seqs = [torch.tensor(encs[j]) for j in idx]
        maxlen = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), maxlen, dtype=torch.long)
        attn = torch.zeros(len(seqs), maxlen, dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = s; attn[r, :len(s)] = 1
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=attn).logits
        logp = torch.log_softmax(logits[:, :-1], dim=-1)
        tlp = logp.gather(2, ids[:, 1:].unsqueeze(2)).squeeze(2)  # [B,T-1]
        tlp = tlp * attn[:, 1:]
        for r, j in enumerate(idx):
            n = len(seqs[r]) - 1
            if n <= 0:
                out[j] = [0.0, 0.0]; continue
            v = tlp[r, :n].numpy()
            ppl = float(np.exp(-v.mean()))
            # map tokens -> sentences via char offsets (token k aligns to tlp[k])
            toks = offs[j][1:]
            smeans = []
            for (a, b) in sranges[j]:
                sel = [k for k, (s0, s1) in enumerate(toks) if k < n and s1 > a and s0 < b]
                if sel:
                    smeans.append(float(np.mean([v[k] for k in sel])))
            burst = float(np.std(smeans)) if len(smeans) > 1 else 0.0
            out[j] = [float(np.log(ppl + 1e-9)), burst]
        done += len(idx)
        if (i // BS) % 20 == 0:
            el = time.time() - t0
            print(f"  {name} {done}/{len(encs)}  {done/max(el,1e-9):.1f} pass/s", flush=True)
    torch.save(out, path)
    return out


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    mf = pd.read_csv("/tmp/mf.csv"); mf["text"] = mf["text"].astype(str)
    comb = pd.read_csv("Combined_Dataset.csv"); comb["text"] = comb["text"].astype(str)
    F_mf = np.array(feats_for(mf.text.tolist(), "mf"))
    F_comb = np.array(feats_for(comb.text.tolist(), "combined"))
    res = {}

    def fit_eval(Ftr, ytr, Fte, yte):
        clf = Pipeline([("sc", StandardScaler()),
                        ("lr", LogisticRegression(max_iter=1000, random_state=SEED))])
        clf.fit(Ftr, ytr); return clf.score(Fte, yte)

    tr_idx, tr_y, te_idx, te_y = splits.in_family(mf)
    res["in_family"] = fit_eval(F_mf[tr_idx], tr_y, F_mf[te_idx], te_y)
    lofo = {}
    for f in splits.FAMILIES:
        tr_idx, tr_y, te_idx, te_y = splits.lofo(mf, f)
        lofo[f] = fit_eval(F_mf[tr_idx], tr_y, F_mf[te_idx], te_y)
    res["lofo"] = lofo; res["lofo_mean"] = float(np.mean(list(lofo.values())))
    tr_idx, tr_y, te_idx, te_y = splits.cross(mf, comb)
    res["cross_pipeline"] = fit_eval(F_mf[tr_idx], tr_y, F_comb[te_idx], te_y)
    print(json.dumps(res, indent=2))
    json.dump(res, open("research/han/cache/baseline_ppl.json", "w"), indent=2)


if __name__ == "__main__":
    main()
