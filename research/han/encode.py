"""Encode passages with FROZEN bert-base-uncased, keeping PER-TOKEN vectors.

Faithful to the team's Colab HAN cells:
  - split into sentences (nltk), cap 32 sentences, cap 126 tokens/sentence
  - encode each sentence with frozen BERT (last_hidden_state), keep per-token 768-d vectors
  - do NOT mean-pool

Cache format: torch.save({'sents': [ [fp16 tensor [n_tok,768], ...] , ... ]})
Run from the repo directory (NOT /tmp).
"""
import os, sys, time, argparse
import torch
from transformers import BertTokenizer, BertModel
import nltk
from nltk.tokenize import sent_tokenize
import pandas as pd

nltk.data.path.insert(0, os.path.expanduser("~/nltk_data"))

MAX_SENT = 32
MAX_TOK = 126
THREADS = 18
BS = 32

def load_bert():
    tok = BertTokenizer.from_pretrained("google-bert/bert-base-uncased")
    model = BertModel.from_pretrained("google-bert/bert-base-uncased")
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return tok, model

def encode_texts(texts, tok, model, strip=False):
    import re
    out = []
    # gather all sentences with an index map
    all_sents = []
    index_map = []
    for i, t in enumerate(texts):
        if strip:
            t = re.sub(r"[^\w\s]", " ", t.lower())
            t = re.sub(r"\s+", " ", t).strip()
        sents = sent_tokenize(t)[:MAX_SENT]
        if not sents:
            sents = [" "]
        index_map.append((len(all_sents), len(all_sents) + len(sents)))
        all_sents.extend(sents)
    # encode
    vecs = [None] * len(all_sents)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(all_sents), BS):
            batch = all_sents[i:i + BS]
            b = tok(batch, padding=True, truncation=True, max_length=MAX_TOK, return_tensors="pt")
            o = model(**b).last_hidden_state  # [B,T,768]
            mask = b["attention_mask"]  # [B,T]
            for j in range(len(batch)):
                n = int(mask[j].sum())
                vecs[i + j] = o[j, :n].to(torch.float16).clone()
            if (i // BS) % 50 == 0:
                el = time.time() - t0
                done = i + len(batch)
                print(f"  {done}/{len(all_sents)} sents  {done/max(el,1e-9):.1f} sent/s  "
                      f"eta {(len(all_sents)-done)/max(done/max(el,1e-9),1e-9):.0f}s", flush=True)
    for a, b in index_map:
        out.append(vecs[a:b])
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--textcol", default="text")
    ap.add_argument("--strip", action="store_true")
    ap.add_argument("--threads", type=int, default=THREADS)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    df = pd.read_csv(args.inp)
    texts = df[args.textcol].astype(str).tolist()
    print(f"encoding {len(texts)} passages from {args.inp} strip={args.strip}", flush=True)
    tok, model = load_bert()
    t0 = time.time()
    sents = encode_texts(texts, tok, model, strip=args.strip)
    torch.save({"sents": sents}, args.out)
    print(f"DONE {args.out} in {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
