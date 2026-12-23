"""Hierarchical Attention Network (HAN) over frozen-BERT per-token vectors.

Faithful to the team's Colab cells 129-142:
  Word level : Bi-LSTM(768 -> 32, bidirectional) + token attention
               (Linear(64,32) -> Tanh -> Linear(32,1), masked softmax) -> 64-d sentence vec
  Sent level : Bi-LSTM(64 -> 32, bidirectional) + sentence attention -> 64-d doc vec
  Classifier : Dropout(0.3) + Linear(64,1) ; BCEWithLogits ; AdamW lr=1e-3

Implementation notes (perf, semantics unchanged):
  - variable-length sequences use packed RNNs so padding costs nothing;
  - batches are length-bucketed so a batch pads only to a similar-length max.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class HAN(nn.Module):
    def __init__(self, emb=768, word_hidden=32, sent_hidden=32, attn=32, dropout=0.3):
        super().__init__()
        self.word_lstm = nn.LSTM(emb, word_hidden, bidirectional=True, batch_first=True)
        self.word_attn = nn.Sequential(
            nn.Linear(2 * word_hidden, attn), nn.Tanh(), nn.Linear(attn, 1))
        self.sent_lstm = nn.LSTM(2 * word_hidden, sent_hidden, bidirectional=True, batch_first=True)
        self.sent_attn = nn.Sequential(
            nn.Linear(2 * sent_hidden, attn), nn.Tanh(), nn.Linear(attn, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * sent_hidden, 1)

    @staticmethod
    def _attention(h, mask, attn_net):
        u = attn_net(h).squeeze(-1)                  # [N, L]
        u = u.masked_fill(mask == 0, -1e9)
        a = torch.softmax(u, dim=1).unsqueeze(-1)    # [N, L, 1]
        return (a * h).sum(dim=1)                     # [N, H]

    def forward(self, docs, token_mask, sent_mask):
        B, S, T, D = docs.shape
        x = docs.reshape(B * S, T, D)
        tm = token_mask.reshape(B * S, T)
        wl = tm.sum(1).long().clamp(min=1)
        pk = pack_padded_sequence(x, wl.cpu(), batch_first=True, enforce_sorted=False)
        hw_pk, _ = self.word_lstm(pk)
        hw, _ = pad_packed_sequence(hw_pk, batch_first=True, total_length=T)  # [B*S,T,64]
        sw = self._attention(hw, tm, self.word_attn).reshape(B, S, 64)
        sl = sent_mask.sum(1).long().clamp(min=1)
        pk2 = pack_padded_sequence(sw, sl.cpu(), batch_first=True, enforce_sorted=False)
        hs_pk, _ = self.sent_lstm(pk2)
        hs, _ = pad_packed_sequence(hs_pk, batch_first=True, total_length=S)  # [B,S,64]
        sd = self._attention(hs, sent_mask, self.sent_attn)
        return self.fc(self.dropout(sd)).squeeze(-1)


def collate(batch_vecs):
    """batch_vecs: list of list of fp16 tensors [n_tok,768]."""
    B = len(batch_vecs)
    S = max(len(v) for v in batch_vecs)
    T = max(int(s.shape[0]) for v in batch_vecs for s in v)
    docs = torch.zeros(B, S, T, 768, dtype=torch.float32)
    token_mask = torch.zeros(B, S, T, dtype=torch.float32)
    sent_mask = torch.zeros(B, S, dtype=torch.float32)
    for i, v in enumerate(batch_vecs):
        for j, s in enumerate(v):
            n = int(s.shape[0])
            docs[i, j, :n] = s.float()
            token_mask[i, j, :n] = 1.0
            sent_mask[i, j] = 1.0
    return docs, token_mask, sent_mask


def _lengths(vecs):
    return np.array([sum(int(s.shape[0]) for s in v) for v in vecs])


def length_batches(vecs, bs, rng):
    """Bucket indices by total token length, then shuffle bucket order."""
    lens = _lengths(vecs)
    order = np.argsort(lens)
    chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
    rng.shuffle(chunks)
    return chunks


@torch.no_grad()
def predict(model, vecs, labels=None, bs=64, seed=0):
    model.eval()
    rng = np.random.RandomState(seed)
    preds = np.empty(len(vecs))
    crit = nn.BCEWithLogitsLoss()
    tot = 0.0
    for ch in length_batches(vecs, bs, rng):
        bv = [vecs[k] for k in ch]
        docs, tm, sm = collate(bv)
        logit = model(docs, tm, sm)
        preds[ch] = torch.sigmoid(logit).numpy()
        if labels is not None:
            y = torch.tensor([labels[k] for k in ch], dtype=torch.float32)
            tot += crit(logit, y).item() * len(ch)
    loss = (tot / len(vecs)) if labels is not None else None
    return preds, loss


def train(model, train_vecs, train_y, val_vecs, val_y, epochs=5, bs=64,
          lr=1e-3, patience=2, seed=42, verbose=True):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss()
    n = len(train_vecs)
    best_val = float("inf")
    best_state = None
    bad = 0
    hist = []
    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        for ch in length_batches(train_vecs, bs, rng):
            bv = [train_vecs[k] for k in ch]
            y = torch.tensor([train_y[k] for k in ch], dtype=torch.float32)
            docs, tm, sm = collate(bv)
            opt.zero_grad()
            loss = crit(model(docs, tm, sm), y)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(ch)
        ep_loss /= n
        _, vl = predict(model, val_vecs, val_y, seed=seed)
        hist.append((ep_loss, vl))
        if verbose:
            print(f"    epoch {ep+1}: train_loss={ep_loss:.4f} val_loss={vl:.4f}", flush=True)
        if vl < best_val - 1e-5:
            best_val = vl
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"    early stop at epoch {ep+1}", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist, best_val
