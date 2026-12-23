# Open-Source AI-Text Detectors: Landscape, Mechanisms, Real Performance, and Verdict

Research notes for the AI-detector / humanizer project. Commercial tools (GPTZero, Turnitin,
Originality.ai, ZeroGPT) are closed, but the **methods they are built on are published and open**.
This document maps the open-source equivalents, the terms of art to search them, the mechanisms,
and — most importantly — what the benchmarks say about whether any of it actually works.

---

## 0. Keywords / terms of art

Search these exact phrases to find the literature and repos:

- **"AI-generated text detection"** / **"machine-generated text detection"** / **"LLM-generated text detection"** — the umbrella terms.
- **"zero-shot detection"** — detectors needing no task-specific training.
- **"probability curvature"** — the DetectGPT family's core signal.
- **"perplexity"** and **"burstiness"** — the GPTZero-style surface statistics.
- **"token rank"** — GLTR's signal.
- **"cross-perplexity"** — Binoculars' signal.
- **"watermarking"** (green-list / red-list) — generation-time signals.
- **"adversarial attack on AI-text detectors"**, **"paraphrase attack"**, **"recursive paraphrasing"**, **"spoofing attack"**, **"watermark stealing"**, **"humanizing"** — the evasion literature.
- Benchmark names: **RAID**, **M4 / M4GT-Bench**, **SemEval-2024 Task 8**, **HC3**, **TuringBench**.

---

## 1. The landscape: families, mechanisms, requirements

| Family | Repo / paper | Mechanism (plain terms) | Needs the generating model? | Needs GPU? | Needs a reference model? | Needs training data? |
|---|---|---|---|---|---|---|
| **Token-rank / GLTR** | `HendrikStrobelt/detecting-fake-text`; arXiv:1906.04043 | Bucket each token by its rank under a model's next-token distribution (top-10 green, top-100 yellow, top-1000 red, else purple). Machine text is mostly green/yellow; human text has more red/purple. | No (uses a **surrogate**, GPT-2) | No (GPT-2-small runs on CPU) | Yes (GPT-2 or BERT as scorer) | No (a tiny classifier on 4 bucket-fractions is optional) |
| **Likelihood / perplexity + burstiness** | GPTZero-style; "perplexity & burstiness" | Machine text has **low perplexity** (predictable) and **low burstiness** (uniform sentence-length variance). Threshold the two. | No | No | Yes (a LM to score perplexity, e.g. GPT-2) | No |
| **Perturbation / curvature — DetectGPT** | `eric-mitchell/detect-gpt`; arXiv:2301.11305 | Machine text sits at a **local maximum** of the model's log-probability. Mask-perturb the text (T5), measure how log-prob drops: machine text drops *more* (negative curvature). | **Yes — white-box log-probs** of the candidate model | Yes | Yes (T5 for perturbations) | No |
| **Conditional-probability curvature — Fast-DetectGPT** | `baoguangsheng/fast-detect-gpt`; arXiv:2310.05130 | Same idea, but replace expensive perturbation with **one sampling pass**: draw a sample from a scoring model conditioned on the text, compare conditional probabilities. | White-box (scoring model) or **black-box via surrogate** | Yes (paper used A100-80GB) | Yes (sampling + scoring models) | No |
| **Cross-perplexity — Binoculars** | `ahans30/Binoculars`; arXiv:2401.12070 | Score = log-perplexity of model *A* divided by cross-perplexity between *A* and a sibling *B*. Two closely related models disagree on human text, agree on machine text. | No (uses two open reference models) | **Yes** | **Yes — a specific matched pair** (default Falcon-7B + Falcon-7B-Instruct) | No |
| **Divergent n-gram — DNA-GPT** | arXiv:2305.17359 | Cut text in half, re-generate the second half with an LLM, compare to the original (n-gram overlap black-box, probability divergence white-box). Machine text is reproduced more closely. | No (black-box) | Yes (to run the regenerator) | Yes (an LLM to regenerate) | No |
| **Training-based classifier — RoBERTa family** | `openai-community/roberta-base-openai-detector`; `Hello-SimpleAI/chatgpt-comparison-detection`; `desklib/ai-text-detector-v1.01` | Fine-tune a transformer (RoBERTa / DeBERTa) on labeled human-vs-machine text; classify. | No | GPU for training; CPU/GPU to run | No | **Yes — labeled data** |
| **Feature-search classifier — Ghostbuster** | `vivek3141/ghostbuster`; arXiv:2305.15047 | Pass text through several weak LMs, extract probability features, do a **structured search** over feature combinations, train a classifier. | No (black-box) | Yes (to run the weak LMs) | Yes (several weak LMs) | **Yes — labeled data** |
| **Watermarking — green-list** | `jwkirchenbauer/lm-watermarking`; arXiv:2301.10226 | At generation, hash the previous token to split the vocab into green/red, softly boost green tokens. At detection, count green tokens → a **z-score** with a p-value. | Gen: yes (logits + key). Detect: **no** (just key + text) | Gen: yes. Detect: no | No | No |
| **4-way / fine-grained** | `LLM-DetectAIve`; arXiv:2408.04284 | Classify into human / machine / machine-humanized / human-machine-polished (not just binary). | No | Yes | Yes (its own models) | Yes |
| **Benchmarks (not detectors)** | RAID arXiv:2405.07940; M4 arXiv:2305.14902 | Datasets + leaderboards for *evaluating* detectors across models, domains, attacks, decoding. | — | — | — | — |

---

## 2. Real performance, not marketing claims

### 2.1 RAID — the robustness benchmark (arXiv:2405.07940, ACL 2024)

> "over 6 million generations spanning 11 models, 8 domains, 11 adversarial attacks and 4 decoding
> strategies." 8 open + 4 closed detectors evaluated. Metrics are **accuracy at 5% FPR**.

The headline result: **detectors that look near-perfect in-distribution collapse out-of-distribution.**

- **Finding 4 — changing the generator, decoding strategy, or repetition penalty alone introduced "up to 95+% error rate."**
  - **Fast-DetectGPT:** 96.2% (greedy, open non-chat) → **0.6%** (Cohere/GPT-3 with sampling + repetition penalty). A **>95-point drop.**
  - **Binoculars:** 99.7% (greedy, open non-chat) → **0.6%** (sampling + penalty); 99.9% on closed chat models → **62.3%** with sampling.
  - **GPTZero:** 98.4% → **9.4%** (greedy closed non-chat), **4.8%** (sampling).
- **Finding 3 — repetition penalty alone** cut accuracy "by up to 32 points."
- **Finding 5 — seen vs unseen generators:** a RoBERTa detector trained on GPT-2 hits **95%+** on five
  GPT-2-generated domains but "rarely achieves beyond 60%" on the *same domains from other models*.
- **Adversarial attacks (Table 6):**
  - **Homoglyph** (swap characters for look-alikes): Originality **85.0% → 9.3%**; Binoculars 79.6 → 37.7; GLTR 62.6 → 24.3. Five detectors dropped an average of 40.6 points.
  - **Synonym:** Binoculars −36.1; GLTR −31.4.
  - **Paraphrase:** mixed — GLTR −15.4, but some classifiers *improved* (edits can push text toward the detector's training distribution — Finding 6).
- **False positives are real:** naive thresholds give **GLTR 100% FPR** at τ=0.25; **ZeroGPT 48% FPR** on Wikipedia.

### 2.2 M4 / M4GT-Bench (arXiv:2305.14902)

Multi-generator, multi-domain, multi-lingual corpus. Key finding: it is **"challenging for detectors
to generalize well on instances from unseen domains or LLMs"**; on unfamiliar generators/domains
detectors **"misclassify machine-generated text as human-written."** Conclusion: **"the problem is far
from solved."** (This became the SemEval-2024 Task 8 shared task.)

### 2.3 The adversarial literature — the detectors' real ceiling

- **Sadasivan et al., "Can AI-Generated Text be Reliably Detected?" (arXiv:2303.11156, TMLR).**
  Gives a theoretical framework linking the **AUROC of the best possible detector to the Total
  Variation distance between human and AI text distributions.** As models improve, TV distance shrinks
  → the ceiling on *any* detector falls. Demonstrates a **recursive-paraphrase attack** that "can
  significantly reduce detection rates" across *all* detector types at ~300 tokens, and a **spoofing
  attack** that infers the watermark from black-box access to make human text look AI-written.
  Code: `vinusankars/Reliability-of-AI-text-detectors`.
- **Krishna et al., "Paraphrasing evades detectors…" (arXiv:2303.13408, NeurIPS 2023).** Builds
  **DIPPER**, an 11B paraphraser. Paraphrasing **drops DetectGPT from 70.3% → 4.6%** detection at 1%
  FPR, and also evades watermarking, GPTZero, and OpenAI's classifier. (Their defense — retrieval
  against a database of the provider's own past outputs — catches 80–97% of paraphrased text at 1%
  FPR on humans, but *requires the provider to store and search its generations*.)
- **Watermarking is not safe either:**
  - **Zhang et al., "Watermarks in the Sand" (arXiv:2311.04378, ICML 2024)** proves **strong
    watermarking is impossible** under black-box scrubbing (a quality oracle + a perturbation oracle),
    and strips Kirchenbauer, Kuditipudi, and Zhao schemes with minor quality loss.
  - **Jovanović et al., "Watermark Stealing in LLMs" (arXiv:2402.19361, ICML 2024):** for **under $50**
    of API queries an attacker reverse-engineers the watermark and then both **spoofs and scrubs** it,
    **>80% success**.
- **Where the training-based detectors stand:** the **OpenAI RoBERTa GPT-2 detector** reports ~95%
  accuracy on 1.5B GPT-2 at 510 tokens — but OpenAI itself says that is "not high enough accuracy for
  standalone detection," and the model card explicitly warns **not to use it as a ChatGPT detector**.
  **Hello-SimpleAI** fine-tunes `roberta-base` on the **HC3** corpus. **desklib/ai-text-detector-v1.01**
  is a **DeBERTa-v3-large** fine-tuned **on RAID itself** (768-token cap) and claims to lead the RAID
  leaderboard — worth noting that leading a benchmark you trained on is partly in-distribution.

---

## 3. Why the user's failures happened

### 3.1 Binoculars fails in practice — specifically why

Binoculars (arXiv:2401.12070) reports ">90% of ChatGPT samples at 0.01% FPR," but that number is
**in-distribution**. In practice it breaks for concrete, documented reasons:

1. **It needs two *specific, matched* reference models with the same tokenizer family.** The default
   is **Falcon-7B + Falcon-7B-Instruct**, and the global threshold is calibrated for that exact pair.
   Swap in other models and the threshold is wrong (see the repo's "LLM Model swap" issue). If you
   don't have that pair, you don't have Binoculars.
2. **It needs a GPU.** Two 7B models must be loaded and run over the whole text; on a laptop this is
   impractical, and users hit "single GPU" memory issues.
3. **It needs *long* text.** The score is an average over tokens; short texts (a sentence, a tweet)
   give an unstable score and unreliable verdicts. It is an English-first tool (the authors say it is
   "more proficient in detecting English").
4. **It is defeated by the exact thing a humanizer does.** RAID measured Binoculars at **99.7% on
   greedy text but 0.6% under sampling + repetition penalty**, and **79.6% → 37.7% under a homoglyph
   attack** — i.e. **paraphrasing / humanization / "Stealth AI"-style rewriting** moves text into the
   region where Binoculars' two models *agree* (looks human) and the score inverts.
5. **Out-of-distribution text is unreliable.** RAID Finding 4/5: change the generator or the decoding
   and accuracy can fall by 95+ points.

**Bottom line on Binoculars:** a research demo that is excellent on clean, greedy-decoded,
in-distribution English paragraphs and close to useless on short, edited, paraphrased, or
non-Falcon-generated text. It is "for academic purposes only… should not be considered a consumer
product," and the authors "strongly caution against using [it] without human supervision."

### 3.2 The "Stealth AI" tool failing

A "Stealth AI"-type humanizer is, mechanically, a **paraphrase / rewrite attack**. The literature above
is unambiguous that paraphrasing is the single most effective evasion: it drops DetectGPT to 4.6%,
blunts Binoculars, and (per Sadasivan) is *provably* hard to defend against as models improve. So a
humanizer "failing" is usually one of: (a) it wasn't aggressive enough and the surface statistics
survived, or (b) it was tested against a detector that the *rewrite itself* happens to push toward
(in-distribution). Either way the detector's verdict on rewritten text is close to a coin flip.

---

## 4. Verdict — what is actually usable

Be blunt. Ranked by real-world usefulness:

**Actually usable (with caveats):**
- **Fine-tuned transformer classifiers (RoBERTa/DeBERTa), retrained on *your* data.** This is the only
  family that generalizes when you control the training distribution — and it is exactly what this
  project is already doing (`CountVectorizer` + Naive Bayes / logistic regression). Expect ~95%+
  in-domain, **<60%** on unseen generators/domains (RAID Finding 5). For a *closed* setting (same
  generator, same domain) it works; the moment the generator changes, it decays.
- **Watermarking — only inside one provider's own stack.** Detectable, cheap to run, and defensible
  for *provenance* (did this come from our model?). **Not** robust against a motivated attacker:
  $50 and 80%+ success breaks it (Jovanović); strong watermarking is provably impossible (Zhang).
  Useful as a *provenance* signal, useless as a *cheating* signal.

**Demos / research-grade (don't ship):**
- **DetectGPT / Fast-DetectGPT** — need white-box log-probs of the candidate model (or a surrogate),
  a GPU (paper used A100-80GB), and they fall to 0.6% under sampling+penalty (RAID). Fast-DetectGPT's
  "340× faster" is real but only vs DetectGPT; it is still a research artifact.
- **Binoculars** — see §3.1. Great numbers on paper, brittle in practice.
- **GLTR** — a *visualization aid*, not an automatic detector (its own classifier gets AUC 0.87). Best
  used to *explain* a verdict to a human.
- **DNA-GPT, LLM-DetectAIve, Ghostbuster** — sound ideas (Ghostbuster's 99.0 F1 is impressive) but all
  need training data and/or heavy models, and none survive the RAID/adversarial numbers unscathed.

**Fundamentally defeated (as a robust claim):**
- **Zero-shot perplexity/burstiness/curvature detection as a *reliable* verdict.** The TV-distance
  bound (Sadasivan) says the ceiling falls as generators improve; the paraphrase/recursive-paraphrase
  and homoglyph attacks, plus RAID's 95-point collapses, say the floor is already below usefulness.
- **Watermarking against an adversary** — spoofable, scrubbable, stealable.
- **Any single detector used to make an accusation** (academic-misconduct, etc.). OpenAI, the Binoculars
  authors, and RAID all explicitly warn against exactly this.

**Practical bottom line for this project:** the honest, defensible artifact is a **narrow, in-domain
classifier you trained and validated yourself**, evaluated **at a fixed low FPR** and reported *with*
its out-of-distribution and paraphrase-robustness numbers — not a claim that "AI text is detectable."
The evidence says that claim is false in general and only holds for the specific distribution you
trained on.

---

## Sources

Primary papers (arXiv) and code:

- GLTR — Gehrmann, Strobelt, Rush, *GLTR: Statistical Detection and Visualization of Generated Text*, arXiv:1906.04043. Code: https://github.com/HendrikStrobelt/detecting-fake-text · Demo: https://gltr.io
- DetectGPT — Mitchell et al., *Zero-Shot Machine-Generated Text Detection using Probability Curvature*, arXiv:2301.11305 (ICML 2023). Code: https://github.com/eric-mitchell/detect-gpt
- Fast-DetectGPT — Bao et al., *Efficient Zero-Shot Detection… via Conditional Probability Curvature*, arXiv:2310.05130 (ICLR 2024). Code: https://github.com/baoguangsheng/fast-detect-gpt
- Binoculars — Hans et al., *Spotting LLMs With Binoculars*, arXiv:2401.12070 (ICML 2024). Code: https://github.com/ahans30/Binoculars
- DNA-GPT — Yang et al., *Divergent N-Gram Analysis for Training-Free Detection*, arXiv:2305.17359
- Ghostbuster — Verma et al., *Detecting Text Ghostwritten by Large Language Models*, arXiv:2305.15047 (NAACL 2024). Code: https://github.com/vivek3141/ghostbuster
- Watermark (green-list) — Kirchenbauer et al., *A Watermark for Large Language Models*, arXiv:2301.10226 (ICML 2023). Code: https://github.com/jwkirchenbauer/lm-watermarking
- Watermark reliability — Kirchenbauer et al., *On the Reliability of Watermarks for LLMs*, arXiv:2306.04634 (ICLR 2024)
- Watermark impossibility — Zhang et al., *Watermarks in the Sand*, arXiv:2311.04378 (ICML 2024)
- Watermark stealing — Jovanović et al., *Watermark Stealing in LLMs*, arXiv:2402.19361 (ICML 2024). Site: https://watermark-stealing.org
- Detection reliability / attacks — Sadasivan et al., *Can AI-Generated Text be Reliably Detected?*, arXiv:2303.11156 (TMLR). Code: https://github.com/vinusankars/Reliability-of-AI-text-detectors
- Paraphrase attack / DIPPER — Krishna et al., *Paraphrasing evades detectors of AI-generated text, but retrieval is an effective defense*, arXiv:2303.13408 (NeurIPS 2023)
- RAID benchmark — Dugan et al., *RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors*, arXiv:2405.07940 (ACL 2024). Site: https://raid-bench.xyz
- M4 benchmark — Wang et al., *M4: Multi-generator, Multi-domain, and Multi-lingual Black-Box MGT Detection*, arXiv:2305.14902. Code: https://github.com/mbzuai-nlp/M4
- LLM-DetectAIve — Abassy et al., arXiv:2408.04284

Models / detector implementations (Hugging Face):

- OpenAI GPT-2 detector (RoBERTa) — https://huggingface.co/openai-community/roberta-base-openai-detector
- Hello-SimpleAI ChatGPT detector (RoBERTa, HC3) — https://github.com/Hello-SimpleAI/chatgpt-comparison-detection
- desklib AI-text detector (DeBERTa-v3-large, trained on RAID) — https://huggingface.co/desklib/ai-text-detector-v1.01

*Note: the live RAID leaderboard (raid-bench.xyz) is a JS-rendered app and could not be scraped in this
session; the numbers above are from the RAID paper's tables (arXiv:2405.07940).*
