# BERT-family detectors for AI text: a skeptical assessment

Research for the `ai-humanizer-and-detection-test` project. Context: current detector is
bag-of-words (CountVectorizer/TF-IDF) + Naive Bayes / Logistic Regression, ~99% on held-out
data but collapses across domains (academic vs. creative) and across generator models. A friend
proposed switching to BERT. This document assesses that proposal against primary sources.

**Verdict up front (details below):** A fine-tuned BERT-family encoder is *strictly better* than
bag-of-words in-distribution and *somewhat* better out-of-distribution, because contextual
embeddings transfer further than token-count features. But it does **not fix the domain-shift /
cross-generator problem** — every independent benchmark shows encoder detectors collapse on unseen
generators and domains, and several papers show they latch onto the *same* shallow surface artifacts
(formatting, punctuation, whitespace) that a logistic regression can exploit. BERT moves the
overfitting; it does not remove it. Treat any "99%" claim as in-distribution unless proven otherwise.

---

## 1. How BERT-family detectors work, mechanically

A BERT-family detector is a **pretrained transformer encoder** (BERT, RoBERTa, DeBERTa, ELECTRA)
with a **single linear classification head** bolted on top, then fine-tuned end-to-end as a binary
human-vs-AI classifier.

**Architecture / training loop**
- Tokenize text → the encoder emits a contextual vector per token; the **[CLS] token's** final hidden
  state (or a mean/attention pool) is fed to a linear layer → 2 logits → softmax → cross-entropy.
- Trained with Hugging Face `Trainer` / `AutoModelForSequenceClassification`, typically 1–3 epochs,
  LR ~1e-5–5e-5, AdamW. This is ordinary supervised fine-tuning — nothing detection-specific.
- **Sequence-length limits matter.** BERT/RoBERTa truncate at **512 tokens**; DeBERTa-v3-large models
  (e.g. desklib) at **768**. Documents are usually chunked into segments; the classifier scores each
  chunk and the scores are averaged. This chunking is itself a source of artifact (see §4).

**What the pretrained representation buys over bag-of-words**
- **Contextual embeddings**: the same word gets different vectors by context, so the model can key on
  *usage patterns* rather than raw token counts. Bag-of-words cannot see word order at all.
- **Syntax and long-range structure**: attention captures clause structure, discourse connectives,
  paragraph-level flow, consistent tense/voice — the things people *think* distinguish AI prose.
- **Transfer**: pretraining on ~160 GB of text gives a rich prior, so far less labeled data is needed
  than to fit a bag-of-words model from scratch.
- **The catch**: the head is only as good as the *features the encoder happens to expose that correlate
  with the label in your training data*. If your positive class is one generator's output, the encoder
  will happily learn that generator's idiosyncrasies (and dataset formatting quirks) instead of "AI-ness."
  Contextual power does not imply domain-general "AI-ness" — see §3–4.

---

## 2. Concrete, real, open-source detectors

| Model / repo | Base model | Training data | Claimed performance | License | Size |
|---|---|---|---|---|---|
| `openai-community/roberta-base-openai-detector` ([card](https://huggingface.co/openai-community/roberta-base-openai-detector)) | RoBERTa-base | 1.5B GPT-2 outputs vs. WebText (5k+5k, 510-token) | **~95%** on **GPT-2 only** | MIT | 0.1B (125M) |
| `Hello-SimpleAI/chatgpt-detector-roberta` ([card](https://huggingface.co/Hello-SimpleAI/chatgpt-detector-roberta)) | RoBERTa-base | HC3 "answers" (human vs ChatGPT), full text + split sentences, **no held-out set** | none stated on card | unspecified on card | 125M |
| `desklib/ai-text-detector-v1.01` ([card](https://huggingface.co/desklib/ai-text-detector-v1.01)) | `microsoft/deberta-v3-large` | `liamdugan/raid` (~8M rows) | "leads the RAID benchmark" — **no numbers on card** (self-reported) | MIT | 0.4B (~435M) |
| **ArguGPT** ([paper](https://arxiv.org/abs/2304.07666), [repo](https://github.com/huhailinguist/ArguGPT)) | RoBERTa | 4,038 essays from 7 GPT models + matched human essays (in-class/TOEFL/GRE) | **>90%** in-domain (essay + sentence); humans 61–67% | check repo | 125M |
| **RADAR** (in RAID paper) | RoBERTa, adversarially trained (paraphrase-aware) | RAID | most attack-robust of the trained detectors tested | see paper | 125M+ |
| **Binoculars** ([paper](https://arxiv.org/abs/2401.12070)) | 2 frozen pretrained LMs (perplexity ratio) | **none (zero-shot)** | >90% at 0.01% FPR | see repo | 2× LLM |
| **DetectGPT** ([paper](https://arxiv.org/abs/2301.11305)) | curvature of a single LM's log-probs | **none (zero-shot)** | 0.95 AUROC (vs 0.81 baseline) on 20B GPT-NeoX | see repo | 1× LLM |

**Real vs. demo / marketing:**
- The first four are **real, downloadable, runnable checkpoints**. Binoculars / DetectGPT / Fast-DetectGPT
  are real methods but need access to model log-probs (see caveats).
- `desklib`'s *web* "AI Content Detector" is a product page with only vague claims ("highly accurate for
  academic content") and **no reproducible numbers** — treat the leaderboard claim as self-reported.
- The OpenAI card is explicit that its ~95% is **GPT-2-specific** and warns it "may be inaccurate on
  ChatGPT text" and must **not** be used for academic-misconduct allegations. Do not read its "95%" as
  a general AI-text detector.
- The `Hello-SimpleAI` card ships **no accuracy number and no held-out split** — you cannot verify its
  generalization from the card.

---

## 3. The critical question: do they generalize? Mostly no.

This is where the "BERT fixes it" story dies. The hard evidence is consistent across independent
benchmarks: encoder detectors are near-perfect in-distribution and fall to **near-random or worse**
when the generator or domain changes.

### 3a. M4 (multi-generator, multi-domain) — arXiv:2305.14902
6 generators, 7 domains, 7 languages, ~147,895 parallel human–machine pairs.

| Setting (RoBERTa detector) | Accuracy |
|---|---|
| In-domain: arXiv | **100%** |
| In-domain: Wikipedia / WikiHow | 99.7% |
| In-domain: PeerRead | 98.0% |
| Wikipedia → **Reddit** (unseen domain) | **48.7%** (≈ random) |
| Wikipedia → WikiHow | 48.2% |
| Wikipedia → PeerRead | 60.7% |
| arXiv → PeerRead | 52.4% |

Cross-generator (same domain) is worse: with BLOOMz text, accuracy is **≤50%** for most pairs
(machine text misclassified as *human*). Human baselines: 0.72–0.77; an in-domain XLM-R detector
hits 0.996–1.000. **The gap is the domain shift, not the architecture.**

### 3b. RAID (ACL 2024) — arXiv:2405.07940
11 generators, 8 domains, 11 adversarial attacks, 4 decoding strategies, 6M+ generations.

- Detectors claiming **99%+** accuracy "do not hold up under stress testing"; they are "easily fooled
  by adversarial attacks, variations in sampling strategies, repetition penalties, and unseen
  generative models."
- **RoBERTa-GPT2 detectors: ~98.6%** accuracy on the five domains generated by **GPT-2**, but
  **"rarely beyond 60%"** on the *same domains* from other generators.
- Accuracy at 5% FPR on **unseen closed chat models**: RoBERTa-base (GPT2) **70.9% / 41.7%**
  (greedy/sampling); RoBERTa-large **61.4% / 34.7%**; under sampling **+ repetition penalty**,
  RoBERTa-large falls to **~19.5%**.
- Worst single attack (homoglyph): RoBERTa-large **56.7% → 21.3%**.
- Note the counterintuitive result: a T5 **paraphrase** sometimes *raised* RoBERTa-GPT2 accuracy
  (56.7→72.9), because the paraphrases drifted back toward its training distribution — a symptom of
  distribution overfitting, not robustness.

### 3c. RAID shared task — arXiv:2501.08913
9 teams, 23 submissions. Winners hit **>99% accuracy at 5% FPR** — but the task restricted evaluation
to **domains and models seen during training**. The near-perfect numbers therefore say *nothing* about
unseen generators. This is the single most important caveat when someone quotes "99% on RAID."

### 3d. MGTBench — arXiv:2303.14822
Paraphrasing, random spacing, and adversarial perturbations "significantly diminish detection
effectiveness." M4GT-Bench (arXiv:2402.11175): "obtaining good performance … usually requires access to
training data from the same domain and generators."

### 3e. Theoretical ceiling — Sadasivan et al., "Can AI-Generated Text be Reliably Detected?" arXiv:2303.11156
- Theorem: `AUROC(D) ≤ 1/2 + TV(M,H) − TV(M,H)²/2`, where TV is the total-variation distance between
  human and machine text distributions. AUROC > 0.9 requires TV > 0.5; if TV < 0.2, *the best possible
  detector* scores below AUROC 0.7. As generators close the gap, detection is fundamentally bounded.
- **Recursive paraphrasing attack** numbers (TPR @ 1% FPR):
  - RoBERTa-large detector: **100% → 60%** (worst-case paraphrase selection: →80%).
  - DetectGPT: AUROC **96.5% → 25.2%**.
  - Soft watermark: **99.3% → 9.7%**.
- A "spoofing" attack turns the watermarked signal into AUROC **99.8% → 1.3%**.

### 3f. Paraphrase / humanizer attacks (directly relevant to this project)
- **DIPPER** (Krishna et al., arXiv:2303.13408): drops DetectGPT from **70.3% → 4.6%** detection at 1%
  FPR; evades GPTZero and OpenAI's classifier. (Their retrieval defense is the one bright spot:
  80–97% detection of paraphrased generations.)
- **Adversarial Paraphrasing** (arXiv:2506.07001): average **T@1%F reduction of 87.88%**;
  Fast-DetectGPT **−98.96%**, RADAR **−64.49%**. A *plain* paraphrase sometimes *increased* detection —
  the attack is what matters.
- **RAFT** (arXiv:2410.03658): grammar-error-free black-box attack that "compromises detectors by up to
  99%" and transfers across source models.
- **Style-shifting with DPO** (arXiv:2505.24523): Mage **0.76 → 0.40** on XSUM, **0.77 → 0.49** on
  arXiv; 5–35-point drops across detectors.

### 3g. Bias / false positives (a generalization failure of its own kind)
Liang et al. (arXiv:2304.02819) tested **7 detectors including OpenAI's RoBERTa detector**: average
**false-positive rate 61.22% on non-native (TOEFL) essays vs. 5.19% on native (US 8th-grade) essays**;
97.8% of TOEFL essays flagged by at least one detector. A prompt to "enhance the word choices to sound
more like a native speaker" cut the FPR from 61.22% → 11.77%. The model learned *register/style*, not
authorship — exactly the domain-shift failure you already observe, reproduced in a BERT detector.

### 3h. Independent tool audits
Weber-Wulff et al. (arXiv:2306.15666): 14 tools including Turnitin and PlagiarismCheck were
"neither accurate nor reliable," with a systematic bias toward labeling text **human-written**;
obfuscation and translation "significantly worsen" performance. DetectRL (arXiv:2410.23746):
SOTA detectors "still underperformed" on realistic data (human revisions, spelling noise, varied prompts).

---

## 4. *Why* they collapse: they learn shallow artifacts, not "AI-ness"

The most damaging evidence for the BERT proposal is that encoder detectors largely key on the same
superficial cues your bag-of-words model does — and exploit them *more* efficiently.

- **Voznyuk & Grabovoy, "Measuring Artifact Reliance in Machine-Generated Text Detectors"**
  (arXiv:2610.13583, EMNLP 2026 DocInsights):
  - A plain **logistic regression on 27 superficial features** reaches **0.951–0.997 macro-F1**, and on
    three arXiv subsets **beats every neural detector** evaluated.
  - The dominant cue is a **PDF-extraction artifact**: human texts keep line breaks, generated texts are
    one unbroken block. That one cue plus three formatting features separates the classes at
    **0.996 AUC**.
  - **Format counterfactuals** (re-wrapping a machine abstract *without changing a word*) **reverse
    20–27%** of a public detector's correct decisions.
  - Normalizing formatting shrinks the generalization gap **0.32 → 0.22** and lifts out-of-domain
    macro-F1 **0.33 → 0.65**.
- **"Shortcut-Controlled Evaluation for AI-Generated Text Detection"** (EMNLP 2026, DOI
  10.18653/2026.emnlp-main.2177): a logistic regression using **only surface cues** (formatting, style,
  word choice) classifies well "without any semantic signal," and detector performance **drops once
  those cues are removed** — i.e. current benchmarks reward shortcuts.
- **Stylometry** (Kumarage et al., arXiv:2303.03697): surface stylometric features are competitive and
  best used *augmenting* PLM detectors — again, the signal is largely surface-level.

**Implication for your project:** your bag-of-words model is not "worse because it's shallow." It is
shallow, and so are the BERT detectors on the same data. BERT adds contextual features, but when the
label correlates with formatting/generator quirks, BERT will encode those quirks too — and generalize
no better, sometimes worse (more capacity → more overfitting to the training distribution).

---

## 5. Is it worth it? Data, compute, and the honest verdict

**What a proper BERT detector costs to train**
- *Data*: to have any chance at cross-domain/cross-generator robustness you need **multi-generator,
  multi-domain, attack-augmented** data — i.e. something like RAID (~10M docs, 11 generators, 11 attacks)
  or M4/M4GT-Bench. A single-generator, single-domain set (like a ChatGPT-only 10k set) will reproduce
  the exact overfitting you already have.
- *Compute*: fine-tuning **RoBERTa-base / DeBERTa-v3-base** is cheap — a few GPU-hours on one consumer
  GPU. **DeBERTa-v3-large** (~435M) needs more memory/longer. Inference at 512–768 tokens is fine.
  So compute is *not* the bottleneck. **Data diversity and adversarial augmentation are.**
- *Reality check*: even with that data, the best RAID-trained models fall to **<50–70%** on truly unseen
  generators and to **~20%** under sampling + repetition penalty.

**Would it beat your current model on domain shift?**
- Marginally, in a controlled setup, if — and only if — you train on genuinely diverse generators *and*
  domains *and* normalize artifacts (strip line breaks/formatting). The artifact-normalization result
  (OOD F1 0.33 → 0.65) suggests **data cleaning may help your current model almost as much as switching
  to BERT**, and is far cheaper.
- It will **not** deliver the ~99% you see in-distribution to new generators. That number is a property
  of *matched* train/test distributions, not of the architecture.

**Cheaper things to try first, before committing to BERT**
1. **Fix the data pipeline.** Strip/normalize formatting (line breaks, whitespace, bullets) and re-measure.
   A surprising share of your "signal" may be formatting, not prose.
2. **Cross-generator / cross-domain eval harness.** Split by *generator* and by *domain*, not randomly.
   Report in-distribution vs. out-of-distribution separately. You likely already have this (your CSVs are
   per-generator: Sol INSTANT / Astra HIGH / Luna MEDIUM, and per-domain: scientific vs. WritingPrompts).
3. **Baselines**: TF-IDF + linear SVM, and a logistic regression on ~20–30 surface features (length,
   punctuation rates, line-break stats, type-token ratio). If the surface-feature LR rivals BERT, you've
   confirmed the shortcut hypothesis.
4. **Then**, if you still want it, fine-tune `roberta-base` or `desklib/ai-text-detector-v1.01`
   (DeBERTa-v3-large) on the *diverse* set and compare OOD numbers head-to-head.

**Bottom line:** BERT is a reasonable, cheap upgrade for *in-distribution* accuracy and a modest help
out-of-distribution, but it is **not a fix for domain shift** and it does **not** escape the
shallow-artifact problem — evidence suggests it may exploit the same artifacts more aggressively. The
domain-generalization problem is a **data-distribution and evaluation problem**, not an architecture
problem. Spend the effort on diverse, artifact-normalized data and a generator/domain-disjoint eval
before spending it on a bigger encoder.

---

## Sources

**Papers / benchmarks (primary)**
- RAID: Dugan et al., "RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors," ACL 2024 — https://arxiv.org/abs/2405.07940 · https://aclanthology.org/2024.acl-long.674/ · leaderboard https://raid-bench.xyz/
- RAID Shared Task results — https://arxiv.org/abs/2501.08913
- M4: Wang et al., "M4: Multi-generator, Multi-domain, Multi-lingual … Machine-Generated Text Detection," EACL 2024 — https://arxiv.org/abs/2305.14902
- M4GT-Bench: Wang et al., ACL 2024 — https://arxiv.org/abs/2402.11175
- MGTBench: He et al. — https://arxiv.org/abs/2303.14822
- Sadasivan et al., "Can AI-Generated Text be Reliably Detected?" TMLR — https://arxiv.org/abs/2303.11156
- Krishna et al., "Paraphrasing evades detectors of AI-generated text, but retrieval is an effective defense," NeurIPS 2023 — https://arxiv.org/abs/2303.13408
- "Adversarial Paraphrasing: A Universal Attack for Humanizing AI-Generated Text" — https://arxiv.org/abs/2506.07001
- "RAFT: Realistic Attacks to Fool Text Detectors," EMNLP 2024 — https://arxiv.org/abs/2410.03658
- "Stress-testing Machine Generated Text Detection …," Findings of ACL 2025 — https://arxiv.org/abs/2505.24523
- Liang et al., "GPT detectors are biased against non-native English writers," Patterns 2023 — https://arxiv.org/abs/2304.02819
- Weber-Wulff et al., "Testing of detection tools for AI-generated text," 2023 — https://arxiv.org/abs/2306.15666
- Voznyuk & Grabovoy, "Measuring Artifact Reliance in Machine-Generated Text Detectors," EMNLP 2026 DocInsights — https://arxiv.org/abs/2610.13583
- "Shortcut-Controlled Evaluation for AI-Generated Text Detection," EMNLP 2026 — https://doi.org/10.18653/2026.emnlp-main.2177
- Kumarage et al., "Stylometric Detection of AI-Generated Text in Twitter Timelines" — https://arxiv.org/abs/2303.03697
- DetectRL: NeurIPS 2024 D&B — https://arxiv.org/abs/2410.23746
- "Robust Detection of LLM-Generated Text: A Comparative Analysis" — https://arxiv.org/abs/2411.06248
- Surveys: https://arxiv.org/abs/2310.14724 · https://arxiv.org/abs/2310.15654 · https://arxiv.org/abs/2303.07205
- DetectGPT: Mitchell et al., ICML 2023 — https://arxiv.org/abs/2301.11305
- Binoculars: Hans et al., ICML 2024 — https://arxiv.org/abs/2401.12070
- ArguGPT: Liu et al. — https://arxiv.org/abs/2304.07666 · https://github.com/huhailinguist/ArguGPT
- HC3: Guo et al., "How Close is ChatGPT to Human Experts?" — https://arxiv.org/abs/2301.07597

**Models / cards**
- https://huggingface.co/openai-community/roberta-base-openai-detector (MIT, RoBERTa-base)
- https://huggingface.co/Hello-SimpleAI/chatgpt-detector-roberta (RoBERTa-base; no license/accuracy stated)
- https://huggingface.co/desklib/ai-text-detector-v1.01 (MIT, DeBERTa-v3-large, RAID-trained; self-reported)
- https://github.com/Hello-SimpleAI/chatgpt-comparison-detection
- https://github.com/liamdugan/raid
