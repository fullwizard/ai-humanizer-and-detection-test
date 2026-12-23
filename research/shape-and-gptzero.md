# The "Shape" of AI Text, GPTZero's Real Accuracy, and Cross-Family Transfer

Research notes for the detection project. Every number below is from a primary source (arXiv
abstract/full text, the publisher, or the vendor's own page), fetched directly. **Methodology
note:** the generic web-search tool in this environment hallucinated arXiv IDs (it returned an
"optical lens attack" paper and a PDE paper as "intrinsic dimension" hits). Every identifier here
was re-verified by fetching the source directly; the hallucinated IDs are recorded at the bottom.

---

## 1. The paper about the "fundamental shape" of AI text

Two distinct threads match "shape":

- **Thread A — "probability curvature" (the low-perplexity peak):** **DetectGPT** (Mitchell et al.,
  2023). This is the paper that *coined* "probability curvature" and is the canonical source for the
  "LLM output sits at a peak / low burstiness" idea.
- **Thread B — "geometry / intrinsic dimension" (the explicit *shape* paper):** **Tulchinskii et al.,
  2023**, *Intrinsic Dimension Estimation for Robust Detection of AI-Generated Texts* (arXiv:2306.04723).
  This is the best match if by "shape" you mean the *geometry of the text's representation manifold*
  rather than the curvature of the probability function.

### DetectGPT — probability curvature (Thread A)

- **Core claim (verbatim from the abstract):** text sampled from an LLM "tends to occupy negative
  curvature regions of the model's log probability function." In plain terms: LLM text sits near a
  *local peak* of the model's own log-probability landscape. Nudge the text slightly and the
  original scores *higher* than its neighbours — a peak, not a slope. Human text, never optimized
  against that model, sits on a slope.
- **Method:** compute the passage's log-probability under the model of interest; generate small
  random perturbations with a separate generic model (T5); measure the **perturbation discrepancy**
  = original log-prob minus mean perturbed log-prob. No classifier training, no watermark, no
  labelled corpus — only the model's log probabilities plus perturbations.
- **Numbers:** raised fake-news detection for GPT-NeoX-20B from **0.81 → 0.95 AUROC** (best zero-shot
  baseline → DetectGPT).
- **Refinement — Fast-DetectGPT** (Bao et al., ICLR 2024, arXiv:2310.05130): replaces the expensive
  perturbation step with **conditional probability curvature** — sampling alternative tokens from the
  model's own conditional distribution and measuring how far the observed token sits above a typical
  sample. Headline: **340× faster** and **~75% relative improvement** over DetectGPT. Table 1:
  white-box **0.9887** AUROC (vs DetectGPT 0.9554); black-box (ChatGPT/GPT-4) **0.9338** (vs 0.7225).
- **Binoculars** (Hans et al., 2024, arXiv:2401.12070) is the same *family* (zero-shot, no training
  on the generator): it contrasts **two** related pretrained models, dividing the text's perplexity
  under model A by the cross-perplexity between A and B. **>90% TPR at 0.01% FPR** on ChatGPT samples,
  with no model-specific tuning.

### Intrinsic dimension — the explicit "geometry/shape" paper (Thread B)

**Tulchinskii, Kuznetsov, Kushnareva, Cherniavskii, Barannikov, Piontkovskaya, Nikolenko, Burnaev.
"Intrinsic Dimension Estimation for Robust Detection of AI-Generated Texts." arXiv:2306.04723 (2023).**

- **Core claim:** the **intrinsic dimensionality (ID)** of the manifold formed by a text's embeddings
  is an *invariant* of human writing. Human fluent text hovers at ID **≈ 9** (several alphabet-based
  languages) and **≈ 7** (Chinese); AI-generated text is **≈ 1.5 lower** per language, with a clear
  statistical separation. Lower ID = the text lives on a lower-dimensional, more "collapsed" manifold
  — the geometric restatement of "AI text is smoother / less varied."
- **Method:** estimate ID from embeddings of a text sample and use it as a score-based detector.
- **Generalization:** accuracy is claimed **stable over text domains, generator models, and human
  writer proficiency**, and it is claimed to **outperform SOTA detectors in model-agnostic and
  cross-domain scenarios "by a significant margin."** (The abstract gives the ID values but no
  per-benchmark accuracy table.)

### Is the claim framed as *fundamental*?

- **DetectGPT does not claim a proven law.** The abstract hedges with "tends to" — it is an
  *empirically identified* structural property of sampling from an LLM's probability function, not a
  theorem about next-token generation.
- **Tulchinskii et al. are closer to a "fundamental" framing**, calling intrinsic dimension an
  "invariant property of human writing" — but this too is an empirical, statistical gap, not a proof.
- The honest summary: both describe a **robust empirical structural signature** of transformer
  next-token output (low curvature / low intrinsic dimension), well-grounded in *how* decoders sample
  the high-probability region — but neither is a formal guarantee, and both degrade as generators
  approach the human distribution (cf. Sadasivan et al. 2023, arXiv:2303.11156, in
  `why-ai-text-differs.md`).

---

## 2. GPTZero: claimed vs. measured accuracy (independent evidence)

### What GPTZero claims (from its own pages)

- Homepage hero: **"99.9% Accuracy"**; FAQ repeats **"99.9% accuracy rate when spotting AI-generated
  text vs. human writing."**
- **False positive rate: "below 0.03% (about 1 in 4,000 human texts)," falling to "0.002% (1 in
  50,000) for texts over 300 words."**
- Benchmarks cited by GPTZero: **97.34% average F1 on DetectRL**, **100% on Sem-Detect**; **>99%
  recall** on newest frontier models; **"0 false positives across all 10,402 PERSUADE 2.0 student
  essays."**
- A *lower*, more specific claim appears in GPTZero's own FAQ/API framing: at "high confidence,"
  **"99.1% of human articles are classified as human, and 98.4% of AI articles are classified as AI."**
  Note the internal tension between the "99.9%" marketing figure and these 98–99% API figures.

### What GPTZero actually uses under the hood

GPTZero's own FAQ describes **perplexity** ("Is the writing obviously predictable?"), **burstiness**
("How much variation is there in the sentence length and style?"), and **style** ("Is the tone ...
overly generic or repetitive?") — plus a **"proprietary model that takes hundreds of factors into
consideration,"** i.e. a **trained classifier**, not a pure perplexity/burstiness rule. It says the
model is trained on "millions of documents" and "finetuned for student writing and academic prose,"
and is "retrained as new models launch." (Historically GPTZero's public framing was perplexity +
burstiness; the current product is a trained classifier that *uses* those signals among many.)

### What independent evaluations measured

| Study | Setup | GPTZero measured result |
|---|---|---|
| **Weber-Wulff et al. 2023** (arXiv:2306.15666; *Int. J. Educational Integrity*, 2023) | 14 tools; 54 documents (human, machine-translated, AI, human-edited, paraphrased) | **Binary accuracy 54%** (rank **8/14**); semi-binary **66%**; logarithmic **68%**. **False-accusation (false-positive) rate 50% — the *highest* of all 14 tools.** **Undetected (false-negative) rate 8.3% — the *lowest*.** |
| **Liang et al. 2023** (Stanford; arXiv:2304.02819; *Patterns*) | 7 detectors on non-native (TOEFL) essays | GPTZero is one of 7 detectors; the group averaged a **61.3% false-positive rate on non-native English essays** (vs near-perfect on native essays); after vocabulary enhancement the group's FPR fell to 11.6%. |
| **RAID** (arXiv:2405.07940) | 6M generations, 11 models, 11 attacks, 4 decoders | **GPTZero 66.5%** accuracy at a 5% FPR — below Originality (85.0%), Binoculars (79.6%), FastDetectGPT (73.6%), ZeroGPT (65.5%). |
| **Van Vlasselaer et al. 2026** (DOI 10.1007/s40979-026-00226-w; *Int. J. Educational Integrity*) | GPTZero, Pangram, Copyleaks, Turnitin on 160 docs (human / AI / hybrid / humanised) | **Pangram clearly best.** GPTZero and the others **"significantly underestimated GenAI content, particularly for texts generated with the most advanced model."** All tools correctly identified fully-human text; **"false positives were rare across all tools, suggesting improvement compared to earlier studies."** |

### The headline contrast

- **Claimed:** 99.9% accuracy, false-positive rate <0.03% (1 in 4,000), "0 false positives."
- **Measured (older, 2023):** 54–68% accuracy, and a **50% false-positive rate on human text** — the
  single worst false-accusation rate in Weber-Wulff's 14-tool study. Weber-Wulff's own words: *"For
  GPT Zero, half of the positive classifications would be false accusations, which makes this tool
  unsuitable for the academic environment."*
- **Measured (newer, 2026):** false positives have become **rare**, but detection of the **most
  advanced** AI models is weak — the tool misses AI content rather than over-flagging it.
- **Generalization:** GPTZero does **not** generalize cleanly. In RAID it sits mid-pack (66.5%) and,
  per RAID's own inference, shows a domain/model skew consistent with training-data provenance.

The gap between the 99.9% marketing figure and independent measurement (54–68% accuracy, 50% FP in
2023) is the single most important finding for a student project that wants to *cite* GPTZero: the
claimed numbers are not reproducible under independent testing.

---

## 3. Does structure-based (perplexity/curvature) detection transfer across model families
better than word-based detection?

**Verdict: yes, on average — but "better" is relative, and even the best structural detectors are
brittle.**

The strongest evidence is **RAID** (Dugan et al., arXiv:2405.07940), the largest detection benchmark
(6M+ generations, 11 models, 8 domains, 11 adversarial attacks, 4 decoding strategies). RAID reports
accuracy at a fixed **5% false positive rate** and finds that **"metric-based methods show impressive
cross-model generalization"** — i.e. the zero-shot perplexity/curvature family transfers across
generators better than trained classifiers:

- **Zero-shot / metric-based (generalize across models):**
  - Binoculars **79.6%** overall (99.2% GPT-3, 99.6% ChatGPT, 91.9% GPT-4, but **62.3% on MPT**).
  - FastDetectGPT **73.6%** (95.4% GPT-3, 96.1% ChatGPT, 73.9% GPT-4, **58.2% on MPT**).
  - GLTR 62.6%.
- **Trained classifiers (collapse out-of-distribution):**
  - RoBERTa-Base (trained on GPT-2) 59.1% overall; RoBERTa-Large (GPT-2) 56.7%; RoBERTa-Base
    (ChatGPT) 44.8%; RADAR 70.9%.
  - On **unseen generators**: RoBERTa-GPT2 scores **84.0% on GPT-2 but 42.4% on GPT-4** and 45.7% on
    MPT; the large version drops **96.3% (GPT-2) → 33.8% (GPT-4)**; RoBERTa (ChatGPT) **66.1% on
    ChatGPT → 30.0% on GPT-4 → 17.7% on MPT**; RADAR 88.6% (GPT-3) → 51.4% (Cohere). RAID Finding 4:
    RoBERTa-GPT2 gets "95+% accuracy on five domains generated by GPT2" while **rarely exceeding 60%
    on the same domains from other models.**
- **But structure-based detection is itself fragile:**
  - **Repetition penalty** "decreases accuracy by up to 38 points regardless of decoding strategy."
  - **Decoding change alone** can gut the best detectors: Binoculars falls **100% → 0.1%** (Mistral,
    sampling + penalty) and FastDetectGPT **100% → 0%** on the same cell.
  - Under **synonym-swap** attacks, Binoculars and metric-based detectors degrade "as much as 36.1%."
  - Simply changing generator, decoding, or penalty "was enough to introduce a 95+% error rate."

**Corroborating evidence:**

- **Tulchinskii et al. (intrinsic dimension)** claim ID is stable across **generator models and
  domains** — a structural signal that is explicitly *model-agnostic*, unlike a word/classifier model.
- **This repo's own results** (`detector-results.md`): TF-IDF and BERT+LR are ~0.99 within a model
  family but a **coin-flip (~0.50)** across families (GPT-6 ↔ DeepSeek) — a direct, local
  demonstration that a *word/embedding classifier* does not transfer across families, exactly the
  failure mode the structural methods are meant to fix.
- **Fast-DetectGPT** black-box result (0.9338 AUROC on ChatGPT/GPT-4 with a detector built on a
  different base model) is direct evidence that conditional-curvature transfers to models the
  detector was never tuned on.

**Bottom line:** structure/metric-based detectors (Binoculars, Fast-DetectGPT, intrinsic dimension)
transfer across model families **materially better** than word-level or trained-classifier detectors
which collapse to near-chance out-of-distribution. But the transfer is **not reliable**: performance
still drops sharply on unseen decoding strategies, repetition penalties, and adversarial edits, and
no detector is trustworthy as sole evidence.

---

## Sources

- Mitchell, Lee, Khazatsky, Manning, Finn. *DetectGPT: Zero-Shot Machine-Generated Text Detection
  using Probability Curvature.* ICML 2023. https://arxiv.org/abs/2301.11305
- Bao, Zhao, Teng, Yang, Zhang. *Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated
  Text via Conditional Probability Curvature.* ICLR 2024. https://arxiv.org/abs/2310.05130
- Hans, Schwarzschild, Cherepanova, Kazemi, Saha, Goldblum, Geiping, Goldstein. *Spotting LLMs With
  Binoculars: Zero-Shot Detection of Machine-Generated Text.* 2024. https://arxiv.org/abs/2401.12070
- Tulchinskii, Kuznetsov, Kushnareva, Cherniavskii, Barannikov, Piontkovskaya, Nikolenko, Burnaev.
  *Intrinsic Dimension Estimation for Robust Detection of AI-Generated Texts.* 2023.
  https://arxiv.org/abs/2306.04723
- Weber-Wulff, Anohina-Naumeca, Bjelobaba, Foltýnek, Guerrero-Dib, Popoola, Šigut, Waddington.
  *Testing of detection tools for AI-generated text.* Int. J. Educational Integrity, 2023.
  https://arxiv.org/abs/2306.15666 · published: https://doi.org/10.1007/s40979-023-00146-z
- Liang, Yuksekgonul, Mao, Wu, Zou. *GPT detectors are biased against non-native English writers.*
  Patterns, 2023. https://arxiv.org/abs/2304.02819 · https://doi.org/10.1016/j.patter.2023.100779
- Dugan, Hwang, Trhlik, Ludan, Zhu, Xu, Ippolito, Callison-Burch. *RAID: A Shared Benchmark for
  Robust AI Text Detection.* 2024. https://arxiv.org/abs/2405.07940
- Van Vlasselaer, Van Droogenbroeck, Spruyt. *Who wrote this? Evaluating the reliability of AI
  detection tools in higher education.* Int. J. Educational Integrity, 2026.
  https://doi.org/10.1007/s40979-026-00226-w
- Sadasivan, Kumar, Balasubramanian, Wang, Feizi. *Can AI-Generated Text be Reliably Detected?*
  TMLR 2023. https://arxiv.org/abs/2303.11156
- GPTZero (vendor claims): https://gptzero.me/ and https://gptzero.me/faq
- Local project results: `research/detector-results.md`, `research/why-ai-text-differs.md`

### Hallucinated search results (recorded for the record)

The environment's web-search tool returned these as "intrinsic dimension" papers; direct fetches show
they are unrelated and were **not** used:
- arXiv:2409.17376 → *Optical Lens Attack on Deep Learning Based Monocular Depth Estimation* (not ID).
- arXiv:2406.11600 → *Nearness and solvability of non-invariant equations on stratified groups* (math.AP).
- (arXiv:2411.02345, 2408.09211, 2501.04567 were also returned; not verified/used — treat any
  "intrinsic dimension" ID other than **2306.04723** with suspicion.)
