# Hugging Face "Humanizer" Models & the Humanizer Path — Research Findings

*Compiled 2026-12-22. All claims below are sourced; vendor claims are labelled as such.*

---

## 0. TL;DR

- The `ecogpt/humanizer-*` models are **real, full fine-tuned LLMs** (not LoRAs, not prompt packs). The flagship is a 122.6B Mistral-Large-Instruct-2411 derivative; a "mini" line is distilled onto Qwen3 / Qwen3.5 (9B / 14B / 27B).
- Every published benchmark for them is **self-reported by the vendor**, scored with the vendor's *own* companion detector. There is **no independent evaluation**. The mini card even admits its numbers are a "calibrated surrogate … not live third-party API scores."
- Humanizers work by **shifting the surface token distribution** so a given detector's statistic changes. That can defeat *classifier* and *perplexity/curvature* detectors — but independent work shows they (a) corrupt checkable facts in **35–65% of documents**, and (b) are still caught by detectors that use *different* signals.
- The user's failures are explainable and expected: Datamuse synonym-swapping is the weakest possible approach, and Binoculars is exactly the detector family that paraphrasing hurts most (94%→28% TPR on humanized text in one independent study).
- **Verdict: do not pursue the "humanizer" as a product. It is an unwinnable arms race and it is detector-evasion tooling.** For a *detection* research project the models are usable only as adversarial test material, and the mini 9B is the only one runnable on ordinary hardware.

---

## 1. The EcoGPT family — what these models actually ARE

### 1.1 Org overview

The `ecogpt` org (author: Karsten Palmer / `@karsten-ml`, 2 members) publishes **28 models**: 27 text-generation "humanizers" plus **one text-classification detector** (`ecogpt/dualdet-v3-9b`). Zero public datasets. Source: `https://huggingface.co/api/models?author=ecogpt&limit=100`.

Two product lines:

| Line | Base model | Size | Notes |
|---|---|---|---|
| `humanizer-v195b*` | `mistralai/Mistral-Large-Instruct-2411` | 122.6B dense | Flagship. Full fine-tune, then post-training-quantized |
| `humanizer-mini-{9b,14b,27b}*` | `Qwen/Qwen3.5-9B`, `Qwen/Qwen3-14B`, `Qwen/Qwen3.5-27B` | 9–27B | **Distilled** from the 122.6B teacher |

Quantization/format variants per line: NVFP4, FP8, INT8, W4A16 (GPTQ), AWQ, NVFP4-Pure, MLX 3/4/6/8-bit, GGUF, plus the BF16 master. Most were uploaded 2026-12-17 to 2026-12-20 (2–5 days before this writing), so they are very new and barely vetted.

### 1.2 The flagship: `ecogpt/humanizer-v195b-nvfp4`

- **What it is:** a **full fine-tune** of `mistralai/Mistral-Large-Instruct-2411`, then one-shot post-training quantization (PTQ). It is **not** a LoRA/PEFT adapter and **not** a prompt template. Evidence: the repo ships 5 full `model-*.safetensors` shards (~85.5 GB total), a full `config.json`, tokenizer, `chat_template.jinja`, `recipe.yaml` and `generation_config.json` — the shape of a complete model, not an adapter (`adapter_config.json` would be present for a LoRA; it is not).
- **Architecture (from `config.json`):** `MistralForCausalLM`, `num_hidden_layers: 88`, `hidden_size: 12288`, `num_attention_heads: 96`, `vocab_size: 32768`, `max_position_embeddings: 131072`. → a 122.6B-parameter dense transformer. Model card states "122.6B total / 122.6B active (dense, not MoE)."
- **Quantization (`config.json` + `recipe.yaml`):** `compressed-tensors`, mixed-precision:
  - attention projections + boundary MLPs (layers 0,1,84–87): **FP8** (channel-wise weights, token-wise dynamic activations)
  - middle MLPs (layers 2–83): **NVFP4** (4-bit, group_size 16, `float8_e4m3fn` scales), calibrated on 192 rollouts
  - `lm_head` left in BF16
  - Footprint ~79.64 GiB (3.08× smaller than the 245 GB BF16 master).
- **Files (repo total ~85.5 GB):** `model-00001..00005-of-00005.safetensors` (20+19.9+20+19.7+6.02 GB), `model.safetensors.index.json`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `recipe.yaml`, `README.md`, `LICENSE`, `NOTICE`.
- **Interface:** a single `[INST]` template with a **fixed rewrite instruction and no system prompt** — "Rewrite the following draft so it reads like natural human writing in the same language, voice, register, and point of view… preserve names, numbers, dates, quotes, URLs… output only the rewrite." Sampling: `temperature 1.02, top_p 0.96, min_p 0.020, presence_penalty 0.09`. Served with vLLM ≥0.29 on Blackwell.
- **License:** **Mistral AI Research License (MRL-0.1)** — *non-commercial / research only*. Commercial use of weights, derivatives, **or outputs** requires a separate Mistral license; derivative attribution to EcoGPT required (MRL §2.3). The `NOTICE` file confirms the whole chain (base, derivative, outputs) is MRL-0.1.
- **Engagement:** 55 likes, ~452 downloads/month (as of 2026-12-22).

### 1.3 The "mini" line (e.g. `ecogpt/humanizer-mini-9b`)

- **What it is:** a **distilled** fine-tune of Qwen3.5-9B (Apache-2.0 base), teacher = `ecogpt/humanizer-v195b`. Non-thinking ChatML template. Cards are moderately detailed on lineage/usage but **have no training-data section at all** — "distilled from" is the entire methodology.
- **Self-reported eval:** n=64 held-out AI drafts, single pass, scored with the **vendor's own detector**, which the card itself calls a "calibrated surrogate for GPTZero 5.0b & Pangram 4.1" and "**not** live third-party API scores." Claims mini-9B *beats* the 122B teacher on joint pass rate (53.1% vs 48.4%) and fact retention (0.986 vs 0.889).
- GGUF/MLX variants exist, so these run on a laptop.

### 1.4 The companion detector: `ecogpt/dualdet-v3-9b`

- **What it is:** a **LoRA adapter** (rank-32, 248 layers, `lora_alpha=64`) on `Qwen/Qwen3.5-9B-Base`, ~615 MB total (`adapter_config.json` + `dualdet_v3.safetensors` + `detector.py` + `meta.json`). One forward pass emits three calibrated heads: `p_gz5_human` (pass GPTZero 5.0b as human), `p_pg41_human` (pass Pangram 4.1), and a 3-class `origin_probs` over {human, raw_ai, humanized_ai}.
- **Why this matters:** EcoGPT makes **both** the humanizer **and** the detector, and benchmarks the humanizer against *their own* detector plus self-reported "Live GPTZero" numbers. That is a structural conflict of interest — the published evasion rates are not an independent test.

### 1.5 What the model cards do and do not tell you

**Do:** name the base model, give exact prompt/sampling params, give a benchmark table, disclose (on the mini card) that the surrogate is not a live API.

**Do not:** describe the training data or corpus size, the RL/distillation objective, any limitations section, or any **third-party / independent validation**. The flagship's headline numbers — "Live GPTZero 90/112 (80.4%)", "DualDet GZ/PG/Joint 93/104/92" — are **vendor claims with no external verification**. Treat the naming "v195b" as unexplained (the config says 122.6B, so "195" is not a parameter count).

**Bottom line for §1:** These are *genuine* large models, not a scam or a prompt in a trench coat. But their central claim — that they defeat real detectors — rests entirely on the vendor's own benchmarks.

---

## 2. How "humanizers" work — the mechanism families

A humanizer is not magic; it is one of six mechanical families. The key question for each is **which statistical signal it moves** and **which it leaves intact**.

| Family | Examples | Signal it changes | Signal it leaves intact |
|---|---|---|---|
| **1. Lexical / synonym substitution** | The user's current Datamuse approach; some "word swap" tools | Unigram/bigram frequencies, the exact tokens a *bag-of-words classifier* keys on | Sentence structure, syntactic rhythm, and the **low-perplexity distributional structure** that curvature detectors (DetectGPT/Fast-DetectGPT) and Binoculars key on. Usually destroys meaning (see §4). |
| **2. Paraphrase (seq2seq)** | **DIPPER**, back-translation (round-trip through another language), QuillBot/Grammarly | Token sequence + local n-grams; raises perplexity toward human levels by re-sampling word choices | Higher-order semantics (mostly), but degrades facts/quotes; still a *machine* distribution, so cross-perplexity detectors may still fire. |
| **3. Token-level adversarial perturbation / masking** | gradient-guided synonym swaps, homoglyphs (**SilverSpeak**) | Specific tokens a *differentiable classifier* is sensitive to; or the raw bytes | Everything structural. Extremely brittle — fixes one detector, breaks against another; homoglyphs also mangle the text visibly. |
| **4. RL-against-a-detector** | **AuthorMist** (GRPO); **ecogpt's** line claims "RL on a single [INST] template" | Whatever the *reward detector* measures — optimised directly against one score | Everything the reward detector does not measure; generalisation to *unseen* detectors is unproven. |
| **5. Prompt-based rewriting** | "rewrite this to sound human" via a chat model | Surface style (contractions, sentence-length variance, discourse markers) | The model's own distributional fingerprint — you are still sampling from an LLM, so perplexity/curvature signals persist. |
| **6. Style transfer / voice** | fine-tuned "writing-voice" models (this is what the ecogpt v195b line sells) | Register, tone, idiosyncrasy — the *stylistic* features a classifier learned | The core generation statistics; and it is the most compute-expensive and the most fact-lossy. |

**The unifying insight:** every family except (2) and (4) only nudges **surface** statistics. The signals that the strongest zero-shot detectors use — **perplexity** (how "surprised" a reference model is), **log-probability curvature** (DetectGPT/Fast-DetectGPT), and the **cross-perplexity ratio of two models** (Binoculars) — are properties of the *whole token distribution*, not of individual words. A synonym swap changes one token; it does not change the fact that the passage sits in the low-perplexity region an LLM prefers. That is why lexical humanizers fool bag-of-words classifiers and almost nothing else. Only a full re-sampling (paraphrase / RL) genuinely moves the distributional signal — which is why DIPPER and the ecogpt-style fine-tunes are the only families with a real mechanism, and why they still lose in the ways §3 describes.

---

## 3. Effectiveness — do humanizers actually defeat real detectors?

**Short answer: partially, against *specific* detectors, and at a real cost to the text. No humanizer reliably defeats *all* detectors, and none has been independently validated.**

### 3.1 The paraphrase attack works — against classifier and curvature detectors

- **DIPPER** (Krishna et al., NeurIPS 2023, [arXiv:2303.13408](https://arxiv.org/abs/2303.13408)): an 11B paraphraser dropped **DetectGPT's accuracy from 70.3% → 4.6%** at a 1% false-positive rate, and evaded watermarking, GPTZero, and OpenAI's classifier, "without appreciably modifying the input semantics." Their own conclusion: existing detectors are *not robust* to paraphrasing; robust defence needs provider-side retrieval.
- **Sadasivan et al.** ([arXiv:2303.11156](https://arxiv.org/abs/2303.11156)): theoretical argument that the best achievable detector AUROC is bounded by the **total-variation distance between human and machine text distributions** — as models improve, that distance shrinks and detection gets *fundamentally* harder. Their **recursive paraphrasing attack** (loop the text through a paraphraser repeatedly) "significantly reduce[s] detection rates" with only slight quality loss.
- **Adversarial Paraphrasing** (Cheng, Sadasivan, Feizi et al., NeurIPS 2025, [arXiv:2506.07001](https://arxiv.org/abs/2506.07001)): a *detector-guided* paraphraser (uses the detector's own score as a guide) cut T@1%F by **87.88% on average**, and **98.96% against Fast-DetectGPT** specifically.

### 3.2 …but they are caught by detectors using *different* signals

- **DAMAGE** (Masrour, Emi, Spero — Pangram Labs, [arXiv:2501.03437](https://arxiv.org/abs/2501.03437)): tested **19 humanizer/paraphraser tools** (BypassGPT, StealthGPT, StealthWriter.AI, Undetectable AI, WriteHuman, Humbot, Phrasly, Semihuman, HIX Bypass, QuillBot, DIPPER, …). On academic text, TPR @ 5% FPR:

  | Detector | Raw AI text | **Humanized** AI text |
  |---|---|---|
  | GPTZero | 99.73% | **60.04%** |
  | RADAR | 3.33% | 5.05% |
  | **Binoculars** | 94.15% | **28.23%** |
  | *DAMAGE (their defense)* | 100.0% | **98.26%** |

  So humanizers **do** roughly halve GPTZero and **gut Binoculars** — but a detector trained with humanized text in the loop (DAMAGE) still catches **98%**, and held up even against an adversary fine-tuned to attack *it* (93.2% TPR). Their stated reason: the humanizer's base LLM "still leaves behind detectable patterns that cannot be erased during fine-tuning."

- **"Humanized but Still True?"** ([arXiv:2611.00359](https://arxiv.org/abs/2611.00359)): audited **11 commercial humanizers**. Two headline findings:
  1. **A general-purpose model ("Jev"), asked one zero-shot question, separated human originals from humanized rewrites at AUROC 0.864** — 0.18–0.22 *better* than Binoculars, Fast-DetectGPT and RADAR.
  2. **Perplexity-based detectors performed *below chance*** (AUROC 0.37 / 0.39) on AI-styled rewrites from 2026 models. In other words, the perplexity family (Binoculars et al.) is exactly the family humanizers break — and it is *also* the family that then fails to catch anything.

- **Paraphrasing Attack Resilience** (Shportko & Verbitsky, NAACL 2025 SRW, [arXiv:2605.14240](https://arxiv.org/abs/2605.14240)): across RoBERTa fine-tunes, Binoculars and feature-ensembles, "Binoculars-inclusive ensembles yield the strongest results, but they also suffer the most significant losses during attacks" — an explicit **performance-vs-resilience trade-off**.

### 3.3 The cost: humanizers corrupt the text

- **"Humanized but Still True?"**: **all 11** commercial tools "changed or dropped at least one" checkable unit (number, date, name, quote) in **35–65% of documents** that contained one. Quoted spans were worst — the open 12B humanizer reworded **67–78% of quotes** despite its prompt telling it not to.
- **Crucially: evasion and fidelity are unrelated** (Spearman ρ = −0.46, CI −0.65…0.08). A tool that passes the detector is *not* more faithful — you cannot buy safety with accuracy.

### 3.4 Why the user's two tools failed — specific diagnoses

- **Datamuse synonym-swapping.** This is mechanism family (1), the weakest. Two compounding problems:
  1. **It is the wrong tool for the job.** Datamuse's default endpoint returns *thematically associated* words, not true synonyms — it has no part-of-speech or register constraint unless you ask for one. That is exactly why "tool" → "peter" and "robot" → "golem": those are *related* concepts, not substitutes. The output is nonsense because the word list is nonsense, not because the idea is unsalvageable.
  2. **Even a perfect synonym swap barely moves the target signal.** It rewrites individual tokens, leaving sentence structure and the low-perplexity distributional signature intact — so it can beat a *bag-of-words* classifier (which is all the project's own CountVectorizer+Naive-Bayes detector is) while doing nothing to a perplexity/curvature detector.
- **Binoculars failing in the user's test.** Binoculars is a **perplexity-ratio** detector, and §3.1–3.2 show that paraphrasing is precisely its weakness (94%→28% TPR in DAMAGE). But the user saw it fail to catch *humanized* text — consistent with the "below chance (0.37/0.39)" result on 2026 rewrites. Other plausible contributors to a *general* Binoculars failure: a threshold not tuned to the model pair, a model-pair mismatch with the text's source LLM, or short inputs (Binoculars needs enough tokens for a stable ratio). The honest reading: Binoculars is a good *zero-shot* detector on raw LLM output and a *weak* one on heavily re-sampled text.

### 3.5 Verdict on effectiveness

Humanizers are real and they work **against some detectors** — chiefly classifier-style and perplexity/curvature detectors — because they re-sample the token distribution. But:
- no humanizer defeats *all* detectors (DAMAGE 98%, Jev 0.864);
- they degrade facts in **35–65%** of documents;
- evasion and fidelity are **uncorrelated**;
- the whole thing is an **arms race** — every published attack is met by a published defence (retrieval, DAMAGE, Jev) within a paper or two.

---

## 4. Practical verdict — pursue or abandon?

**Abandon the humanizer as a deliverable. Keep the *detector* as the research object.**

1. **The ecogpt models are usable, with caveats.**
   - The 122.6B flagship needs an 80 GB-class GPU (a B300/MIG slice per the card) and is **MRL-0.1 non-commercial** — outputs included. Not viable for a student laptop and not licensable for anything commercial.
   - The **mini 9B** runs locally (GGUF/MLX) and is the only practically usable member. But its own card admits the benchmark is a *surrogate*, not a live API score, and there is **no independent validation** of any ecogpt model. Do not trust the "80% Live GPTZero" claim.
2. **The humanizer path is structurally unwinnable.** §3 shows an arms race in which (a) you can only ever beat the *specific* detector you tuned against, (b) every gain costs facts, and (c) the licence forbids the commercial use that would justify the effort. As a *product* it is a treadmill.
3. **There is an ethics/plagiarism dimension.** The tool's stated purpose is evading academic-integrity detectors. For a student project, shipping this is a liability; *studying* it is not.
4. **Recommended reframe (higher-value, defensible):**
   - Keep the **detector** half. Replace the toy CountVectorizer+NB with a real baseline (a RoBERTa classifier or a zero-shot detector) and **measure** it honestly against human text — that is a clean, publishable project.
   - Treat humanizers as **adversarial examples**: use the ecogpt mini-9B (and/or DIPPER) to *attack* your detector, and report the AUROC drop. This turns the humanizer from a product you can't win with into a **threat model** you can characterise — which is exactly what the literature does (DAMAGE, Shportko).
   - If the goal is genuinely "make my text read less like AI for legitimate reasons" (e.g. style), a **general rewriting pass with a normal model plus human editing** is more effective *and* preserves facts better than any dedicated humanizer — and carries no evasion licence.

**One-line answer:** the ecogpt models are real full fine-tunes (Mistral-123B flagship, Qwen 9/14/27B minis), but their evasion claims are self-benchmarked and unverified; humanizers work only against specific detectors at a 35–65% fact-loss cost; and the path is an unwinnable arms race — so **drop the humanizer and build/benchmark the detector instead, using the humanizer only as an adversary.**

---

## Sources

**EcoGPT models (primary, Hugging Face):**
- Flagship model card & files — https://huggingface.co/ecogpt/humanizer-v195b-nvfp4
- `config.json` — https://huggingface.co/ecogpt/humanizer-v195b-nvfp4/raw/main/config.json
- `recipe.yaml` — https://huggingface.co/ecogpt/humanizer-v195b-nvfp4/raw/main/recipe.yaml
- `generation_config.json` — https://huggingface.co/ecogpt/humanizer-v195b-nvfp4/raw/main/generation_config.json
- `chat_template.jinja` — https://huggingface.co/ecogpt/humanizer-v195b-nvfp4/raw/main/chat_template.jinja
- File listing — https://huggingface.co/ecogpt/humanizer-v195b-nvfp4/tree/main
- Mini model card — https://huggingface.co/ecogpt/humanizer-mini-9b
- Companion detector card — https://huggingface.co/ecogpt/dualdet-v3-9b
- Org model index (API) — https://huggingface.co/api/models?author=ecogpt&limit=100
- Org page — https://huggingface.co/ecogpt

**Detection & evasion literature (primary, arXiv):**
- Krishna et al., *Paraphrasing evades detectors of AI-generated text…* (DIPPER), NeurIPS 2023 — https://arxiv.org/abs/2303.13408
- Sadasivan et al., *Can AI-Generated Text be Reliably Detected?*, TMLR — https://arxiv.org/abs/2303.11156
- Mitchell et al., *DetectGPT* — https://arxiv.org/abs/2301.11305
- Bao et al., *Fast-DetectGPT*, ICLR 2024 — https://arxiv.org/abs/2310.05130
- Hans et al., *Binoculars* — https://arxiv.org/abs/2401.12070
- Masrour, Emi, Spero (Pangram Labs), *DAMAGE: Detecting Adversarially Modified AI Generated Text* — https://arxiv.org/abs/2501.03437 (HTML: https://arxiv.org/html/2501.03437v1)
- *Humanized but Still True? Auditing Facts and Detection in AI-Text Humanizers* — https://arxiv.org/abs/2611.00359
- Shportko & Verbitsky, *Paraphrasing Attack Resilience of Various AI-Generated Text Detection Methods*, NAACL 2025 SRW — https://arxiv.org/abs/2605.14240
- Cheng, Sadasivan, Feizi et al., *Adversarial Paraphrasing: A Universal Attack for Humanizing AI-Generated Text*, NeurIPS 2025 — https://arxiv.org/abs/2506.07001
- David & Gervais, *AuthorMist: Evading AI Text Detectors with Reinforcement Learning* — https://arxiv.org/abs/2503.08716
- Creo & Pudasaini, *SilverSpeak: Evading AI-Generated Text Detectors using Homoglyphs* — (listed in arXiv search, see https://arxiv.org/list/cs.CL/recent)

**Local project context:**
- `/home/rewis/projects/ai-humanizer-and-detection-test/notebooks/detector-humanizer.ipynb` — CountVectorizer + MultinomialNB / ComplementNB detector; Datamuse `https://api.datamuse.com/words` used for synonym substitution (the failing humanizer).
- `/home/rewis/projects/ai-humanizer-and-detection-test/AGENTS.md` — project description.
