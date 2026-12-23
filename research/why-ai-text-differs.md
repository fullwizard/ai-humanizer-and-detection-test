# Why AI Text Is Fundamentally Different From Human Text

## 1. How an LLM actually generates text

A language model is a function that, given a sequence of tokens, outputs a **probability distribution over the entire vocabulary** for the *next* token. Given `"The capital of France is"`, it returns roughly `Paris` 0.91, `the` 0.03, `a` 0.02, … over ~50,000 candidates. Generation is a loop: pick a token, append it, feed the longer sequence back in, pick again.

How you *pick* is the decoding strategy. **Greedy** takes the most probable token (`argmax`). **Temperature** rescales the distribution (near 0 ≈ greedy; above 1 flattens it). **Top-k / top-p (nucleus)** truncates to the k likeliest tokens, or the smallest set summing to probability p (say 0.95), then samples within it.

The crucial consequence: **almost every mainstream decoder keeps generation inside the high-probability region.** Greedy sits at the peak; top-p samples from the nucleus and deliberately discards the long tail. The model rarely emits the weird, surprising token, because that token is exactly what the decoder suppresses. Analogy: a hiker who always follows the most-travelled path — smooth, well-marked, identical to everyone else's. A human writer sometimes scrambles up a rock face because something caught their eye, and that detour is what makes the route identifiable.

## 2. Why this yields statistically "too predictable" text

Because the model emits high-probability continuations, its output is **highly likely under itself** — it has **low perplexity**, a rescaling of the average negative log-probability per token. Perplexity 20 means the model was, per token, about as "surprised" as if choosing among 20 options: easy to predict.

This is the basis of the strongest **zero-shot** detectors (no training data needed):

- **DetectGPT** (Mitchell et al., 2023) observes that *text sampled from an LLM tends to occupy negative-curvature regions of the model's log-probability function* — it sits near a **local peak**. Perturb the passage slightly (e.g. with a helper model like T5): the original's log-probability is *higher* than its neighbours'. Human text, never optimized against this model, sits on a slope, not a peak. That curvature lifted AUROC from 0.81 to 0.95 on one benchmark.
- **Fast-DetectGPT** (Bao et al., 2023) replaces the perturbation step with **sampling**: draw alternative tokens from the model's own conditional distribution and measure how far the *observed* token sits above the typical sample. This **conditional probability curvature** is "the discrepancy in word choices between LLMs and humans within a given context" — 340× faster and ~75% better in relative accuracy.
- **Binoculars** (Hans et al., 2024) contrasts **two** related models, dividing the text's perplexity under model A by the "cross-perplexity" between A and B. Machine text is uniformly predictable to both; human text is less so. The ratio detects >90% of ChatGPT samples at a 0.01% false-positive rate.

The unifying intuition: **you don't need to know *what* the model will say to catch it — only whether the text looks like something the model would have said.**

## 3. Why human text is different

Humans are not next-token predictors, and they don't sample from a nucleus. A human writer has **communicative intent** (forcing specific, often awkward word choices), **world grounding** (real, checkable specifics — a date, a name, a smell — that no distribution ranks highly), **memory and idiosyncrasy** (personal tics), **errors** (typos, false starts), and **tangents with uneven quality** (a brilliant sentence beside a clumsy one).

The most useful abstraction is **burstiness**: the *variance* of predictability across a document. Human writing is bursty — a run of fluent, predictable clauses, then a sudden surprising high-perplexity phrase, then back. AI writing is *smooth*: every sentence sits in a similar, moderate-probability band. **Low variance is the tell** — the detector GPTZero popularized "perplexity and burstiness" for exactly this reason.

## 4. The statistical signatures and their mechanisms

Each signature is a *consequence* of Section 1, not an independent quirk:

- **Perplexity.** Low, because generation lives in the distribution head. (DetectGPT, Fast-DetectGPT, Binoculars.)
- **Burstiness / low variance.** Low, because sampling from a consistent nucleus yields uniformly "reasonable" sentences; a human's per-sentence perplexity histogram has fat tails, a model's is narrow.
- **Token-rank distribution (GLTR).** GLTR (Gehrmann et al., 2019) buckets every token by its **rank** in the predicted distribution — top-10, top-100, top-1000, beyond. Human text scatters across all buckets; model text crowds the top. Merely *visualizing* this raised human detection accuracy from 54% to 72%. A nucleus sampler *cannot* produce many low-rank tokens.

**Why RLHF pushes text toward a bland, safe mean.** After pretraining to predict text, **RLHF** (Ouyang et al., 2022, "InstructGPT") fine-tunes the model against a *reward model* trained on human preference comparisons. Two consequences follow. First, the reward model is a **compressed proxy for what raters liked**, and raters prefer fluent, confident, agreeable, well-formatted answers — so the policy learns that *being agreeable and polished is rewarded*. Sharma et al. (2023, Anthropic) showed preference models reward responses that match a user's views, sometimes at the cost of truthfulness. Second, RLHF is **mode-seeking**: it reduces output entropy, collapsing the model onto the highest-reward region. The symptoms are exactly the ones you named — hedging, sycophancy, "it's not just X, it's Y," tricolon lists, em-dashes, and overused words ("delve," "tapestry," "realm," "robust," "nuanced"). They aren't random; they are the markers the reward model scores highly, amplified by mode collapse. **RLHF makes AI text *more* detectable**, because it compresses the distribution further.

## 5. Why detection is fundamentally an arms race

The cleanest statement of the ceiling is **Sadasivan et al., "Can AI-Generated Text be Reliably Detected?"** (2023). Their result: the best achievable detector AUROC is bounded by a function of the **total variation distance** between the human and AI text distributions. If those distributions overlap, no detector separates them reliably; as generators improve toward human-likeness that distance **shrinks** and detection provably degrades. They also demonstrate the practical attack — **recursive paraphrasing**: paraphrase AI text (e.g. with another LLM), feed the output back in, repeat — each round moving the text closer to the human distribution while only slightly degrading quality, defeating watermarking, classifiers, zero-shot detectors, and retrieval alike.

Hence the famous **tension: a strong detector implies a strong paraphraser.** If a detector reliably separates AI from human text, its own score is a *usable gradient* telling an attacker how to rewrite AI text toward the human distribution. The signal that makes detection work is the signal that makes evasion possible. Kirchenbauer et al. (2023) tried to sidestep this with **watermarking** (biasing the sampler toward a secret "green list" of tokens), but a watermark is just another distributional property, and recursive paraphrasing erodes it. **Detection works to the exact extent the two distributions differ, and everything that makes generators better closes that gap.**

## 6. Why domain matters — and why a vocabulary model fails

Here is the collision that defines this project. **Academic and scientific writing is itself low-perplexity and formulaic.** Abstracts follow rigid templates ("In this paper we propose…") and use a narrow vocabulary ("method," "results," "et al."). So academic *human* text already looks like AI text on the axes detectors measure: a detector tuned on Reddit-style prose will flag human academic writing as AI — not because it is AI, but because the *domain* is low-perplexity. That is exactly why the project needs **two separate models** (general/writing vs. academic/study). You are not detecting "AI" in the abstract; you are detecting "text that does not match the human reference distribution *for this domain*."

Now the deeper failure of any **vocabulary-similarity** model (TF-IDF + logistic regression / naive Bayes, as in this repo's notebook). It learns *which words co-occur with the AI label in the training set* — **correlates, not structure**. This project's study model learned, as most-AI words, `can, may, the, its, when, before, should, help…`, and as most-human words, `is, in, are, and, of, been, et al, data, based…`. It did not learn "AI writes predictably"; it learned "AI text in my training set used modal verbs and lacked `et al.`/`data`." Swap the generator, prompt, or domain and those correlations collapse — which is why the notebook's single held-out sentence lands near 50% under every generator, while a *structural* signal (perplexity/curvature) would transfer. A vocabulary model is brittle precisely because it keys on the wrong level of abstraction.

## 7. Why word-swap "humanizers" fail

A humanizer that replaces surface tokens — `tool → gadget`, `wire → cable`, `robot → golem` — changes the **vocabulary** but not the **distributional structure**. The text is still low-perplexity and high-curvature. Detectors keying on perplexity or curvature (DetectGPT, Fast-DetectGPT, Binoculars) **still catch it**, because no token's *rank* meaningfully changed — you swapped one likely token for another likely token. Only *vocabulary*-keyed detectors are fooled, and those are exactly the weak ones from Section 6.

This repo demonstrates it. The humanizer swapped ~90 words and produced incoherent word salad — `crimping peter` (tool), `the barrage` (battery), `our radical good this` (team practiced) — moving the score from 29.69% to 13.68%: barely moved the number while destroying readability. It moved at all only because the swaps touched words the *lexical* detector keyed on; a perplexity-based detector would have shrugged. **You cannot humanize by editing tokens; you have to change the distribution the tokens are drawn from.**

## What this means for building a detector and a humanizer

**For the detector.** Move up the abstraction ladder. Vocabulary models learn the training set's accidents; structure-based signals (perplexity, curvature, token-rank distribution, burstiness) generalize across generators and domains. Concretely: **keep the two-model split** (the right instinct, since domain and authorship are confounded — even better, calibrate a per-domain perplexity baseline rather than a per-domain word list); **add a structure signal** (a token-rank histogram or a perplexity/curvature score) *alongside* the lexical features and report them separately, so you can see when they disagree — that disagreement is where generator-shift brittleness lives; **hold out one of Luna/Sol/Astra entirely** to measure real generalization, since an in-distribution-only model measures the training set, not AI-ness; and **expect the ceiling** — per Sadasivan et al. perfect detection is impossible, so aim for calibrated, domain-specific, structure-aware detection and state its limits.

**For the humanizer.** Surface swaps are a dead end. To move a curvature-based detector you must increase *perplexity variance and genuine unpredictability*: restructure sentences, add real specifics, vary length and register, accept some "errors." By the tension in Section 5, any humanizer cheap enough to automate is also weak enough to detect. The realistic goal is not "undetectable" but "no longer sitting on a probability peak" — which requires rewriting meaning, not replacing words.

**The one chain to remember:** generation samples the high-probability region → output is low-perplexity, high-curvature, low-variance → detectors exploit exactly that, which is why they work → so as generators approach the human distribution the gap closes and detection collapses.

---

## References

- Mitchell, Lee, Khazatsky, Manning, Finn. *DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature.* ICML 2023. https://arxiv.org/abs/2301.11305
- Bao, Zhao, Teng, Yang, Zhang. *Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated Text via Conditional Probability Curvature.* ICLR 2024. https://arxiv.org/abs/2310.05130
- Hans, Schwarzschild, Cherepanova, Kazemi, Saha, Goldblum, Geiping, Goldstein. *Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text.* 2024. https://arxiv.org/abs/2401.12070
- Gehrmann, Strobelt, Rush. *GLTR: Statistical Detection and Visualization of Generated Text.* ACL 2019 (demo). https://arxiv.org/abs/1906.04043
- Sadasivan, Kumar, Balasubramanian, Wang, Feizi. *Can AI-Generated Text be Reliably Detected?* TMLR 2023. https://arxiv.org/abs/2303.11156
- Kirchenbauer, Geiping, Wen, Katz, Miers, Goldstein. *A Watermark for Large Language Models.* ICML 2023. https://arxiv.org/abs/2301.10226
- Ouyang et al. *Training language models to follow instructions with human feedback* (InstructGPT). 2022. https://arxiv.org/abs/2203.02155
- Sharma et al. *Towards Understanding Sycophancy in Language Models.* 2023. https://arxiv.org/abs/2310.13548
