"""Shared config + prompt templates for the MULTI-PIPELINE dataset.

A "pipeline" is a (model x temperature x prompt-template) combo: ten of them,
varying all three dimensions so pipelines differ in generation *setup*, not
just in model. Every AI prompt is conditioned on a paired human text from
``data/deepseek/human_5000.csv`` so AI and human classes share subject matter
(content-matched, same idea as the DeepSeek dataset).

Three templates:
  formal - write a new academic abstract about the same research (paired with
           AIGTxt-abstract humans)
  casual - explain the same research to a general reader, casual register
           (also paired with abstracts, so it differs from `formal` in
           register and length, not in source material)
  story  - write a different piece answering the same writing prompt (paired
           with reddit-writingprompts humans)

Prompt composition is deterministic given (template, index) so a run can be
resumed and reproduces the same prompt, exactly like ``genlib``.
"""
import hashlib
import random
import re

# ---------------------------------------------------------------------------
# Pipelines: slug -> (router model id, temperature, template)
# ---------------------------------------------------------------------------
PIPELINES = {
    "sonnet5-t10-formal":    ("[AN] Claude Sonnet 5 - Anthropic",        1.0, "formal"),
    "sonnet5-t03-casual":    ("[AN] Claude Sonnet 5 - Anthropic",        0.3, "casual"),
    "gpt4o-t07-formal":      ("[GH] gpt-4o - GitHub Copilot",            0.7, "formal"),
    "glm46-t10-formal":      ("[ZAI] GLM 4.6 - Z.AI",                    1.0, "formal"),
    "qwen38-t03-story":      ("[FW] Qwen 3.8 Max - Fireworks",           0.3, "story"),
    "kimik3-t10-story":      ("[FW] Kimi K3 - Fireworks",                1.0, "story"),
    "minimax3-t07-formal":   ("[FW] MiniMax M3 - Fireworks",             0.7, "formal"),
    "deepseek41-t12-casual": ("[FW] DeepSeek 4.1 Flash - Fireworks",     1.2, "casual"),
    "nemotron3-t05-formal":  ("[FW] Nemotron 3 Ultra NVFP4 - Fireworks", 0.5, "formal"),
    "glm53f-t10-story":      ("[FW] GLM 5.3 Flash - Fireworks",          1.0, "story"),
}

TEMPLATES = ("formal", "casual", "story")

# Length handling per template: how the paired human's word count is scaled
# into the requested length, plus the clips.  `val_*` bounds are used to flag
# generations in the raw JSONL; assembly uses slightly lenient hard bounds
# (>= template val_min, <= 700) so no family is systematically dropped.
SPEC = {
    "formal": {"pair_calib": 1.25, "prompt_min": 60, "prompt_max": 500,
               "val_min": 50, "val_max": 650},
    "casual": {"pair_calib": 0.95, "prompt_min": 60, "prompt_max": 200,
               "val_min": 45, "val_max": 400},
    "story":  {"pair_calib": 1.15, "prompt_min": 55, "prompt_max": 200,
               "val_min": 45, "val_max": 300},
}

# Humans that feed each template's pairing pool (source column of human CSV).
TEMPLATE_SOURCE = {"formal": "abstract", "casual": "abstract", "story": "story"}

REFUSAL_RE = re.compile(
    r"^(i'?m sorry|i apologi|i can'?t|i cannot|as an ai|i'?m unable|"
    r"sure[,!]|certainly[,!]|here('?s| is)|of course[,!])",
    re.I,
)
MARKDOWN_RE = re.compile(r"(^\s*#{1,6}\s+|\*\*|^\s*[-*]\s+|^\s*\d+\.\s+)", re.M)

# Opening-lead variants per template (rotated by index so wording varies).
LEADS = {
    "formal": [
        "Below is the abstract of a research paper. Draft a NEW abstract presenting "
        "the same study, written from scratch, in about {n} words. Do not reuse "
        "wording or sentences from the source.\n\nAbstract:\n{src}",
        "You are given the abstract of a published study. Compose a fresh abstract "
        "covering the identical research, roughly {n} words, entirely in your own "
        "sentences.\n\nSource abstract:\n{src}",
        "Here is an abstract from a scientific paper. Write an independent abstract "
        "of the same work — same topic, same kind of study — of approximately {n} "
        "words, without copying any sentence from the original.\n\nAbstract:\n{src}",
    ],
    "casual": [
        "Below is the abstract of a research paper. Explain the SAME research to a "
        "general reader in a casual, friendly way — like a short explainer blog "
        "post — in about {n} words. Do not copy phrases from the abstract.\n\n"
        "Abstract:\n{src}",
        "Here is a scientific abstract. Write a chatty, accessible explanation of "
        "the same research for non-experts, roughly {n} words, as if telling a "
        "friend about it. Your own words only.\n\nAbstract:\n{src}",
    ],
    "story": [
        "Below is a piece of creative writing (usually a story opening). Write a "
        "DIFFERENT piece that responds to the same prompt or situation, in your own "
        "words, about {n} words long.\n\nWriting:\n{src}",
        "Here is the start of a story. Write a new response to the same situation, "
        "about {n} words, using entirely your own sentences and scenes.\n\n"
        "Writing:\n{src}",
        "You are given a short piece of writing. Continue the same premise with a "
        "fresh take: a different story answering the same prompt, roughly {n} "
        "words. Do not reuse the original's sentences.\n\nWriting:\n{src}",
    ],
}

REQUIREMENTS = {
    "formal": [
        "- One paragraph of continuous academic prose.",
        "- Formal register; technical vocabulary consistent with the topic.",
        "- No title, headings, bullet points, or markdown.",
        "- Begin directly with the abstract; no preamble.",
    ],
    "casual": [
        "- Conversational, plain-English tone; contractions are fine.",
        "- Plain prose in one or two short paragraphs.",
        "- No headings, lists, bullet points, or markdown.",
        "- Keep the science accurate but easy to follow.",
        "- Start straight in; no preamble.",
    ],
    "story": [
        "- Match the original's point of view and kind of writing.",
        "- Natural narrative prose; contractions and dialogue are fine.",
        "- No title, headings, markdown, or bullet points.",
        "- Begin directly with the text; no preamble.",
    ],
}

OPENERS = [
    "Do not open with the word \"The\". Begin with a character, an action, or a "
    "line of dialogue.",
    "Start in the middle of something already happening.",
    "Open with a character or a line of speech, not with a scene description.",
]
SENTENCE_LINE = "Vary sentence length; occasional short fragments are fine."

# Optional requirements, with per-template draw probabilities (varied across
# templates so the instruction distributions differ, not just the wording).
CITE_P = {"formal": 0.5, "casual": 0.0, "story": 0.0}
OPEN_P = {"formal": 0.0, "casual": 0.0, "story": 0.8}
SENT_P = {"formal": 0.0, "casual": 0.35, "story": 0.65}


def norm(s: str) -> str:
    """Case/whitespace-normalised key for dedupe."""
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def _rng(template: str, index: int) -> random.Random:
    seed = int(hashlib.sha256(f"mp:{template}:{index}".encode()).hexdigest()[:12], 16)
    return random.Random(seed)


def word_count(text: str) -> int:
    return len(str(text).split())


def compose_paired_prompt(src_text: str, template: str, index: int) -> str:
    """Prompt conditioning generation on a paired human text (content-matched).

    Deterministic in (template, index): same inputs -> same prompt, so a
    resumed run reproduces identical jobs.
    """
    if template not in SPEC:
        raise ValueError(f"unknown template {template!r}")
    rng = _rng(template, index)
    spec = SPEC[template]
    n = int(word_count(src_text) * spec["pair_calib"])
    n = max(spec["prompt_min"], min(spec["prompt_max"], n))
    src = str(src_text).strip()
    lead = LEADS[template][index % len(LEADS[template])]
    lines = [lead.format(n=n, src=src), "", "Requirements:"]
    lines.extend(REQUIREMENTS[template])
    if template == "story":
        if rng.random() < OPEN_P[template]:
            lines.append(f"- {rng.choice(OPENERS)}")
    if rng.random() < SENT_P[template]:
        lines.append(f"- {SENTENCE_LINE}")
    if rng.random() < CITE_P[template]:
        lines.append("- Where it fits, include bracketed numeric citations such "
                     "as [1], [2], as the original does.")
    return "\n".join(lines)


def clean_output(text: str) -> str:
    """Conservative cleanup of a raw model completion (same policy as genlib)."""
    if text is None:
        return ""
    t = str(text).strip()
    if len(t) >= 2 and t[0] in "\"'“" and t[-1] in "\"'”":
        inner = t[1:-1]
        if t[0] in "\"“" and t[-1] in "\"”" and len(inner.strip()) > 0:
            t = inner.strip()
    t = MARKDOWN_RE.sub("", t)
    t = REFUSAL_RE.sub("", t, count=1).strip()
    t = re.sub(r"\s+", " ", t).strip()
    return t


def is_valid(text: str, template: str) -> tuple[bool, str]:
    """Per-template generation-time validation (raw JSONL verdict)."""
    if not text or not text.strip():
        return False, "empty"
    if REFUSAL_RE.match(text.strip()):
        return False, "refusal"
    if not re.search(r"[.!?]\s*$", text.strip()):
        return False, "no_final_punctuation"
    wc = word_count(text)
    spec = SPEC[template]
    if wc < spec["val_min"]:
        return False, "too_short"
    if wc > spec["val_max"]:
        return False, "too_long"
    return True, "ok"


# Assembly-time inclusion rule: lenient on the upper bound (700 hard cap) so a
# family that overshoots one template's calibrated length is not dropped
# wholesale; strict on emptiness / refusal / punctuation / lower bound.
ASSEMBLY_MAX_WORDS = 700


def keep_for_dataset(text: str, template: str) -> tuple[bool, str]:
    if not text or not str(text).strip():
        return False, "empty"
    t = str(text).strip()
    if REFUSAL_RE.match(t):
        return False, "refusal"
    if not re.search(r"[.!?]\s*$", t):
        return False, "no_final_punctuation"
    wc = word_count(t)
    spec = SPEC[template]
    if wc < spec["val_min"]:
        return False, "too_short"
    if wc > ASSEMBLY_MAX_WORDS:
        return False, "too_long"
    return True, "ok"
