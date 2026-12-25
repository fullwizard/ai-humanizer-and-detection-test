"""Shared prompt/validation helpers for the Phase-1 mirror-pair generation.

Mirror recipe (Pangram-style): every AI text is generated from a paired human
text and matched on topic, length and register; double-prompting and
conservative post-filtering strip surface tells (preambles, titles, markdown).

Prompt composition is deterministic given (domain, index), so a run can be
resumed and reproduce the same prompt.
"""
import hashlib
import random
import re

# Word-count handling per domain. pair_calib scales the paired human text's
# word count to the requested mirror length; prompt_min/max clip the request,
# val_min/max clip the output.
DOMAINS = {
    "essay": {"pair_calib": 0.75, "prompt_min": 230, "prompt_max": 380,
              "val_min": 180, "val_max": 450},
    "casual": {"pair_calib": 1.45, "prompt_min": 200, "prompt_max": 340,
               "val_min": 150, "val_max": 450},
}

REFUSAL_RE = re.compile(
    r"^(i'?m sorry|i apologi|i can'?t|i cannot|as an ai|i'?m unable|"
    r"sure[,!]|certainly[,!]|here('?s| is)( the| your| a)?|of course[,!])",
    re.I,
)
MARKDOWN_RE = re.compile(r"(^\s*#{1,6}\s+|\*\*|^\s*[-*]\s+|^\s*\d+\.\s+)", re.M)
SENTENCE_LINE = "Vary sentence length; occasional short fragments are fine."

ESSAY_OPEN = [
    "Open with a direct, plain statement of your position, not a grand "
    "introduction.",
    "Begin with the topic itself; avoid rhetorical questions as openers.",
    "Start directly with your argument; no scene-setting introduction.",
]
CASUAL_OPEN = [
    "Do not open with the word \"The\". Begin with a person, an action, or a "
    "direct remark to the reader.",
    "Start in the middle of something, as if the reader already knows the "
    "context.",
    "Open with a short personal observation, not a description of the setting.",
]

ESSAY_PAIR = (
    "Below is an essay a student wrote in response to a school writing prompt. "
    "Write a NEW, independent essay responding to the SAME prompt, in your own "
    "words, of about {n} words. Do not copy sentences or phrases from the "
    "student's essay.\n\nStudent essay:\n{src}")

CASUAL_PAIR = (
    "Below is a post written by a real person on the internet (a casual blog "
    "or community post). Write a DIFFERENT post on the same subject, in your "
    "own words, of about {n} words. Do not reuse the original's sentences.\n\n"
    "Original post:\n{src}")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def _rng(domain: str, index: int) -> random.Random:
    seed = int(hashlib.sha256(f"{domain}:{index}".encode()).hexdigest()[:12], 16)
    return random.Random(seed)


def word_count(text: str) -> int:
    return len(str(text).split())


def compose_paired_prompt(src_text: str, prompt_name: str, domain: str,
                          index: int) -> str:
    """Prompt that conditions generation on a paired human text (content mirror)."""
    rng = _rng(domain, index)
    spec = DOMAINS[domain]
    n = int(word_count(src_text) * spec["pair_calib"])
    n = max(spec["prompt_min"], min(spec["prompt_max"], n))
    src = str(src_text).strip()
    if domain == "essay":
        lines = [ESSAY_PAIR.format(n=n, src=src), "", "Requirements:",
                 "- Argumentative or explanatory school-essay register: state "
                 "a position or explain the topic, and support it with "
                 "reasons.",
                 "- Natural student voice; plain vocabulary is fine.",
                 "- 2 to 4 paragraphs, plain prose.",
                 "- No title, headings, bullet points, or markdown.",
                 "- Do not begin with a preamble; start directly with the "
                 "essay."]
        if prompt_name:
            lines.insert(1, f"The writing prompt was: \"{prompt_name}\"")
        if rng.random() < 0.6:
            lines.append(f"- {rng.choice(ESSAY_OPEN)}")
    else:
        lines = [CASUAL_PAIR.format(n=n, src=src), "", "Requirements:",
                 "- Casual, conversational register; contractions and first "
                 "person are fine.",
                 "- Match the original's point of view and kind of writing.",
                 "- 1 to 3 short paragraphs, plain prose.",
                 "- No title, headings, markdown, or bullet points.",
                 "- Do not begin with a preamble; start directly with the "
                 "post."]
        if rng.random() < 0.85:
            lines.append(f"- {rng.choice(CASUAL_OPEN)}")
        if rng.random() < 0.7:
            lines.append(f"- {SENTENCE_LINE}")
    return "\n".join(lines)


def clean_output(text: str) -> str:
    """Conservative cleanup of a raw model completion (keeps paragraph breaks)."""
    if text is None:
        return ""
    t = str(text).strip()
    # Strip a surrounding pair of quotes if the whole text is quoted.
    if len(t) >= 2 and t[0] in "\"'“" and t[-1] in "\"'”":
        inner = t[1:-1]
        if t[0] in "\"“" and t[-1] in "\"”" and len(inner.strip()) > 0:
            t = inner.strip()
    t = MARKDOWN_RE.sub("", t)
    t = REFUSAL_RE.sub("", t, count=1).strip()
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" ?\n ?", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def is_valid(text: str, domain: str) -> tuple[bool, str]:
    """Basic per-text validation; dedupe is handled by the caller."""
    if not text or not text.strip():
        return False, "empty"
    if REFUSAL_RE.match(text.strip()):
        return False, "refusal"
    if not re.search(r"[.!?\"')\]]\s*$", text.strip()):
        return False, "no_final_punctuation"
    if MARKDOWN_RE.search(text):
        return False, "markdown"
    wc = word_count(text)
    spec = DOMAINS[domain]
    if wc < spec["val_min"]:
        return False, "too_short"
    if wc > spec["val_max"]:
        return False, "too_long"
    return True, "ok"
