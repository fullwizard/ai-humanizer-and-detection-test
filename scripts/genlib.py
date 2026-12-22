"""Shared helpers for the DeepSeek dataset generation.

Generation is content-paired: each AI prompt is built from a paired human text
so the two classes share subjects. Prompt composition is deterministic given
(domain, index), so a run can be resumed and reproduce the same prompt.
"""
import hashlib
import random
import re

# Word-count handling, from the 5,000-text human pool.
#   pair_calib: the paired human text's word count is scaled by this so the
#   produced length tracks the human length (measured ratio ≈0.97).
#   prompt_min/max clip the *requested* length; val_min/max clip the output.
SCI_WORDS = {"pair_calib": 1.32,
             "prompt_min": 40, "prompt_max": 600, "val_min": 40, "val_max": 600}
STORY_WORDS = {"pair_calib": 1.19,
               "prompt_min": 50, "prompt_max": 205, "val_min": 45, "val_max": 175}

REFUSAL_RE = re.compile(
    r"^(i'?m sorry|i apologi|i can'?t|i cannot|as an ai|i'?m unable|"
    r"sure[,!]|certainly[,!]|here('?s| is)|of course[,!])",
    re.I,
)
MARKDOWN_RE = re.compile(r"(^\s*#{1,6}\s+|\*\*|^\s*[-*]\s+|^\s*\d+\.\s+)", re.M)
SENTENCE_LINE = "Vary sentence length; occasional short fragments are fine."

# Human stories rarely open with a scene-setting "The ..." (15%); the raw model
# defaults to it (68%). Steer most prompts away from that opener.
STORY_OPEN = [
    "Do not open with the word \"The\". Begin with a character, an action, "
    "or a line of dialogue.",
    "Start in the middle of something already happening, not with a "
    "description of the setting.",
    "Open with a character or a line of speech, not with a scene description.",
]

SCI_PAIR = (
    "Below is a scientific abstract from a published paper. Write a NEW, independent "
    "abstract about the same research, in your own words, of about {n} words. Do not "
    "copy sentences or phrases from the original. One paragraph, plain prose only.\n\n"
    "Abstract:\n{src}")
STORY_PAIR = (
    "Below is a short piece of writing (usually a story opening). Write a DIFFERENT "
    "piece that responds to the same prompt or situation, in your own words, of about "
    "{n} words. Do not reuse the original's sentences. Plain prose.\n\nWriting:\n{src}")


def norm(s: str) -> str:
    """Case/whitespace-normalised key for dedupe."""
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def _rng(domain: str, index: int) -> random.Random:
    seed = int(hashlib.sha256(f"{domain}:{index}".encode()).hexdigest()[:12], 16)
    return random.Random(seed)


def word_count(text: str) -> int:
    return len(str(text).split())


def compose_paired_prompt(src_text: str, domain: str, index: int) -> str:
    """Prompt that conditions generation on a paired human text (content-matched)."""
    rng = _rng(domain, index)
    spec = SCI_WORDS if domain == "sci" else STORY_WORDS
    n = int(word_count(src_text) * spec["pair_calib"])
    n = max(spec["prompt_min"], min(spec["prompt_max"], n))
    src = str(src_text).strip()
    if domain == "sci":
        lines = [SCI_PAIR.format(n=n, src=src), "", "Requirements:",
                 "- Keep the same research topic and level of technical detail.",
                 "- Formal academic register; plain prose, one paragraph.",
                 "- No title, headings, bullet points, or markdown.",
                 "- Do not begin with a preamble; start directly with the abstract."]
        if rng.random() < 0.57:  # match the human abstract citation rate
            lines.append("- Where it fits, include bracketed numeric citations such "
                         "as [1], [2], as the original does.")
    else:
        lines = [STORY_PAIR.format(n=n, src=src), "", "Requirements:",
                 "- Match the original's point of view and kind of writing.",
                 "- Plain prose (narrative if the original is narrative).",
                 "- Natural, conversational register; contractions are fine.",
                 "- No title, headings, markdown, or bullet points.",
                 "- Do not begin with a preamble; start directly with the text."]
        if rng.random() < 0.85:
            lines.append(f"- {rng.choice(STORY_OPEN)}")
        if rng.random() < 0.7:
            lines.append(f"- {SENTENCE_LINE}")
    return "\n".join(lines)


def clean_output(text: str) -> str:
    """Conservative cleanup of a raw model completion."""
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
    t = re.sub(r"\s+", " ", t).strip()
    return t


def is_valid(text: str, domain: str) -> tuple[bool, str]:
    """Basic per-text validation; dedupe is handled by the caller."""
    if not text or not text.strip():
        return False, "empty"
    if REFUSAL_RE.match(text.strip()):
        return False, "refusal"
    if not re.search(r"[.!?]\s*$", text.strip()):
        return False, "no_final_punctuation"
    wc = word_count(text)
    spec = SCI_WORDS if domain == "sci" else STORY_WORDS
    if wc < spec["val_min"]:
        return False, "too_short"
    if wc > spec["val_max"]:
        return False, "too_long"
    return True, "ok"
