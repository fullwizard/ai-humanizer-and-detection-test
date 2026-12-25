"""Family map: every AI generator string seen in this repo -> model FAMILY.

Built by scanning the `model` column of every dataset (train_b.csv sources,
data/multifamily, data/multipipeline, data/deepseek, data/register,
data/phase1) plus the raw JSONL router ids.

Uncertain assignments are flagged UNCERTAIN in the comment. The one truly
inferred row group is Combined_Dataset.csv: it carries no model column at all
(text,type only), so all 2,500 `combined` AI rows in train_b are assigned to
the GPT family based on the dataset's documented provenance (a HF
AI-vs-human compilation whose AI half is GPT-2 / GPT-3 davinci / ChatGPT);
this is an assumption, flagged below.
"""

# canonical family for each distinct model string
FAMILY_MAP = {
    # --- GPT / OpenAI ---
    "combined": "gpt",              # UNCERTAIN: Combined_Dataset.csv has no model column; assigned by documented provenance
    "gpt2": "gpt",
    "gpt2-117M": "gpt",             # gpt2-output-dataset (webtext-trained GPT-2)
    "chatgpt": "gpt",
    "davinci": "gpt",               # GPT-3 davinci
    "gpt3": "gpt",
    "gpt4": "gpt",
    "gpt-4o": "gpt",
    "TT_gpt2_small": "gpt", "TT_gpt2_medium": "gpt", "TT_gpt2_large": "gpt",
    "TT_gpt2_xl": "gpt", "TT_gpt3": "gpt",
    # --- pre-LLM non-GPT base LMs (each its own family) ---
    "EleutherAI_pythia-410m": "pythia",
    "flant5": "flan",
    "TT_ctrl": "ctrl",
    "TT_grover_base": "grover",
    "TT_fair_wmt19": "fair_wmt19",  # UNCERTAIN: fairseq WMT19 news model, its own family (not GPT)
    "mpt": "mpt", "mpt-chat": "mpt",
    "cohere": "cohere", "cohere-chat": "cohere",
    "mistral": "mistral", "mistral-chat": "mistral",
    "llama-chat": "llama",
    # --- modern chat families (router-served) ---
    "glm-4.6": "glm",
    "glm53f": "glm",                # multipipeline slug for GLM 5.3 Flash (raw id "[FW] GLM 5.3 Flash - Fireworks")
    "kimi-k3": "moonshot",
    "deepseek-4.1-flash": "deepseek",
    "minimax-m3": "minimax",
    "qwen-3.8-max": "qwen",
    "claude-sonnet-5": "claude",
    "nemotron-3-ultra": "nvidia",
}

# raw router ids appearing in the raw/<slug>.jsonl audit trails
RAW_ID_MAP = {
    "[ZAI] GLM 4.6 - Z.AI": "glm",
    "[FW] GLM 5.3 Flash - Fireworks": "glm",
    "[FW] Kimi K3 - Fireworks": "moonshot",
    "[FW] DeepSeek 4.1 Flash - Fireworks": "deepseek",
    "[FW] MiniMax M3 - Fireworks": "minimax",
    "[FW] Qwen 3.8 Max - Fireworks": "qwen",
    "[AN] Claude Sonnet 5 - Anthropic": "claude",
    "[FW] Nemotron 3 Ultra NVFP4 - Fireworks": "nvidia",
    "[GH] gpt-4o - GitHub Copilot": "gpt",
}


def family(model: str) -> str:
    return FAMILY_MAP.get(str(model), RAW_ID_MAP.get(str(model), "unknown"))
