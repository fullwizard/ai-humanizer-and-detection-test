# Public AI-text-detection datasets

External datasets useful for training / evaluating machine-generated-text (MGT)
detectors, and for cross-generator / cross-domain generalisation experiments like
the "train on N−1 families, test on the held-out family" setup in
`data/multifamily/`. Links verified 2026-12-22.

| Dataset | What it is | Where | Directly downloadable? | Format | How to use |
|---|---|---|---|---|---|
| **M4** | Multi-generator, multi-domain, multi-lingual black-box MGT detection benchmark (EACL 2024, Best Resource Paper). Human + machine text paired by prompt. | github.com/mbzuai-nlp/M4 (data in `data/`); extended as SemEval-2024 Task 8 | Yes — JSONL committed in the repo (`git clone`) | JSONL, one file per `<domain>_<model>`; fields `prompt, human_text, machine_text, model, source, source_ID` | Clone the repo; each line pairs a human and a machine answer to the same prompt. Domains: arXiv, PeerRead, Reddit-ELI5, Wikipedia, WikiHow + Arabic/Bulgarian/German/Urdu/Russian/Qazh. Generators: bloomz, chatgpt, cohere, davinci, dolly, flant5, llama. |
| **RAID** | Largest MGT-detection eval benchmark: >10M docs, 11 generators × 11 domains × decoding strategies × 12 adversarial attacks (ACL 2024). MIT. | raid-bench.xyz; HuggingFace `liamdugan/raid` | Yes — `load_dataset("liamdugan/raid")` | CSV / Parquet (~16.7 GB); fields `id, adv_source_id, source_id, model, decoding, repetition_penalty, attack, domain, title, prompt, generation` | The reference robustness benchmark. Splits: train (~5.4M labeled), test (672k unlabeled), extra (2M labeled). Great for testing attack/paraphrase robustness; stream it (`streaming=True`) — it is large. |
| **HC3** | "Human ChatGPT Comparison Corpus" — first human-vs-ChatGPT paired corpus (arXiv 2301.07597). English + Chinese, multiple domains (Reddit-ELI5, Wikipedia, medical, finance, open-QA, …). CC-BY-SA-4.0. | HuggingFace `Hello-SimpleAI/HC3`; code github.com/Hello-SimpleAI/chatgpt-comparison-detection | Yes — download files directly (the legacy `HC3.py` loader is rejected by modern `datasets`, so pull from "Files and versions" and load JSONL by hand) | JSONL (~147 MB); fields `question, human_answers` (list), `chatgpt_answers` (list), `source` | Small and easy: flatten `human_answers`/`chatgpt_answers` into (text, label) rows. Good for a quick, well-known baseline and for domain-shift tests. |
| **M4GT-Bench** | "Evaluation Benchmark for Black-Box Machine-Generated Text Detection" (ACL 2024, arXiv 2402.11175). Three subtasks: (A) binary detection, (B) multi-way generator attribution, (C) human–machine mixed-text boundary detection. | github.com/mbzuai-nlp/M4GT-Bench; data via Google Drive link in the README | Yes — Google Drive folder linked from the repo README | JSON (per-subtask files) | Use subtask B for the multi-class "which model wrote this" variant of the N−1 experiment, and subtask C for mixed-text detection. |
| **SemEval-2024 Task 8** | Shared task: "Multigenerator, Multidomain, and Multilingual Black-Box Machine-Generated Text Detection" (extends M4). Subtask A = binary human/machine; B = generator attribution; C = human-machine mixed boundary. | github.com/mbzuai-nlp/SemEval2024-task8; datasets on HuggingFace under the `SemEval2024-Task8` org (English / Multilingual / Human-Machine-Mixed) | Yes — HuggingFace; some splits are gated (accept terms while logged in) | JSONL / Parquet; same M4-style fields | The standard multi-generator shared-task split — the closest public analogue to a leave-one-generator-out protocol. Use the official train/dev/test splits to compare against published leaderboards. |
| **TuringBench** | Multi-class MGT benchmark from UCL: ~200K news-style samples across 19 machine generators + human (arXiv 2305.17050). Apache-2.0. | HuggingFace `turingbench/TuringBench`; code github.com/TuringBench/TuringBench | Yes — repo ships `TuringBench.zip` (239 MB, pickle) + loader script; the HF script loader is deprecated, so fetch the zip/JSON directly | Pickle zip (loader script provided); text + generator label | 19-generator attribution set — useful for the multi-class variant and for pre-2023 model coverage (GPT-1/2/3, GPT-Neo/J, CTRL, XLNet, Grover, …). |

## Notes for the family-holdout experiment

- **M4 / SemEval-2024 Task 8** are the best public analogues of `data/multifamily/`:
  both pair human and machine text on the same prompts and label the generator, so
  a leave-one-generator-out split is straightforward.
- **RAID** is the strongest robustness test (adversarial attacks, many decoders) but
  is large — filter by `domain` and `model` before training.
- **HC3** and **TuringBench** are small and quick to load; good for sanity baselines
  and for older-generator coverage.
- Licences differ (RAID MIT, TuringBench Apache-2.0, HC3 CC-BY-SA-4.0, M4/M4GT/SemEval
  per their repos) — check before redistribution.

## Sources

- M4 — https://github.com/mbzuai-nlp/M4
- RAID — https://raid-bench.xyz/ · https://huggingface.co/datasets/liamdugan/raid
- HC3 — https://huggingface.co/datasets/Hello-SimpleAI/HC3
- M4GT-Bench — https://github.com/mbzuai-nlp/M4GT-Bench
- SemEval-2024 Task 8 — https://github.com/mbzuai-nlp/SemEval2024-task8
- TuringBench — https://huggingface.co/datasets/turingbench/TuringBench
