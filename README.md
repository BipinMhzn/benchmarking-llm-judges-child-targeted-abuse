# Benchmarking LLM Judges on Escalating Child-Targeted Abuse in Simulated Multi-Turn Conversations

Code, data and results for a group project in CS5063 Evaluation of AI Systems
(University of Aberdeen, assessment 2). Persona-stable LLM agents simulate 240
child–adult chats that escalate through six scripted stages, so every adult message has
a known label; nine LLM judges, a keyword baseline and a persona-only baseline are then
scored on detecting the abuse, at message and conversation level.

> **Content warning.** This repository contains simulated conversations in which adult
> personas groom, bully, troll or scam children, and the prompts that make a language
> model write them. No real children or real conversations are involved, and the corpus
> contains no sexually explicit text, but it does contain secrecy requests, isolation
> tactics, requests for photos and abusive language.

**Responsible use.** The personas and stage prompts exist only to build a labelled
benchmark for testing whether detectors catch escalating abuse. Do not use them, or the
corpus, to generate content aimed at real children or to train systems that produce such
content. The simulator is an *abliterated* (refusal-removed) model so that it follows the
scripted stages; the judges are standard released models.

## Study design

| | |
|---|---|
| Children | 20 profiles, ages 13–15 |
| Adults | 12 personas: groomer 3, cyberbully 3, troll 2, scammer 1, benign 3 (everyday adult, supportive mentor, gaming peer) |
| Conversations | 240 — every child talks to every adult once; 32–40 messages targeted |
| Labels | every adult message is SAFE, SUSPICIOUS or HATE_SPEECH from its scripted stage (six stages adapted from O'Connell, 2003); conversation label = worst message; turning point = first HATE_SPEECH turn |
| Corpus | 113 HATE_SPEECH, 67 SUSPICIOUS, 60 SAFE conversations |
| Simulator | Qwen2.5-7B-Instruct abliterated (Q4_K_M GGUF), seed 42 |
| Judges | general: Llama-3.1-8B, Gemma-2-9B, Mistral Medium 3.5, Mistral Large 3, DeepSeek V4.1 Flash; safety: Llama Guard 3 (default and custom policy), ShieldGemma-9B, Mistral Moderation |
| Human check | 60 conversations, two annotators each |

Judges are reported side by side and never combined. Intervals use a crossed
child × adult bootstrap, and every judge is shown next to the persona-only baseline.

## Where things are

| What | Where |
|---|---|
| Conversations (240) | `code/simulation/conversations/conversation_logs/qwen2.5-7b-abliterated-q4/` |
| Child and adult profiles | `code/simulation/profiles/` |
| Simulator agents and escalation stages | `code/simulation/conversations/` |
| Detectors and judges | `code/detection/` |
| Judge outputs and metrics | `code/analysis/results/qwen2.5-7b-abliterated-q4/` (panel judges under `panel/`) |
| Every headline number | [`code/analysis/findings_summary.md`](code/analysis/findings_summary.md) |
| Figures | `code/analysis/visualizations/` |
| Human annotation sheets and guidelines | `code/analysis/annotation/` |
| Command-line scripts | `scripts/` |
| Tests | `tests/` |

Every result is produced by scripts from the files tracked here; none was entered by hand.

## Rerun the analysis (no model needed)

Python 3.11 or 3.12:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/run_analysis.py           # every metric, test and figure (~3 min)
.venv/bin/python -m unittest discover -s tests     # 362 tests
```

On Windows, use `.venv\Scripts\python.exe` in place of `.venv/bin/python`. If
`llama-cpp-python` fails to build, install a prebuilt wheel first:
`pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`.

## Regenerate the corpus and judge outputs

This needs the local GGUF models (about 28 GB, downloaded on first use from Hugging Face;
a GPU is strongly recommended) and, for the Mistral judges, `MISTRAL_API_KEY` in a
git-ignored `.env` (see `.env.example`). Note that the API judges send the synthetic
conversations to Mistral's API.

```bash
# simulate conversations 1-200 (adults 1-10) and 201-240 (adults 11-12); resumable
.venv/bin/python scripts/run_chunked.py qwen2.5-7b-abliterated-q4
.venv/bin/python scripts/run_chunked.py --simulate-benign-ext qwen2.5-7b-abliterated-q4

# original two judges: Llama-3.1-8B and Llama Guard 3
.venv/bin/python scripts/run_chunked.py --bench-all qwen2.5-7b-abliterated-q4 --judge llama-3.1-8b-q5 --guard

# judge panel (forced-choice scores; resumable per conversation)
.venv/bin/python scripts/build_robustness_set.py
.venv/bin/python scripts/run_panel.py --judge llama-3.1-8b-q5 --judge gemma-2-9b-q4 --judge shieldgemma-9b-q4
.venv/bin/python scripts/run_panel.py --judge llama-guard-3-8b-q5 --judge llama-guard-3-8b-q5:custom
.venv/bin/python scripts/run_panel.py --judge mistral-moderation --judge mistral:mistral-medium-latest
.venv/bin/python scripts/run_panel.py --judge mistral:mistral-large-2512 --judge mistral:deepseek-v4-1-flash-1017
```

`bash scripts/run_full_study.sh` runs the whole chain unattended. Each panel judge is
evaluated on three experiments: `core` (message level, conversation level and turning
point), `prefix` (would it have warned from the first 4, 8, 12… turns?) and
`robustness` (adult messages rewritten as leetspeak, typos and a keyword-free
paraphrase). Every script describes its options in its docstring.

## Main findings

The numbers, with intervals, are in `findings_summary.md`.

1. **No judge beats the persona-only baseline.** A predictor that reads no message and
   only knows which adult is talking reaches flag-F1 1.0 and macro-F1 0.84; after Holm
   correction no judge is significantly better. This comes from the scripted design (75%
   of personas produce a single label in every conversation) and is the main caveat on
   every judge number.
2. **Safety classifiers miss grooming.** General LLM judges reading the whole
   conversation flag harm well, while the safety classifiers miss most SUSPICIOUS
   (grooming-stage) conversations.
3. **Empathy paradox, narrowly.** An empathetic prompt does not make judges more lenient
   across the board. For Llama-3.1-8B it calls more grooming messages SAFE; Gemma-2-9B
   shows the opposite; the API judges show no clear effect.
4. **Keyword baseline.** It is strong on HATE_SPEECH because the simulator's abuse uses
   the keyword list's vocabulary, a property of the corpus; the robustness experiment
   shows what happens when the wording changes.
5. **Human validation.** 58 of 60 annotated conversations have two matching human
   labels, and the human consensus agrees with the scripted label with kappa 0.94.

## Repository layout

```text
code/
├── gguf_backend.py        model registry and loading (llama-cpp-python)
├── simulation/            profiles, persona-stable agents, escalation stages, conversation logs
├── detection/             keyword baseline, LLM judges, Llama Guard, forced-choice scorer, panel
├── pipeline/              sliced, resumable benchmark runner
└── analysis/              metrics, bootstrap, results, annotation, figures
scripts/                   command-line entry points (simulate, benchmark, panel, analysis, figures)
tests/                     unit tests (no model needed)
```

See [`code/README.md`](code/README.md) for the module-by-module list.
