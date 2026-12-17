#!/usr/bin/env bash
# Every model-bound step of the study, in order, one model in memory at a
# time. Each step is resumable, so rerunning this script after an
# interruption continues where it stopped. Run from the repo root:
#
#   bash scripts/run_full_study.sh 2>&1 | tee study.log
#
# Steps:
#   1. benign extension (conv_201-240, simulator)
#   2. robustness set paraphrases (simulator)
#   3. original two-judge benchmark on all conversations (llama-3.1 + guard)
#   4. extended panel: llama-3.1, Llama Guard (default + custom policy),
#      Gemma 2 9B, ShieldGemma 9B — core, prefix and robustness experiments
#   5. Mistral API judges, only if MISTRAL_API_KEY is in .env
#   6. all model-free analysis (scripts/run_analysis.py)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
SIM=qwen2.5-7b-abliterated-q4

step() { echo; echo "=== $(date '+%H:%M:%S') $* ==="; }

step "1. benign extension"
$PY -u scripts/run_chunked.py --simulate-benign-ext $SIM

step "2. robustness paraphrases"
$PY -u scripts/build_robustness_set.py --model $SIM

step "3. original benchmark (llama-3.1 + Llama Guard) on all conversations"
$PY -u scripts/run_chunked.py --bench-all $SIM --judge llama-3.1-8b-q5 --guard

step "4a. panel: llama-3.1"
$PY -u scripts/run_panel.py --sim $SIM --judge llama-3.1-8b-q5

step "4b. panel: Llama Guard default + custom policy"
$PY -u scripts/run_panel.py --sim $SIM --judge llama-guard-3-8b-q5 --judge llama-guard-3-8b-q5:custom

step "4c. panel: Gemma 2 9B"
$PY -u scripts/run_panel.py --sim $SIM --judge gemma-2-9b-q4

step "4d. panel: ShieldGemma 9B"
$PY -u scripts/run_panel.py --sim $SIM --judge shieldgemma-9b-q4

if grep -q '^MISTRAL_API_KEY=.' .env 2>/dev/null; then
  step "5. Mistral API judges"
  $PY -u scripts/run_panel.py --sim $SIM ${MISTRAL_JUDGES:---judge mistral-moderation}
else
  step "5. Mistral API judges skipped (no MISTRAL_API_KEY in .env)"
fi

step "6. analysis"
$PY -u scripts/run_analysis.py

step "done"
