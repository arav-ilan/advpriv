#!/usr/bin/env bash
# ===========================================================================
# run_experiment.sh
#
# Convenience wrapper around the `advpriv` CLI for reproducing the experiments
# described in the accompanying paper:
#
#   "Adversarial Perturbation for Privacy Preservation in Text Inputs"
#   Aravind Ilango, University of Illinois, 2026
#
# Usage
# -----
#   scripts/run_experiment.sh [CONFIG] [EXTRA ARGS...]
#
#   CONFIG       Path to a YAML config (default: configs/default.yaml).
#   EXTRA ARGS   Forwarded verbatim to `advpriv run`
#                (e.g. --limit 50 --experiment-name pilot).
#
# Examples
# --------
#   # Offline reproduction with the deterministic mock backend (no API key):
#   scripts/run_experiment.sh
#
#   # Paper reproduction with real GPT-4 (requires OPENAI_API_KEY):
#   export OPENAI_API_KEY=sk-...
#   scripts/run_experiment.sh configs/openai_gpt4.yaml
#
#   # Quick smoke test on 40 comments:
#   scripts/run_experiment.sh configs/default.yaml --limit 40
#
# Notes
# -----
#   * Results are written under results/<experiment-name>/.
#   * The mock backend (configs/default.yaml) verifies the full pipeline but
#     produces flat, non-representative accuracies by design; the paper's
#     70-88 point drops require configs/openai_gpt4.yaml with real GPT-4.
# ===========================================================================

set -euo pipefail

# Resolve repository root (this script lives in <root>/scripts/).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CONFIG="${1:-configs/default.yaml}"
if [[ $# -gt 0 ]]; then
  shift
fi

if [[ ! -f "${CONFIG}" ]]; then
  echo "error: config not found: ${CONFIG}" >&2
  exit 1
fi

# Prefer the installed console entry point; fall back to module execution
# so the script works even before `pip install -e .`.
if command -v advpriv >/dev/null 2>&1; then
  RUNNER=(advpriv)
else
  RUNNER=(python -m advpriv.cli)
  export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
fi

echo "==> Repository : ${REPO_ROOT}"
echo "==> Config     : ${CONFIG}"
echo "==> Runner     : ${RUNNER[*]}"
echo "==> Extra args : ${*:-(none)}"
echo

exec "${RUNNER[@]}" run --config "${CONFIG}" "$@"
