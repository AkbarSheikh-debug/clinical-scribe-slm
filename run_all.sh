#!/usr/bin/env bash
# Runs the whole project from top to bottom. Needs the environment described in README.md.
set -euo pipefail
cd "$(dirname "$0")"

python scripts/00_verify_env.py
python -m pytest -q
python scripts/01_audit_dataset.py
python scripts/02_prepare_data.py

for targets in raw grounded; do
  python scripts/03_train.py --targets "$targets"
done

for model in base raw grounded; do
  python scripts/04_generate.py --model "$model" --split valid
done
python scripts/05_score.py --split valid      # chooses the final adapter, before test is used

for model in base raw grounded; do
  python scripts/04_generate.py --model "$model" --split test
done
python scripts/04_generate.py --model base --no-penalty --split test

python scripts/05_score.py --split test
python scripts/06_find_hallucinations.py
python scripts/07_export_gguf.py

if [ -n "${SKIP_SERVING:-}" ]; then
  echo "Stopping before the Ollama steps (SKIP_SERVING is set)."
  exit 0
fi
ollama create clinical-scribe -f deploy/Modelfile
python scripts/08_serve.py
python scripts/08_serve.py --all
python scripts/05_score.py --split test      # again, now including the GGUF model
