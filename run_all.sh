#!/usr/bin/env bash
# Runs the whole project from top to bottom. Needs the environment described in README.md.
set -euo pipefail
cd "$(dirname "$0")"
# Without these, training runs out of memory on a 16 GB card when every section has its own length.
export TORCHDYNAMO_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python scripts/00_verify_env.py
python -m pytest -q
python scripts/01_audit_dataset.py
python scripts/02_prepare_data.py

python scripts/03_train.py --targets nolists

for split in valid test; do            # valid first: every choice is made before test is used
  python scripts/04_generate.py --model nolists --split "$split"
  python scripts/04_generate.py --model base --split "$split"
  python scripts/04_generate.py --model base --split "$split" --set mode=full --set inference.batch_size=8 --name base_full_note
  python scripts/05_score.py --split "$split"
done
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
