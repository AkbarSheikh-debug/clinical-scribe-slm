"""Merge the selected adapter into the base model, convert to GGUF and quantize.

Needs a llama.cpp checkout with llama-quantize built (see README). Set LLAMA_CPP if it is
not in ~/src/llama.cpp.
"""
import _path  # noqa: F401
import os
import subprocess
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from scribe.utils import ROOT, load_config, read_json, write_json

cfg = load_config()
llama_cpp = Path(os.environ.get("LLAMA_CPP", "~/src/llama.cpp")).expanduser()
models = ROOT / cfg["paths"]["models"]
selected = read_json("results/eval_valid.json")["selection"]["selected"]
adapter, merged = models / f"adapter_{selected}", models / "merged_16bit"
full, small = models / "clinical-scribe-f16.gguf", models / f"clinical-scribe-{cfg['export']['quantization']}.gguf"

# Merge into the original 16-bit weights, not the 4-bit ones, to avoid extra rounding error.
source = cfg["export"].get("merge_base", cfg["model"]["name"])
base = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float16)
PeftModel.from_pretrained(base, adapter).merge_and_unload().save_pretrained(merged)
AutoTokenizer.from_pretrained(source).save_pretrained(merged)

subprocess.run([sys.executable, llama_cpp / "convert_hf_to_gguf.py", merged, "--outfile", full, "--outtype", "f16"], check=True)
subprocess.run([llama_cpp / "build/bin/llama-quantize", full, small, cfg["export"]["quantization"]], check=True)

commit = subprocess.run(["git", "-C", llama_cpp, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
report = {"adapter": selected, "file": small.name, "quantization": cfg["export"]["quantization"],
          "f16_mib": round(full.stat().st_size / 2**20, 1), "quantized_mib": round(small.stat().st_size / 2**20, 1),
          "llama_cpp_commit": commit.stdout.strip()}
write_json("results/export.json", report)
print(report)
