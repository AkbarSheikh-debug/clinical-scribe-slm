"""Check the GPU and libraries, then load the base model in 4-bit and generate once."""
import _path  # noqa: F401
import platform
import time

from unsloth import FastLanguageModel, is_bfloat16_supported  # import before transformers

import peft
import torch
import transformers
import trl
import unsloth

from scribe.utils import load_config, write_json

cfg = load_config()
assert torch.cuda.is_available(), "A CUDA GPU is required for training."
gpu = torch.cuda.get_device_properties(0)

start = time.time()
model, tokenizer = FastLanguageModel.from_pretrained(
    cfg["model"]["name"],
    max_seq_length=cfg["model"]["max_seq_length"],
    load_in_4bit=cfg["model"]["load_in_4bit"],
)
FastLanguageModel.for_inference(model)
inputs = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Reply with the single word: ready"}],
    add_generation_prompt=True, return_tensors="pt", return_dict=True,
).to("cuda")
out = model.generate(**inputs, max_new_tokens=8, do_sample=False)
reply = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

report = {
    "gpu": gpu.name,
    "vram_gib": round(gpu.total_memory / 2**30, 2),
    "cuda_capability": f"{gpu.major}.{gpu.minor}",
    "bf16_supported": is_bfloat16_supported(),
    "os": platform.platform(),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "transformers": transformers.__version__,
    "trl": trl.__version__,
    "peft": peft.__version__,
    "unsloth": unsloth.__version__,
    "smoke_test_reply": reply,
    "smoke_test_seconds": round(time.time() - start, 1),
}
write_json("results/environment.json", report)
for key, value in report.items():
    print(f"{key:22} {value}")
