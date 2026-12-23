"""Write raw predictions for one model on one split, with greedy decoding.

    python scripts/04_generate.py --model base --split test
    python scripts/04_generate.py --model grounded --split test
"""
import _path  # noqa: F401
import argparse

from scribe.generation import generate, load_model  # imports unsloth first

import torch

from scribe.utils import apply_overrides, load_config, read_jsonl, seed_everything, write_json, write_jsonl

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, help="base, raw, grounded or the name of an ablation run")
parser.add_argument("--run", help="ablation run: write under results/ablation/<run>/")
parser.add_argument("--set", action="append", help="override a config value, as in 03_train.py")
parser.add_argument("--split", choices=["valid", "test"], required=True)
parser.add_argument("--name", help="save the predictions under this name instead of the model name")
parser.add_argument("--no-penalty", action="store_true", help="plain greedy decoding, saved separately")
args = parser.parse_args()

cfg = apply_overrides(load_config(), args.set)
seed_everything(cfg["seed"])
model, tokenizer = load_model(cfg, args.model)
rows = read_jsonl(f"{cfg['paths']['data']}/{args.split}.jsonl")
torch.cuda.reset_peak_memory_stats()
results, seconds = generate(model, tokenizer, rows, cfg, penalty=1.0 if args.no_penalty else None)

name = f"{args.split}_{args.name or args.model}" + ("_no_penalty" if args.no_penalty else "")
if args.run:
    write_jsonl(f"results/ablation/{args.run}/{args.split}.jsonl", results)
    raise SystemExit
write_jsonl(f"results/predictions/{name}.jsonl", results)
generated = sum(r["output_tokens"] for r in results)
write_json(f"results/predictions/{name}_speed.json", {
    "batch_size": cfg["inference"]["batch_size"], "seconds": round(seconds, 1), "output_tokens": generated,
    "tokens_per_second_batched": round(generated / seconds, 1),
    "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
print(f"{seconds:.0f}s, {generated} tokens, {sum(r['truncated'] for r in results)} truncated")
