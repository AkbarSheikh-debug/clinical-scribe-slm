"""QLoRA fine-tuning with Unsloth.

    python scripts/03_train.py --targets grounded   # unsupported facts removed (default)
    python scripts/03_train.py --targets raw        # reference notes as written
"""
import _path  # noqa: F401
import argparse
import time

from unsloth import FastLanguageModel, is_bfloat16_supported  # import before trl/transformers
from unsloth.chat_templates import train_on_responses_only

import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from scribe.prompts import render
from scribe.schema import validate_strict
from scribe.utils import ROOT, load_config, read_jsonl, seed_everything, write_json

parser = argparse.ArgumentParser()
parser.add_argument("--targets", choices=["raw", "grounded"], default="grounded")
args = parser.parse_args()

cfg = load_config()
seed_everything(cfg["seed"])
train_cfg, lora_cfg = cfg["training"], cfg["lora"]

# 1. Base model in 4-bit plus trainable LoRA matrices.
model, tokenizer = FastLanguageModel.from_pretrained(
    cfg["model"]["name"],
    max_seq_length=cfg["model"]["max_seq_length"],
    load_in_4bit=cfg["model"]["load_in_4bit"],
)
model = FastLanguageModel.get_peft_model(
    model,
    r=lora_cfg["r"],
    lora_alpha=lora_cfg["alpha"],
    lora_dropout=lora_cfg["dropout"],
    target_modules=lora_cfg["target_modules"],
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=cfg["seed"],
)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

# 2. Data: the same chat template that evaluation and serving use.
target_key = "note" if args.targets == "raw" else "grounded_note"


def load_split(name):
    rows = read_jsonl(f"{cfg['paths']['data']}/{name}.jsonl")
    return Dataset.from_list([{"text": render(tokenizer, r["dialogue"], r[target_key])} for r in rows])


train_data, valid_data = load_split("train"), load_split("valid")

# 3. Trainer.
use_bf16 = is_bfloat16_supported()  # RTX 5080: True. Colab/Kaggle T4: False, so fp16 is used.
trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=train_data,
    eval_dataset=valid_data,
    args=SFTConfig(
        output_dir=str(ROOT / cfg["paths"]["models"] / f"checkpoints_{args.targets}"),
        dataset_text_field="text",
        max_length=cfg["model"]["max_seq_length"],
        packing=False,
        per_device_train_batch_size=train_cfg["batch_size"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        num_train_epochs=train_cfg["epochs"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["scheduler"],
        warmup_steps=train_cfg["warmup_steps"],
        weight_decay=train_cfg["weight_decay"],
        optim=train_cfg["optimizer"],
        bf16=use_bf16,
        fp16=not use_bf16,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=1,
        seed=cfg["seed"],
        report_to="none",
    ),
)

# 4. Loss only on the assistant's JSON, checked on every row before training starts.
trainer = train_on_responses_only(
    trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")
for dataset in (trainer.train_dataset, trainer.eval_dataset):
    for row in dataset:
        learned = tokenizer.decode([t for t in row["labels"] if t != -100])
        assert learned.rstrip().endswith("<|im_end|>"), "target was truncated"
        assert validate_strict(learned.rstrip().removesuffix("<|im_end|>")), "loss mask is wrong"
print("Loss mask verified. First target:\n", learned[:300])

# 5. Train, measuring validation loss before the first step as the starting point.
start_loss = trainer.evaluate()["eval_loss"]
torch.cuda.reset_peak_memory_stats()
start = time.time()
trainer.train()
seconds = time.time() - start

history = trainer.state.log_history
steps = [h for h in history if "loss" in h]
evals = [h for h in history if "eval_loss" in h and h["step"] > 0]
epochs = [{"epoch": 0, "train_loss": None, "eval_loss": round(start_loss, 6)}]
for number, entry in enumerate(evals, start=1):
    losses = [s["loss"] for s in steps if number - 1 < s["epoch"] <= number]
    epochs.append({"epoch": number, "train_loss": round(sum(losses) / len(losses), 4),
                   "eval_loss": round(entry["eval_loss"], 6)})
best = min(epochs[1:], key=lambda e: e["eval_loss"])
assert best["eval_loss"] < start_loss, "training did not improve validation loss"

adapter_dir = ROOT / cfg["paths"]["models"] / f"adapter_{args.targets}"
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)

report = {
    "base_model": cfg["model"]["name"], "targets": args.targets,
    "train_rows": len(train_data), "valid_rows": len(valid_data),
    "lora": lora_cfg, "training": train_cfg,
    "effective_batch_size": train_cfg["batch_size"] * train_cfg["gradient_accumulation_steps"],
    "optimizer_steps": trainer.state.global_step,
    "trainable_parameters": trainable,
    "precision": "bf16" if use_bf16 else "fp16",
    "gpu": torch.cuda.get_device_name(0),
    "training_seconds": round(seconds, 1),
    "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
    "best_epoch": best["epoch"], "epochs": epochs,
}
write_json(f"results/training_{args.targets}.json", report)
print(report)
