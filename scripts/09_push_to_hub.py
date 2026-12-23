"""Upload the selected LoRA adapter and a model card to the Hugging Face Hub.

Log in first with `hf auth login`, or put HF_TOKEN in .env.
"""
import _path  # noqa: F401
import argparse

from dotenv import load_dotenv
from huggingface_hub import HfApi

from scribe.utils import ROOT, load_config, read_json

parser = argparse.ArgumentParser()
parser.add_argument("--repo", default="qwen3-4b-clinical-scribe-lora", help="name, or user/name")
parser.add_argument("--dry-run", action="store_true", help="write the model card but upload nothing")
args = parser.parse_args()

load_dotenv(ROOT / ".env")
cfg = load_config()
selected = read_json("results/eval_valid.json")["selection"]["selected"]
training, test = read_json(f"results/training_{selected}.json"), read_json("results/eval_test.json")
base, tuned = test["base"], test[selected]
adapter = ROOT / cfg["paths"]["models"] / f"adapter_{selected}"

card = f"""---
base_model: {cfg['model']['name']}
library_name: peft
license: apache-2.0
language: [en]
datasets: [{cfg['dataset']['name']}]
pipeline_tag: text-generation
tags: [lora, qlora, unsloth, clinical-notes, summarization]
---

# Clinical scribe LoRA for Qwen3-4B

Turns a doctor-patient conversation into a JSON note with `chief_complaint`, `history`,
`medications`, `assessment` and `plan`. It writes **one field per request**; merge the five answers.
Code, evaluation and error analysis: https://github.com/AkbarSheikh-debug/clinical-scribe-slm

**Not for clinical use.** It was trained on {training['train_rows']} single-section examples from ACI-Bench and MTS-Dialog. It invents
facts, including drug names and doses, and {tuned['notes_with_unheard_denials']:.0%} of its test notes are flagged for a "denies ..." statement
about something the rule checker cannot find in the conversation.

## Results on {tuned['examples']} held-out ACI-Bench encounters

| | Base | Fine-tuned |
|---|---|---|
| Valid JSON, exactly five string fields | {base['strict_json']:.1%} | {tuned['strict_json']:.1%} |
| ROUGE-L F1 (invalid output scores 0) | {base['rouge_l']:.3f} | {tuned['rouge_l']:.3f} |
| Unsupported facts per note | {base['unsupported_facts_per_note']:.2f} | {tuned['unsupported_facts_per_note']:.2f} |

## Training

QLoRA with Unsloth: rank {training['lora']['r']}, alpha {training['lora']['alpha']}, learning rate
{training['training']['learning_rate']}, {training['training']['epochs']} epochs (best: {training['best_epoch']}),
effective batch size {training['effective_batch_size']}, {training['training_seconds'] / 60:.1f} minutes on
{training['gpu']}, peak VRAM {training['peak_vram_reserved_gib']} GiB.

## Use

Use `SECTION_SYSTEM_PROMPT` and `build_messages` from `scribe/prompts.py`, with reasoning mode off in the repository, greedy decoding, and a repetition penalty of
{cfg['inference']['repeat_penalty']} over the last {cfg['inference']['repeat_last_n']} tokens. Without the penalty the model often repeats itself.

## Data and licence

[ACI-Bench](https://www.nature.com/articles/s41597-023-02487-3) (Yim et al., 2023) and
[MTS-Dialog](https://github.com/abachaa/MTS-Dialog) (Ben Abacha et al., 2023), both CC BY 4.0. The
five-field targets were derived from the reference notes with rules; they are not clinician labels.
"""
(adapter / "README.md").write_text(card, encoding="utf-8")
print(card)

if not args.dry_run:
    api = HfApi()
    repo = args.repo if "/" in args.repo else f"{api.whoami()['name']}/{args.repo}"
    api.create_repo(repo, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=adapter, commit_message="Upload LoRA adapter and model card")
    print(f"https://huggingface.co/{repo}")
