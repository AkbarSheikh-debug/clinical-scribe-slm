"""Run ablation variants (configs/ablation.yaml) and score them on the validation split.

    python scripts/ablation.py                                   # every variant, seed 42
    python scripts/ablation.py baseline no_denial_lists --seeds 43 44
    python scripts/ablation.py --summary                         # only rebuild the table

Finished runs are skipped, so an interrupted study can simply be started again.
"""
import _path  # noqa: F401
import argparse
import shutil
import subprocess
import sys
from statistics import mean, pstdev

import yaml

from scribe.metrics import score_row, summarise
from scribe.utils import ROOT, apply_overrides, load_config, read_json, read_jsonl, write_json

KEYS = ["strict_json", "rouge_l", "rouge_l_content", "unsupported_facts_per_note",
        "notes_with_unheard_denials", "drug_recall", "median_words"]

study = yaml.safe_load((ROOT / "configs/ablation.yaml").read_text(encoding="utf-8"))["variants"]
parser = argparse.ArgumentParser()
parser.add_argument("variants", nargs="*", default=list(study))
parser.add_argument("--seeds", type=int, nargs="+", default=[42])
parser.add_argument("--summary", action="store_true")
args = parser.parse_args()


def step(script, *options):
    """Run one script in its own process, so GPU memory is fully released afterwards."""
    log = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *options],
                         cwd=ROOT, capture_output=True, text=True)
    if log.returncode:
        raise RuntimeError((log.stdout + log.stderr)[-2500:])


def run_one(name, seed):
    run, variant = f"{name}_s{seed}", study[name]
    out = ROOT / "results" / "ablation" / run
    if (out / "metrics.json").exists():
        return
    overrides = [*variant.get("set", []), f"seed={seed}"]
    flags = [x for item in overrides for x in ("--set", item)]
    step("03_train.py", "--targets", variant["targets"], "--run", run, *flags)
    step("04_generate.py", "--model", run, "--run", run, "--split", "valid", *flags)
    cfg = apply_overrides(load_config(), overrides)
    rows = read_jsonl(f"{cfg['paths']['data']}/valid.jsonl")
    preds = {p["sample_id"]: p for p in read_jsonl(f"results/ablation/{run}/valid.jsonl")}
    scores = summarise([score_row(preds[r["sample_id"]], r) for r in rows])
    training = read_json(f"results/ablation/{run}/training.json")
    write_json(f"results/ablation/{run}/metrics.json", {
        "variant": name, "seed": seed, "targets": variant["targets"], "overrides": variant.get("set", []),
        **{k: scores[k] for k in KEYS},
        **{k: training[k] for k in ("best_epoch", "training_seconds", "peak_vram_reserved_gib")}})
    shutil.rmtree(ROOT / cfg["paths"]["models"] / f"checkpoints_{run}", ignore_errors=True)


def summary():
    runs = [read_json(p.relative_to(ROOT).as_posix())
            for p in sorted((ROOT / "results" / "ablation").glob("*/metrics.json"))]
    table = []
    for name in study:
        mine = [r for r in runs if r["variant"] == name]
        if mine:
            table.append({"variant": name, "seeds": len(mine),
                          **{k: round(mean(r[k] for r in mine), 4) for k in KEYS},
                          "rouge_l_std": round(pstdev(r["rouge_l"] for r in mine), 4),
                          "training_seconds": round(mean(r["training_seconds"] for r in mine), 1),
                          "peak_vram_reserved_gib": max(r["peak_vram_reserved_gib"] for r in mine)})
    write_json("results/ablation/summary.json", table)
    print(f"{'variant':17}{'seeds':>6}{'json':>7}{'rougeL':>8}{'std':>7}{'unsup':>7}{'denial':>8}{'drugs':>7}{'words':>7}{'sec':>6}")
    for t in table:
        print(f"{t['variant']:17}{t['seeds']:>6}{t['strict_json']:>7.2f}{t['rouge_l']:>8.3f}{t['rouge_l_std']:>7.3f}"
              f"{t['unsupported_facts_per_note']:>7.2f}{t['notes_with_unheard_denials']:>8.2f}{t['drug_recall']:>7.2f}"
              f"{t['median_words']:>7.0f}{t['training_seconds']:>6.0f}")


if not args.summary:
    for seed in args.seeds:
        for name in args.variants:
            try:
                run_one(name, seed)
                print(f"RESULT {name} seed {seed} done", flush=True)
            except RuntimeError as error:  # one failed variant must not stop the study
                print(f"FAILED {name} seed {seed}:\n{error}", flush=True)
summary()
