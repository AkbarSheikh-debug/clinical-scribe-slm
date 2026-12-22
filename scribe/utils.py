"""Small helpers shared by every script: config, seeding and file I/O."""
import json
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path="configs/config.yaml"):
    """Return the YAML config as a plain dictionary."""
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def apply_overrides(cfg, overrides):
    """Apply "section.key=value" strings to the config, for one-off experiment runs."""
    for item in overrides or []:
        path, value = item.split("=", 1)
        *parents, key = path.split(".")
        node = cfg
        for parent in parents:
            node = node[parent]
        node[key] = yaml.safe_load(value)
    return cfg


def seed_everything(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def write_json(path, obj):
    target = ROOT / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path):
    with open(ROOT / path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    target = ROOT / path
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
