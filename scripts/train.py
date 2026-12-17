#!/usr/bin/env python
"""Entrena el Transformer fr -> en desde cero y guarda el checkpoint.

  python scripts/train.py                      # hiperparámetros del notebook
  python scripts/train.py --epochs 20 --output checkpoints/nuevo.pt
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # permite ejecutar sin `pip install -e .`

import argparse
from dataclasses import fields

from traductor.train import TrainConfig, train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = TrainConfig()
    for f in fields(TrainConfig):
        default = getattr(defaults, f.name)
        if isinstance(default, bool):
            ap.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, default=default,
                            type=lambda s: s.lower() in ("1", "true", "yes", "si"),
                            help=f"(default: {default})")
        else:
            ap.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, type=type(default),
                            default=default, help=f"(default: {default})")
    args = ap.parse_args()
    cfg = TrainConfig(**vars(args))
    if not Path(cfg.data_dir).is_absolute():
        cfg.data_dir = str(ROOT / cfg.data_dir)
    if not Path(cfg.output).is_absolute():
        cfg.output = str(ROOT / cfg.output)
    train(cfg)


if __name__ == "__main__":
    main()
