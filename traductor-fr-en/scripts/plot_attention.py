#!/usr/bin/env python
"""Guarda el mapa de cross-attention para una o varias frases.

  python scripts/plot_attention.py "Tu veux du thé ?" "Elle aime les chats."
  python scripts/plot_attention.py --head 0 --layer 1 "Je ne sais pas."
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # permite ejecutar sin `pip install -e .`

import argparse
import re

from traductor.checkpoint import find_default_checkpoint, load_checkpoint
from traductor.inference import get_device
from traductor.visualize import plot_cross_attention


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40] or "frase"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sentences", nargs="+")
    ap.add_argument("-c", "--checkpoint", default=None)
    ap.add_argument("--layer", type=int, default=-1, help="Capa del decoder (-1 = última)")
    ap.add_argument("--head", type=int, default=None, help="Cabeza (por defecto: promedio)")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    model, src_lang, tgt_lang, config = load_checkpoint(
        args.checkpoint or find_default_checkpoint(ROOT / "checkpoints"), device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in args.sentences:
        path = out_dir / f"attn_{slug(s)}.png"
        plot_cross_attention(model, s, src_lang, tgt_lang, args.layer, args.head,
                             config["max_len"], device, save_path=path)
        print(f"Guardado: {path}")


if __name__ == "__main__":
    main()
