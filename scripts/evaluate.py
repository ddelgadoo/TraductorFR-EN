#!/usr/bin/env python
"""Evalúa un checkpoint: BLEU en val/test y análisis de errores por longitud.

Reconstruye una partición 80/10/10 (semilla 42) a partir de data/raw/eng-fra.txt. Solo es un
conjunto realmente "no visto" si el checkpoint se entrenó con esa misma partición (p. ej. con
scripts/train.py); el script avisa si el vocabulario del checkpoint no coincide.

  python scripts/evaluate.py                    # test, 500 frases
  python scripts/evaluate.py --split val --n 1000
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # permite ejecutar sin `pip install -e .`

import argparse
import random

from traductor.checkpoint import find_default_checkpoint, load_checkpoint
from traductor.data import load_splits, vocab_sizes
from traductor.evaluate import analyze_errors_by_length, evaluate_bleu
from traductor.inference import get_device
from traductor.visualize import plot_length_analysis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--checkpoint", default=None)
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--n", type=int, default=500, help="Número de frases a evaluar")
    ap.add_argument("--seed", type=int, default=42, help="Semilla de la partición (la del entrenamiento)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--plot", default=str(ROOT / "outputs" / "rendimiento_por_longitud.png"),
                    help="Ruta de la gráfica por longitud ('' para no generarla)")
    args = ap.parse_args()

    device = get_device(args.device)
    model, src_lang, tgt_lang, config = load_checkpoint(
        args.checkpoint or find_default_checkpoint(ROOT / "checkpoints"), device)

    train_p, val_p, test_p = load_splits(data_dir=args.data_dir, seed=args.seed)
    ckpt_vocab = (config["input_vocab_size"], config["output_vocab_size"])
    if vocab_sizes(train_p) != ckpt_vocab:
        print("\nADVERTENCIA: el vocabulario del checkpoint "
              f"{ckpt_vocab} no coincide con el de una partición train-only (semilla {args.seed}).")
        if vocab_sizes(train_p + val_p + test_p) == ckpt_vocab:
            print("  Coincide con un vocabulario construido sobre TODOS los pares filtrados: este modelo no se\n"
                  "  entrenó con la partición reconstruida aquí, así que parte de 'val'/'test' pudo verse en\n"
                  "  entrenamiento y el BLEU puede salir inflado. Úsalo como referencia, no como medida limpia.\n")
        else:
            print("  Se entrenó con otros datos o filtros; el BLEU de esta partición puede no ser comparable.\n")

    pairs = {"train": train_p, "val": val_p, "test": test_p}[args.split]
    sample = random.Random(0).sample(pairs, min(args.n, len(pairs)))

    max_len = config["max_len"]
    evaluate_bleu(model, sample, src_lang, tgt_lang, max_len, device, name=args.split.upper())
    summary, _ = analyze_errors_by_length(model, sample, src_lang, tgt_lang, max_len, device)
    if args.plot and summary:
        Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        plot_length_analysis(summary, save_path=args.plot)
        print(f"Gráfica guardada en {args.plot}")


if __name__ == "__main__":
    main()