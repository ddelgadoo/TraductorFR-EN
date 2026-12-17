#!/usr/bin/env python
"""Convierte la carpeta desempaquetada de un .pt (data.pkl, data/0, ...) en un único .pt.

  python scripts/pack_checkpoint.py checkpoints/mi_carpeta_modelo
  python scripts/pack_checkpoint.py checkpoints/mi_carpeta_modelo -o checkpoints/traductor_fr_en.pt

No es obligatorio: translate/evaluate/plot_attention ya leen la carpeta directamente.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # permite ejecutar sin `pip install -e .`

import argparse

from traductor.checkpoint import load_raw_checkpoint, zip_unpacked_checkpoint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="Carpeta que contiene data.pkl")
    ap.add_argument("-o", "--output", default=str(ROOT / "checkpoints" / "traductor_fr_en.pt"))
    args = ap.parse_args()

    out = zip_unpacked_checkpoint(args.folder, args.output)
    ckpt = load_raw_checkpoint(out)  # verificación: debe cargar y traer las claves esperadas
    cfg = ckpt["config"]
    print(f"OK -> {out}  (d_model={cfg['d_model']}, capas={cfg['num_layers']}, "
          f"vocab fr={cfg['input_vocab_size']}, vocab en={cfg['output_vocab_size']})")


if __name__ == "__main__":
    main()
