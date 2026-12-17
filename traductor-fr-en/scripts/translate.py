#!/usr/bin/env python
"""Traduce francés -> inglés con un checkpoint entrenado.

Ejemplos:
  python scripts/translate.py "Bonjour, comment ça va ?"
  python scripts/translate.py --interactive
  python scripts/translate.py --file frases_fr.txt
  python scripts/translate.py --show-config
  python scripts/translate.py -c checkpoints/mi_carpeta_modelo "Merci beaucoup !"
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # permite ejecutar sin `pip install -e .`

import argparse

from traductor.checkpoint import find_default_checkpoint, load_checkpoint
from traductor.inference import get_device, greedy_decode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sentences", nargs="*", help="Frases en francés a traducir")
    ap.add_argument("-c", "--checkpoint", default=None,
                    help="Archivo .pt o carpeta desempaquetada (por defecto: se busca en checkpoints/)")
    ap.add_argument("-f", "--file", help="Archivo de texto con una frase por línea")
    ap.add_argument("-i", "--interactive", action="store_true", help="Modo interactivo")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--show-config", action="store_true",
                    help="Muestra la configuración leída del checkpoint y sale")
    args = ap.parse_args()

    device = get_device(args.device)
    ckpt_path = args.checkpoint or find_default_checkpoint(ROOT / "checkpoints")
    model, src_lang, tgt_lang, config = load_checkpoint(ckpt_path, device)
    max_len = config["max_len"]

    print(f"Checkpoint: {ckpt_path}  |  dispositivo: {device}")
    if args.show_config:
        n_params = sum(p.numel() for p in model.parameters())
        print("Configuración (leída del checkpoint):")
        for k, v in config.items():
            print(f"  {k:<18} {v}")
        print(f"  {'parámetros':<18} {n_params:,}")
        return

    def run(sentence):
        return greedy_decode(model, sentence, src_lang, tgt_lang, max_len, device)

    if args.file:
        for line in Path(args.file).read_text(encoding="utf-8").splitlines():
            if line.strip():
                print(f"FR: {line:<40} --> EN: {run(line)}")
    for s in args.sentences:
        print(f"FR: {s:<40} --> EN: {run(s)}")

    if args.interactive or not (args.file or args.sentences):
        print("Modo interactivo (línea vacía o Ctrl+C para salir).")
        try:
            while True:
                s = input("FR> ").strip()
                if not s:
                    break
                print(f"EN> {run(s)}")
        except (KeyboardInterrupt, EOFError):
            print()


if __name__ == "__main__":
    main()
