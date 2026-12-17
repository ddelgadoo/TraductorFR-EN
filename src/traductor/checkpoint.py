"""Guardar / cargar checkpoints.

Formato (igual al del notebook):
    {
      "model_state_dict": ...,
      "config": {d_model, n_heads, d_ff, num_layers, dropout, max_len,
                 input_vocab_size, output_vocab_size},
      "input_word2index": ..., "input_index2word": ...,
      "output_word2index": ..., "output_index2word": ...,
    }

El modelo se reconstruye a partir de `config` y los vocabularios vienen dentro
del archivo: en inferencia NO hacen falta los datos de entrenamiento.

`load_checkpoint` acepta:
  * un archivo .pt, o
  * la carpeta "desempaquetada" de un .pt (data.pkl, data/0, data/1, ..., version),
    que es lo que queda cuando un .pt (en realidad un zip) se descomprime.
"""
from __future__ import annotations

import io
import shutil
import zipfile
from pathlib import Path

import torch

from .model import Transformer, build_model
from .vocab import Lang

DEFAULT_NAME = "traductor_fr_en"
REQUIRED_KEYS = (
    "model_state_dict", "config",
    "input_word2index", "input_index2word",
    "output_word2index", "output_index2word",
)


def save_checkpoint(path, model: Transformer, config: dict, input_lang: Lang, output_lang: Lang):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "input_word2index": input_lang.word2index,
            "input_index2word": input_lang.index2word,
            "output_word2index": output_lang.word2index,
            "output_index2word": output_lang.index2word,
        },
        path,
    )
    return path


# --------------------------------------------------------------------------- #
# Carpeta desempaquetada  <->  archivo .pt
# --------------------------------------------------------------------------- #
def _find_unpacked_root(folder: Path) -> Path | None:
    """Devuelve la carpeta que contiene data.pkl (admite una o más carpetas anidadas)."""
    if (folder / "data.pkl").is_file():
        return folder
    for pkl in sorted(folder.rglob("data.pkl")):
        return pkl.parent
    return None


def is_unpacked_checkpoint(folder: Path) -> bool:
    return folder.is_dir() and _find_unpacked_root(folder) is not None


def zip_unpacked_checkpoint(folder: str | Path, out_file=None):
    """Reempaqueta una carpeta desempaquetada en un zip (sin compresión) tipo .pt.

    Si `out_file` es None devuelve un BytesIO listo para `torch.load`.
    """
    folder = Path(folder)
    root = _find_unpacked_root(folder)
    if root is None:
        raise FileNotFoundError(f"No encuentro data.pkl dentro de {folder}")

    files = [p for p in root.rglob("*") if p.is_file()]
    files.sort(key=lambda p: (p.name != "data.pkl", p.as_posix()))  # data.pkl primero
    prefix = root.name

    target = out_file if out_file is not None else io.BytesIO()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as zf:
        for p in files:
            # Fecha fija: los archivos de un .pt descomprimido suelen traer mtime < 1980,
            # que zipfile no admite si se usa zf.write().
            info = zipfile.ZipInfo(f"{prefix}/{p.relative_to(root).as_posix()}",
                                   date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            big = p.stat().st_size >= 2**31 - 1
            with open(p, "rb") as src, zf.open(info, "w", force_zip64=big) as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
    if out_file is None:
        target.seek(0)
        return target
    return Path(out_file)


def find_default_checkpoint(checkpoints_dir: str | Path = "checkpoints") -> Path:
    """Busca el modelo en `checkpoints/` (archivo .pt o carpeta desempaquetada)."""
    d = Path(checkpoints_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"No existe la carpeta {d}/")
    candidates = [d / f"{DEFAULT_NAME}.pt", d / DEFAULT_NAME]
    candidates += sorted(d.glob("*.pt"))
    candidates += sorted(p for p in d.iterdir() if p.is_dir() and is_unpacked_checkpoint(p))
    if is_unpacked_checkpoint(d):  # los archivos sueltos directamente en checkpoints/
        candidates.append(d)
    for c in candidates:
        if c.is_file() or (c.is_dir() and is_unpacked_checkpoint(c)):
            return c
    raise FileNotFoundError(
        f"No encontré ningún modelo en {d}/. Copia ahí el .pt "
        f"(o la carpeta con data.pkl) — ver checkpoints/README.md"
    )


def load_raw_checkpoint(path: str | Path, device="cpu") -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe: {path}")
    if path.is_dir():
        source = zip_unpacked_checkpoint(path)
    else:
        source = path
    # weights_only=True: el checkpoint solo contiene tensores, dicts, ints y strings.
    ckpt = torch.load(source, map_location=device, weights_only=True)
    missing = [k for k in REQUIRED_KEYS if k not in ckpt]
    if missing:
        raise KeyError(f"El checkpoint no tiene las claves esperadas: {missing}")
    return ckpt


def load_checkpoint(path: str | Path | None = None, device="cpu"):
    """Carga modelo + vocabularios + config. Devuelve (model, src_lang, tgt_lang, config)."""
    path = find_default_checkpoint() if path is None else Path(path)
    ckpt = load_raw_checkpoint(path, device)
    config = ckpt["config"]

    model = build_model(config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    src_lang = Lang.from_dicts("fra", ckpt["input_word2index"], ckpt["input_index2word"])
    tgt_lang = Lang.from_dicts("eng", ckpt["output_word2index"], ckpt["output_index2word"])
    return model, src_lang, tgt_lang, config
