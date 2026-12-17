"""Carga de pares de oraciones, división train/val/test y tensores."""
from __future__ import annotations

import random
from io import open
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from .vocab import Lang, normalize_string

MAX_LENGTH = 15  # se descartan pares con 15 o más palabras en cualquiera de los lados


def read_pairs(lang1: str, lang2: str, data_dir: str | Path = "data/raw", reverse: bool = True):
    """Lee `<lang1>-<lang2>.txt` (tabulador) y normaliza cada lado.

    Con reverse=True los pares quedan (lang2 -> lang1), es decir fra -> eng.
    Devuelve (input_lang, output_lang, pairs).
    """
    path = Path(data_dir) / f"{lang1}-{lang2}.txt"
    if not path.exists():
        raise FileNotFoundError(f"No encuentro el archivo de datos: {path}")
    print("Reading lines...")
    lines = open(path, encoding="utf-8").read().strip().split("\n")
    pairs = [[normalize_string(s) for s in l.split("\t")] for l in lines]

    if reverse:
        pairs = [list(reversed(p)) for p in pairs]
        return Lang(lang2), Lang(lang1), pairs
    return Lang(lang1), Lang(lang2), pairs


def filter_pair(p) -> bool:
    return len(p[0].split(" ")) < MAX_LENGTH and len(p[1].split(" ")) < MAX_LENGTH


def filter_pairs(pairs):
    return [p for p in pairs if filter_pair(p)]


def split_pairs(pairs, train_ratio: float = 0.8, val_ratio: float = 0.1, seed: int = 42):
    """Mezcla con semilla fija y divide en train / val / test (misma lógica del notebook)."""
    pairs = list(pairs)
    random.Random(seed).shuffle(pairs)
    n = len(pairs)
    train_end = int(train_ratio * n)
    val_end = int((train_ratio + val_ratio) * n)
    return pairs[:train_end], pairs[train_end:val_end], pairs[val_end:]


def load_splits(lang1="eng", lang2="fra", data_dir="data/raw", reverse=True,
                train_ratio=0.8, val_ratio=0.1, seed=42):
    """Solo los pares (sin construir vocabulario). Útil para evaluar un checkpoint."""
    _, _, pairs = read_pairs(lang1, lang2, data_dir, reverse)
    print(f"Read {len(pairs)} sentence pairs")
    pairs = filter_pairs(pairs)
    print(f"Trimmed to {len(pairs)} sentence pairs")
    train, val, test = split_pairs(pairs, train_ratio, val_ratio, seed)
    print(f"Split -> Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    return train, val, test


def vocab_sizes(pairs) -> tuple[int, int]:
    """(tamaño vocab origen, tamaño vocab destino) que resultarían de construirlo con `pairs`."""
    src, tgt = Lang("src"), Lang("tgt")
    for s, t in pairs:
        src.add_sentence(s)
        tgt.add_sentence(t)
    return src.n_words, tgt.n_words


def prepare_data(lang1="eng", lang2="fra", data_dir="data/raw", reverse=True,
                 train_ratio=0.8, val_ratio=0.1, seed=42, vocab_from="train"):
    """Pares + vocabularios para entrenar desde cero.

    vocab_from="train": vocabulario solo con train (recomendado: val/test quedan realmente
                        sin ver; lo desconocido es UNK).
    vocab_from="all":   vocabulario con todos los pares filtrados (así se construyó el
                        checkpoint original; las palabras de val/test existen en el vocab).
    """
    if vocab_from not in ("train", "all"):
        raise ValueError("vocab_from debe ser 'train' o 'all'")
    input_lang, output_lang, pairs = read_pairs(lang1, lang2, data_dir, reverse)
    print(f"Read {len(pairs)} sentence pairs")
    pairs = filter_pairs(pairs)
    print(f"Trimmed to {len(pairs)} sentence pairs")
    train, val, test = split_pairs(pairs, train_ratio, val_ratio, seed)

    vocab_pairs = train if vocab_from == "train" else train + val + test
    print(f"Counting words (vocab_from={vocab_from})...")
    for src, tgt in vocab_pairs:
        input_lang.add_sentence(src)
        output_lang.add_sentence(tgt)
    print(input_lang.name, input_lang.n_words)
    print(output_lang.name, output_lang.n_words)
    print(f"Split -> Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    return input_lang, output_lang, train, val, test

def encode_seq(sentence: str, lang: Lang, max_len: int) -> list[int]:
    """[SOS] + ids + [EOS] + PAD hasta max_len (trunca si hace falta)."""
    w2i = lang.word2index
    unk, sos, eos, pad = w2i["UNK"], w2i["SOS"], w2i["EOS"], w2i["PAD"]
    ids = [w2i.get(tok, unk) for tok in sentence.strip().split()]
    ids = ids[: max(0, max_len - 2)]
    seq = [sos] + ids + [eos]
    if len(seq) < max_len:
        seq += [pad] * (max_len - len(seq))
    return seq


def encode_pairs(pairs, src_lang: Lang, tgt_lang: Lang, max_len: int):
    src = torch.tensor([encode_seq(s, src_lang, max_len) for s, _ in pairs], dtype=torch.long)
    tgt = torch.tensor([encode_seq(t, tgt_lang, max_len) for _, t in pairs], dtype=torch.long)
    return src, tgt


def make_loader(pairs, src_lang, tgt_lang, max_len, batch_size=64, shuffle=False) -> DataLoader:
    src, tgt = encode_pairs(pairs, src_lang, tgt_lang, max_len)
    return DataLoader(TensorDataset(src, tgt), batch_size=batch_size, shuffle=shuffle)
