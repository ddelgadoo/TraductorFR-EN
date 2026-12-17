"""Vocabulario por idioma y normalización de texto.

Debe mantenerse idéntico al preprocesamiento con el que se entrenó el modelo:
si cambias `normalize_string`, el vocabulario guardado en el checkpoint deja de
coincidir con lo que ve el modelo en inferencia.
"""
from __future__ import annotations

import re
import unicodedata

SOS_token = 0
EOS_token = 1
PAD_token = 2
UNK_token = 3


class Lang:
    """Vocabulario a nivel de palabra (word2index / index2word)."""

    def __init__(self, name: str):
        self.name = name
        self.word2index = {"SOS": 0, "EOS": 1, "PAD": 2, "UNK": 3}
        self.word2count: dict[str, int] = {}
        self.index2word = {0: "SOS", 1: "EOS", 2: "PAD", 3: "UNK"}
        self.n_words = 4  # SOS, EOS, PAD, UNK

    def add_sentence(self, sentence: str) -> None:
        for word in sentence.split(" "):
            self.add_word(word)

    def add_word(self, word: str) -> None:
        if word not in self.word2index:
            self.word2index[word] = self.n_words
            self.word2count[word] = 1
            self.index2word[self.n_words] = word
            self.n_words += 1
        else:
            self.word2count[word] += 1

    @classmethod
    def from_dicts(cls, name: str, word2index: dict, index2word: dict) -> "Lang":
        """Reconstruye un vocabulario desde los diccionarios guardados en el checkpoint."""
        lang = cls(name)
        lang.word2index = dict(word2index)
        lang.index2word = {int(i): w for i, w in index2word.items()}
        lang.n_words = len(lang.word2index)
        return lang


def unicode_to_ascii(s: str) -> str:
    """Quita acentos/diacríticos (NFD + descartar marcas combinantes)."""
    return "".join(
        c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn"
    )


def normalize_string(s: str) -> str:
    """Minúsculas, sin acentos, separa . ! ? y elimina todo lo que no sea letra."""
    s = unicode_to_ascii(s.lower().strip())
    s = re.sub(r"([.!?])", r" \1", s)
    s = re.sub(r"[^a-zA-Z!?]+", r" ", s)
    return s.strip()
