"""Decodificación greedy y traducción de frases."""
from __future__ import annotations

import torch

from .masks import causal_mask, padding_mask
from .vocab import Lang, normalize_string


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _encode_source(sentence: str, src_lang: Lang, max_len: int, device):
    tokens = normalize_string(sentence).split()
    unk = src_lang.word2index["UNK"]
    ids = [src_lang.word2index.get(t, unk) for t in tokens]
    ids = [src_lang.word2index["SOS"]] + ids[: max_len - 2] + [src_lang.word2index["EOS"]]
    src = torch.tensor([ids], dtype=torch.long, device=device)
    mask = padding_mask(src, src_lang.word2index["PAD"]).to(device)
    return src, mask, tokens


@torch.no_grad()
def greedy_decode_ids(model, sentence: str, src_lang: Lang, tgt_lang: Lang,
                      max_len: int = 32, device=None):
    """Devuelve (ids generados incluyendo SOS y, si salió, EOS; memory; src_mask; tokens_src)."""
    model.eval()
    device = device or next(model.parameters()).device
    src, src_mask, tokens = _encode_source(sentence, src_lang, max_len, device)

    sos, eos = tgt_lang.word2index["SOS"], tgt_lang.word2index["EOS"]
    ys = torch.tensor([[sos]], dtype=torch.long, device=device)
    memory = model.encode(src, src_mask)

    for _ in range(max_len - 1):
        tgt_mask = causal_mask(ys.size(1)).to(device)
        out = model.decode(ys, memory, src_mask, tgt_mask)
        next_id = model.generator(out[:, -1, :]).argmax(dim=-1).item()
        ys = torch.cat([ys, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)
        if next_id == eos:
            break
    return ys, memory, src_mask, tokens


def greedy_decode(model, sentence: str, src_lang: Lang, tgt_lang: Lang,
                  max_len: int = 32, device=None) -> str:
    """Traduce una frase (fr -> en) y devuelve el texto en inglés."""
    ys, _, _, _ = greedy_decode_ids(model, sentence, src_lang, tgt_lang, max_len, device)
    eos, pad = tgt_lang.word2index["EOS"], tgt_lang.word2index["PAD"]
    words = []
    for idx in ys[0, 1:].tolist():
        if idx == eos:
            break
        if idx != pad:
            words.append(tgt_lang.index2word[idx])
    return " ".join(words)


def translate_many(model, sentences, src_lang, tgt_lang, max_len=32, device=None):
    return [greedy_decode(model, s, src_lang, tgt_lang, max_len, device) for s in sentences]
