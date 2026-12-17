"""Pruebas rápidas: no necesitan los datos ni el modelo real."""
import os
import shutil
import zipfile

import pytest
import torch

from traductor.checkpoint import (find_default_checkpoint, load_checkpoint,
                                  save_checkpoint, zip_unpacked_checkpoint)
from traductor.data import encode_seq, split_pairs
from traductor.inference import greedy_decode
from traductor.masks import causal_mask, padding_mask
from traductor.model import build_model
from traductor.vocab import Lang, normalize_string

CONFIG = dict(d_model=32, n_heads=4, d_ff=64, num_layers=2, dropout=0.1, max_len=16)


@pytest.fixture()
def tiny():
    fr, en = Lang("fra"), Lang("eng")
    for s in ["bonjour le monde", "merci beaucoup", "je ne sais pas"]:
        fr.add_sentence(s)
    for s in ["hello the world", "thank you very much", "i do not know"]:
        en.add_sentence(s)
    config = dict(CONFIG, input_vocab_size=fr.n_words, output_vocab_size=en.n_words)
    torch.manual_seed(0)
    return build_model(config).eval(), fr, en, config


def test_normalize_string():
    assert normalize_string("  Où est la gare ? ") == "ou est la gare ?"
    # El punto se elimina (la regex solo conserva letras, ! y ?), igual que en el notebook.
    assert normalize_string("J'ai mangé une pomme.") == "j ai mange une pomme"
    assert normalize_string("Merci beaucoup !") == "merci beaucoup !"


def test_masks():
    ids = torch.tensor([[5, 6, 2, 2]])
    assert padding_mask(ids, 2).shape == (1, 1, 1, 4)
    assert padding_mask(ids, 2)[0, 0, 0].tolist() == [True, True, False, False]
    assert causal_mask(3)[0, 0].tolist() == [[True, False, False], [True, True, False], [True, True, True]]


def test_encode_seq_pads_and_truncates():
    fr = Lang("fra")
    fr.add_sentence("a b c")
    seq = encode_seq("a b zzz", fr, 8)
    assert len(seq) == 8 and seq[0] == 0 and seq[4] == 1 and seq[-1] == 2
    assert seq[3] == 3  # palabra desconocida -> UNK
    assert len(encode_seq("a b c a b c a b c a b c", fr, 6)) == 6


def test_split_is_deterministic():
    pairs = [[str(i), str(i)] for i in range(100)]
    assert split_pairs(pairs, seed=1) == split_pairs(pairs, seed=1)
    tr, va, te = split_pairs(pairs)
    assert (len(tr), len(va), len(te)) == (80, 10, 10)


def test_forward_shapes(tiny):
    model, fr, en, config = tiny
    src = torch.randint(4, fr.n_words, (2, 7))
    tgt = torch.randint(4, en.n_words, (2, 5))
    logits = model(src, tgt, padding_mask(src, 2), causal_mask(5))
    assert logits.shape == (2, 5, en.n_words)


def test_checkpoint_roundtrip_file_and_folder(tiny, tmp_path):
    model, fr, en, config = tiny
    pt = save_checkpoint(tmp_path / "ckpt" / "traductor_fr_en.pt", model, config, fr, en)

    m2, fr2, en2, cfg2 = load_checkpoint(pt)
    assert cfg2 == config and fr2.word2index == fr.word2index
    assert greedy_decode(model, "bonjour le monde", fr, en, 16) == \
        greedy_decode(m2, "bonjour le monde", fr2, en2, 16)

    # Carpeta desempaquetada (lo que queda al descomprimir un .pt)
    folder = tmp_path / "modelo_desempaquetado"
    with zipfile.ZipFile(pt) as zf:
        zf.extractall(tmp_path / "x")
    shutil.move(str(next((tmp_path / "x").iterdir())), folder)
    m3, _, _, cfg3 = load_checkpoint(folder)
    assert cfg3 == config

    # ... y reempaquetada en un único .pt
    repacked = zip_unpacked_checkpoint(folder, tmp_path / "repack.pt")
    assert load_checkpoint(repacked)[3] == config


def test_find_default_checkpoint(tiny, tmp_path):
    model, fr, en, config = tiny
    with pytest.raises(FileNotFoundError):
        find_default_checkpoint(tmp_path)
    save_checkpoint(tmp_path / "otro_nombre.pt", model, config, fr, en)
    assert find_default_checkpoint(tmp_path).name == "otro_nombre.pt"


def test_repack_folder_with_old_timestamps(tiny, tmp_path):
    """Una carpeta salida de descomprimir un .pt puede traer mtime < 1980."""
    model, fr, en, config = tiny
    pt = save_checkpoint(tmp_path / "m.pt", model, config, fr, en)
    with zipfile.ZipFile(pt) as zf:
        zf.extractall(tmp_path / "unz")
    for p in (tmp_path / "unz").rglob("*"):
        os.utime(p, (0, 0))
    out = zip_unpacked_checkpoint(tmp_path / "unz", tmp_path / "again.pt")
    assert load_checkpoint(out)[3] == config

def test_vocab_sizes_and_vocab_from(tmp_path):
    from traductor.data import prepare_data, vocab_sizes

    # solo letras: normalize_string elimina los dígitos
    names = ["".join(c) for c in __import__("itertools").product("abcdefg", repeat=2)][:40]
    lines = [f"w{n} common\tm{n} commun" for n in names]
    (tmp_path / "eng-fra.txt").write_text("\n".join(lines), encoding="utf-8")
    kw = dict(data_dir=tmp_path, reverse=True)
    fr_t, en_t, tr, va, te = prepare_data(vocab_from="train", **kw)
    fr_a, en_a, *_ = prepare_data(vocab_from="all", **kw)
    assert fr_t.n_words < fr_a.n_words            # "all" incluye palabras de val/test
    assert vocab_sizes(tr) == (fr_t.n_words, en_t.n_words)
    assert vocab_sizes(tr + va + te) == (fr_a.n_words, en_a.n_words)