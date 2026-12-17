"""Entrenamiento desde cero (mismos hiperparámetros que el notebook por defecto)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .checkpoint import save_checkpoint
from .data import make_loader, prepare_data
from .inference import get_device
from .masks import causal_mask, padding_mask
from .model import build_model


@dataclass
class TrainConfig:
    # datos
    lang1: str = "eng"
    lang2: str = "fra"
    reverse: bool = True            # True => fra -> eng
    data_dir: str = "data/raw"
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    seed: int = 42
    vocab_from: str = "train"
    # modelo
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 512
    num_layers: int = 3
    dropout: float = 0.1
    max_len: int = 32
    # optimización
    batch_size: int = 64
    lr: float = 3e-4
    epochs: int = 10
    # salida
    output: str = "checkpoints/traductor_fr_en.pt"
    device: str = "auto"


def _run_epoch(model, loader, pad_id, vocab_size, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
            src_mask = padding_mask(src, pad_id).to(device)
            tgt_mask = padding_mask(tgt_in, pad_id).to(device) & causal_mask(tgt_in.size(1)).to(device)

            logits = model(src, tgt_in, src_mask, tgt_mask)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), tgt_out.reshape(-1),
                                   ignore_index=pad_id)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item()
    return total / len(loader)


def train(cfg: TrainConfig):
    torch.manual_seed(cfg.seed)
    device = get_device(cfg.device)

    input_lang, output_lang, train_pairs, val_pairs, test_pairs = prepare_data(
        cfg.lang1, cfg.lang2, cfg.data_dir, cfg.reverse, cfg.train_ratio, cfg.val_ratio, cfg.seed,
        cfg.vocab_from)

    model_config = {
        "d_model": cfg.d_model, "n_heads": cfg.n_heads, "d_ff": cfg.d_ff,
        "num_layers": cfg.num_layers, "dropout": cfg.dropout, "max_len": cfg.max_len,
        "input_vocab_size": len(input_lang.index2word),
        "output_vocab_size": len(output_lang.index2word),
    }
    model = build_model(model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    train_loader = make_loader(train_pairs, input_lang, output_lang, cfg.max_len, cfg.batch_size, True)
    val_loader = make_loader(val_pairs, input_lang, output_lang, cfg.max_len, cfg.batch_size, False)
    pad_id = output_lang.word2index["PAD"]
    vocab_size = model_config["output_vocab_size"]

    history = []
    for epoch in range(1, cfg.epochs + 1):
        tr = _run_epoch(model, train_loader, pad_id, vocab_size, device, optimizer)
        va = _run_epoch(model, val_loader, pad_id, vocab_size, device)
        history.append((tr, va))
        print(f"Epoch {epoch:02d} | Train loss: {tr:.4f} | Val loss: {va:.4f}")

    path = save_checkpoint(cfg.output, model.cpu(), model_config, input_lang, output_lang)
    print(f"Modelo guardado exitosamente en: {path}")
    return model, input_lang, output_lang, history
