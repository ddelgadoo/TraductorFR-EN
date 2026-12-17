"""Transformer encoder-decoder (pre-norm) escrito desde cero.

IMPORTANTE: los nombres de clases y atributos (src_emb, encoder, res, w_q, ...)
coinciden con los del notebook original, porque los pesos del checkpoint se
cargan por nombre (`state_dict`). Renombrar algo aquí rompe la carga del .pt.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.scale = math.sqrt(d_model)

    def forward(self, ids):  # (B, n) -> (B, n, d_model)
        return self.emb(ids) * self.scale


def attention(q, k, v, mask=None):
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)  # (..., n_q, n_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, h: int):
        super().__init__()
        assert d_model % h == 0, "d_model debe dividirse exactamente en h cabezas"
        self.h, self.d_k = h, d_model // h
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.weights = None  # última matriz de atención (para visualizar)

    def split(self, x):  # (B, n, d_model) -> (B, h, n, d_k)
        B, n, _ = x.shape
        return x.view(B, n, self.h, self.d_k).transpose(1, 2)

    def forward(self, q, k, v, mask=None):
        q, k, v = self.split(self.w_q(q)), self.split(self.w_k(k)), self.split(self.w_v(v))
        out, weights = attention(q, k, v, mask)  # (B, h, n_q, d_k)
        self.weights = weights.detach()
        B, _, n, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, n, self.h * self.d_k)
        return self.w_o(out)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        freq = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)
        self.register_buffer("pe", pe)  # fijo, no se entrena
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # (B, n, d_model)
        return self.drop(x + self.pe[: x.size(1)])


class Residual(nn.Module):
    """x + sublayer(norm(x)): "add & norm" en forma pre-norm."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.drop(sublayer(self.norm(x)))


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.res = nn.ModuleList([Residual(d_model, dropout) for _ in range(2)])

    def forward(self, x, src_mask):
        x = self.res[0](x, lambda t: self.self_attn(t, t, t, src_mask))
        return self.res[1](x, self.ff)


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h)
        self.cross_attn = MultiHeadAttention(d_model, h)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.res = nn.ModuleList([Residual(d_model, dropout) for _ in range(3)])

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.res[0](x, lambda t: self.self_attn(t, t, t, tgt_mask))  # enmascarada
        x = self.res[1](x, lambda t: self.cross_attn(t, memory, memory, src_mask))
        return self.res[2](x, self.ff)


class Transformer(nn.Module):
    def __init__(self, src_emb, tgt_emb, encoder, decoder, enc_norm, dec_norm, generator):
        super().__init__()
        self.src_emb = src_emb
        self.tgt_emb = tgt_emb
        self.encoder = encoder
        self.decoder = decoder
        self.enc_norm = enc_norm
        self.dec_norm = dec_norm
        self.generator = generator

    def encode(self, src, src_mask):
        x = self.src_emb(src)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return self.enc_norm(x)

    def decode(self, tgt, memory, src_mask, tgt_mask):
        x = self.tgt_emb(tgt)
        for layer in self.decoder:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.dec_norm(x)

    def forward(self, src, tgt, src_mask, tgt_mask):
        memory = self.encode(src, src_mask)
        return self.generator(self.decode(tgt, memory, src_mask, tgt_mask))


REQUIRED_CONFIG_KEYS = (
    "d_model", "n_heads", "d_ff", "num_layers", "dropout", "max_len",
    "input_vocab_size", "output_vocab_size",
)


def build_model(config: dict) -> Transformer:
    """Construye el Transformer a partir del dict `config` guardado en el checkpoint."""
    missing = [k for k in REQUIRED_CONFIG_KEYS if k not in config]
    if missing:
        raise KeyError(f"Faltan claves en la configuración del checkpoint: {missing}")

    d_model, n_heads, d_ff = config["d_model"], config["n_heads"], config["d_ff"]
    num_layers, dropout, max_len = config["num_layers"], config["dropout"], config["max_len"]

    src_emb = nn.Sequential(
        TokenEmbedding(config["input_vocab_size"], d_model),
        PositionalEncoding(d_model, dropout=dropout, max_len=max_len),
    )
    tgt_emb = nn.Sequential(
        TokenEmbedding(config["output_vocab_size"], d_model),
        PositionalEncoding(d_model, dropout=dropout, max_len=max_len),
    )
    encoder = nn.ModuleList(
        [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)]
    )
    decoder = nn.ModuleList(
        [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)]
    )
    return Transformer(
        src_emb=src_emb,
        tgt_emb=tgt_emb,
        encoder=encoder,
        decoder=decoder,
        enc_norm=nn.LayerNorm(d_model),
        dec_norm=nn.LayerNorm(d_model),
        generator=nn.Linear(d_model, config["output_vocab_size"]),
    )
