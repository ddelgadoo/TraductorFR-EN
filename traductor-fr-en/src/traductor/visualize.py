"""Gráficas: mapa de cross-attention y rendimiento por longitud."""
from __future__ import annotations

import torch

from .inference import greedy_decode_ids
from .masks import causal_mask


def plot_cross_attention(model, sentence, src_lang, tgt_lang, layer_idx=-1, head_idx=None,
                         max_len=32, device=None, save_path=None, show=False):
    """Heatmap de cross-attention (decoder -> encoder).

    layer_idx: capa del decoder (-1 = última). head_idx: None promedia las cabezas.
    """
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    device = device or next(model.parameters()).device
    ys, memory, src_mask, src_tokens = greedy_decode_ids(
        model, sentence, src_lang, tgt_lang, max_len, device)

    # Una pasada final sobre la salida completa para capturar los pesos de atención.
    dec_in = ys[:, :-1]
    with torch.no_grad():
        model.decode(dec_in, memory, src_mask, causal_mask(dec_in.size(1)).to(device))
    attn = model.decoder[layer_idx].cross_attn.weights[0].cpu().numpy()  # (h, tgt, src)

    if head_idx is None:
        matrix, head_title = attn.mean(axis=0), "Promedio de cabezas"
    else:
        matrix, head_title = attn[head_idx], f"Cabeza {head_idx}"

    src_labels = ["SOS"] + src_tokens[: max_len - 2] + ["EOS"]
    tgt_labels = [tgt_lang.index2word[i] for i in ys[0, 1:].tolist()]
    shown = [w for w in tgt_labels if w != "EOS"]

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(matrix, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(src_labels)))
    ax.set_xticklabels(src_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(tgt_labels)))
    ax.set_yticklabels(tgt_labels)
    ax.set_xlabel("Entrada (Francés)")
    ax.set_ylabel("Salida predicha (Inglés)")
    ax.set_title(f"Cross-Attention | Capa {layer_idx} | {head_title}\n"
                 f"'{sentence}' → '{' '.join(shown)}'")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return save_path


def plot_length_analysis(summary, save_path=None, show=False):
    """Barras de BLEU y exact-match por longitud (usa el resumen de analyze_errors_by_length)."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{name}\n(n={n})" for name, n, _, _ in summary]
    bleu = [b for _, _, b, _ in summary]
    exact = [e for _, _, _, e in summary]
    x, width = range(len(labels)), 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([i - width / 2 for i in x], bleu, width, label="BLEU Score")
    ax.bar([i + width / 2 for i in x], exact, width, label="Exact Match (%)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Puntaje (0 - 100)")
    ax.set_title("Rendimiento del modelo según longitud de la oración")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return save_path
