"""Métricas: BLEU y análisis de errores por longitud de frase."""
from __future__ import annotations

import random

from .inference import greedy_decode
from .vocab import normalize_string

LENGTH_BUCKETS = (
    ("Cortas (1-3 pal.)", 1, 3),
    ("Medias (4-6 pal.)", 4, 6),
    ("Largas (7+ pal.)", 7, 10**9),
)


def evaluate_bleu(model, pairs, src_lang, tgt_lang, max_len=32, device=None, name=""):
    """BLEU de corpus (0-100) con greedy decoding sobre `pairs` = [(fr, en), ...]."""
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

    references, hypotheses = [], []
    for src_sent, tgt_sent in pairs:
        pred = greedy_decode(model, src_sent, src_lang, tgt_lang, max_len, device)
        references.append([normalize_string(tgt_sent).split()])
        hypotheses.append(pred.split())

    score = corpus_bleu(references, hypotheses,
                        smoothing_function=SmoothingFunction().method1) * 100
    tag = f"[{name}] " if name else ""
    print(f"BLEU Score {tag}({len(pairs)} frases): {score:.2f} / 100")
    return score


def analyze_errors_by_length(model, pairs, src_lang, tgt_lang, max_len=32, device=None,
                             n_examples=5, seed=0):
    """BLEU y exact-match por longitud de la frase en francés + ejemplos de errores.

    Devuelve (resumen, errores) donde resumen = [(nombre, n, bleu, exact_match), ...].
    """
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

    buckets = {name: [] for name, _, _ in LENGTH_BUCKETS}
    errors = []
    for src_sent, tgt_sent in pairs:
        tgt_norm = normalize_string(tgt_sent)
        pred = greedy_decode(model, src_sent, src_lang, tgt_lang, max_len, device)
        length = len(normalize_string(src_sent).split())
        for name, lo, hi in LENGTH_BUCKETS:
            if lo <= length <= hi:
                buckets[name].append((tgt_norm.split(), pred.split()))
                break
        if pred != tgt_norm:
            errors.append((src_sent, tgt_norm, pred, length))

    smooth = SmoothingFunction().method1
    summary = []
    print("=== Resumen por longitud de frase ===")
    for name, items in buckets.items():
        if not items:
            continue
        refs = [[r] for r, _ in items]
        hyps = [h for _, h in items]
        bleu = corpus_bleu(refs, hyps, smoothing_function=smooth) * 100
        exact = sum(1 for r, h in items if r == h) / len(items) * 100
        summary.append((name, len(items), bleu, exact))
        print(f"{name:<18} | n={len(items):<4} | BLEU: {bleu:5.2f} | Exact Match: {exact:5.1f}%")

    print("\n=== Ejemplos de errores (referencia vs. predicción) ===")
    rng = random.Random(seed)
    for src, ref, pred, length in rng.sample(errors, min(n_examples, len(errors))):
        print(f"[{length} pal.] FR: {src}\n          REF: {ref}\n          MOD: {pred}\n")
    return summary, errors
