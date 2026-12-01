"""DocVQA-style ANLS (Average Normalized Levenshtein Similarity), dependency-free."""

from __future__ import annotations

import unicodedata

# note the normalization removes '.' so 1.28 and 12.8 are the same
# TODO: send 1.5-8b flash or something to review answer faithfulness. To ensure 1. LLM output is not impeding accuracy and 2. sanitization is not inflating accuracy.


def normalize_for_anls(s: str) -> str:
    """Normalize for string similarity: lowercase, strip accents, drop spaces and punctuation.

    Keeps only Unicode letters and digits (``str.isalnum()``), so fillers like ``**``, commas,
    and extra spaces do not penalize the score when the underlying tokens match.
    """
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    return "".join(ch for ch in s if ch.isalnum())


def levenshtein(a: str, b: str) -> int:
    """Classic O(len(a)*len(b)) DP; strings are small for DocVQA answers."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins, delete, sub = cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1]


def normalized_similarity(pred: str, gt: str) -> float:
    """NLS = 1 - d / max(len(p), len(g)) on **normalized** strings; both empty → 1.0."""
    p, g = normalize_for_anls(pred), normalize_for_anls(gt)
    if not p and not g:
        return 1.0
    denom = max(len(p), len(g))
    if denom == 0:
        return 1.0
    return 1.0 - levenshtein(p, g) / denom


def anls_for_question(
    prediction: str,
    references: list[str],
    *,
    threshold: float = 0.5,
) -> float:
    """Max reference NLS; zero if best NLS is below ``threshold`` (DocVQA convention)."""
    if not references:
        return 0.0
    best = 0.0
    for ref in references:
        if not ref:
            continue
        if not normalize_for_anls(ref):
            continue
        nls = normalized_similarity(prediction, ref)
        if nls < threshold:
            nls = 0.0
        best = max(best, nls)
    return best
