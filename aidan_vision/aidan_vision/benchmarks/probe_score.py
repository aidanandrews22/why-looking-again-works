"""Strict multiple-choice scoring for the locked visual probe."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from ..server_protocol import has_thought_marker

_PREDICTION_RE = re.compile(r"^(?:\(([A-F])\)|([A-F])\.?)$", re.IGNORECASE)
# Same rule as the locked 2026-08-09 leading-label diagnostic.
_LEADING_RE = re.compile(r"^\s*(?:\(([A-F])\)|([A-F])(?:[.)])?)(?:\s|$)", re.IGNORECASE)
_EXPECTED_RE = re.compile(r"^[A-F]$")


@dataclass(frozen=True)
class OptionScore:
    raw_prediction: str
    expected_label: str
    parsed_label: str | None
    parse_ok: bool
    correct: bool

    def to_dict(self) -> dict:
        return asdict(self)


def parse_option_label(text: str) -> str | None:
    match = _PREDICTION_RE.fullmatch(str(text).strip())
    if match is None:
        return None
    return (match.group(1) or match.group(2)).upper()


def parse_leading_option_label(text: str) -> str | None:
    """Leading option with optional trailing choice text; thought-channel leakage is rejected."""
    if has_thought_marker(str(text)):
        return None
    match = _LEADING_RE.match(str(text))
    if match is None:
        return None
    return (match.group(1) or match.group(2)).upper()


def score_option(prediction: str, expected_label: str) -> OptionScore:
    return _score(prediction, expected_label, parse_option_label)


def score_leading_option(prediction: str, expected_label: str) -> OptionScore:
    return _score(prediction, expected_label, parse_leading_option_label)


def _score(prediction: str, expected_label: str, parse) -> OptionScore:
    expected = str(expected_label).strip().upper()
    if _EXPECTED_RE.fullmatch(expected) is None:
        raise ValueError(
            f"expected_label must be one bare letter A-F, got {expected_label!r}"
        )
    parsed = parse(prediction)
    return OptionScore(
        raw_prediction=str(prediction),
        expected_label=expected,
        parsed_label=parsed,
        parse_ok=parsed is not None,
        correct=parsed == expected if parsed is not None else False,
    )
