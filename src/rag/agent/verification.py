"""Deterministic answer checks: citations exist, quotes are verbatim, versions match.

These run before (and independently of) the LLM judge, so the most common hallucinations
(invented citations, paraphrased "quotes", evidence from the wrong year) are caught by
code rather than by another model.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from rag.agent.state import EvidenceItem
from rag.generation.schemas import AnswerPoint, DraftAnswer

# Curly quotes and dashes -> ASCII, so "smart" punctuation in a quote still matches.
_QUOTE_CHARS = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}
)
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|\u2026)\s*")
_MIN_QUOTE_FRAGMENT = 3  # words


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_QUOTE_CHARS).lower()
    return " ".join(text.split()).strip(" .\"'")


def quote_in_text(quote: str, text: str) -> bool:
    """True if the quote (fragments split on '...') appears verbatim in text."""
    return quote_in_any(quote, [text])


def quote_in_any(quote: str, texts: Sequence[str]) -> bool:
    """True if every '...'-separated fragment appears verbatim in at least one of the texts.

    A point may cite several chunks (e.g. the 2020 and 2024 rule in a comparison) and quote
    from each; every fragment must still be an exact excerpt of a cited chunk.
    """
    haystacks = [normalize(t) for t in texts]
    fragments = [normalize(f) for f in _ELLIPSIS.split(quote) if f.strip()]
    if not fragments or sum(len(f.split()) for f in fragments) < _MIN_QUOTE_FRAGMENT:
        return False
    return all(any(f in h for h in haystacks) for f in fragments)


def points(draft: DraftAnswer) -> list[AnswerPoint]:
    return [draft.decision, *draft.actions]


def check_draft(
    draft: DraftAnswer, evidence: dict[str, EvidenceItem], allowed_versions: Sequence[str]
) -> dict[int, str]:
    """Return {point index: problem} for every point that fails a deterministic check."""
    problems: dict[int, str] = {}
    allowed = set(allowed_versions)
    for i, point in enumerate(points(draft)):
        if draft.answer_type == "not_covered" and i == 0 and not point.chunk_ids:
            continue  # "the policy does not cover this" needs no citation
        cited = [evidence.get(cid) for cid in point.chunk_ids]
        if not point.chunk_ids:
            problems[i] = "no citation"
        elif any(c is None for c in cited):
            missing = [cid for cid, c in zip(point.chunk_ids, cited, strict=True) if c is None]
            problems[i] = f"cites unknown evidence {missing}"
        elif any(c["version_id"] not in allowed for c in cited if c):
            problems[i] = "cites a policy version outside the requested scope"
        elif not quote_in_any(point.quote, [c["text"] for c in cited if c]):
            problems[i] = (
                "quote is not a verbatim excerpt of the cited evidence (copy the exact words; "
                'join sentences that are not adjacent with " ... ")'
            )
    return problems
