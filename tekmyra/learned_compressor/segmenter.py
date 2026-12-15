"""Sentence segmentation with original-offset tracking."""

from __future__ import annotations

import re
from dataclasses import dataclass

from tekmyra.sentence_boundaries import ABBREVIATIONS as _ABBREVIATIONS

_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?\n])\s+")
# Final one- or two-token run ending in a period, e.g. "Dr." or "et al.".
# The token must be whitespace-delimited (or start the fragment): without
# that boundary, ordinal endings match abbreviation entries ("1st." ends
# with "st") and sentences wrongly merge — adversarial QA, 2026-08-02.
# Allowing start-of-fragment is a deliberate, one-directional improvement
# over the baseline splitter's strict (?<=\s), which fails to protect an
# abbreviation at position 0 ("Dr. Smith..." opening a document).
_FINAL_TOKEN_RE = re.compile(r"(?:^|(?<=\s))([A-Za-z]{1,7})\.\s*$")
_FINAL_TWO_TOKEN_RE = re.compile(r"(?:^|(?<=\s))([A-Za-z]{1,7}\s+[A-Za-z]{1,7})\.\s*$")


@dataclass(frozen=True)
class Sentence:
    text: str
    start: int
    end: int
    index: int


# Longest token either pattern accepts, from the ``{1,7}`` quantifiers above.
_MAX_TOKEN = 7


def _is_ascii_letter(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z")


def _abbreviation_window_start(text: str, end: int) -> int:
    """Earliest index at which either final-token pattern can start a match
    in ``text[:end]``, where ``text[end - 1]`` is the period both need.

    A one-token match starts at the letter run just before the period. A
    two-token match starts at the letter run just before the whitespace run
    that precedes it, and that run is at most ``_MAX_TOKEN`` letters long.
    So a window from ``_MAX_TOKEN`` characters before that whitespace run
    holds every possible match start. Each whitespace run walked here sits
    directly before the letters of one period, so across one text every
    character is walked a bounded number of times: segmentation is linear.
    """
    q = end - 1
    while q > 0 and end - 1 - q <= _MAX_TOKEN and _is_ascii_letter(text[q - 1]):
        q -= 1
    if not 1 <= end - 1 - q <= _MAX_TOKEN:
        return q  # no letter token of an accepted length: neither pattern can match
    r = q
    # str.isspace is exactly the set ``\s`` matches on str patterns
    # (both are Py_UNICODE_ISSPACE); a test pins that over every code point.
    while r > 0 and text[r - 1].isspace():
        r -= 1
    return max(0, r - _MAX_TOKEN)


def _ends_with_abbreviation(text: str, end: int | None = None) -> bool:
    r"""True when the trailing period of ``text[:end]`` belongs to an abbreviation.

    "Dr. Aris Thorne adjusted the lens." must stay ONE sentence: splitting
    after "Dr." leaves a bare-title fragment whose repetitions the selector
    then treats as a duplicate family (the Slice-4 repetition-collapse
    defect). The abbreviation set is shared with the baseline splitter so
    the two segmenters cannot drift apart.

    The patterns run on ``text`` with ``pos``/``endpos`` instead of on a
    sliced prefix: with ``endpos`` the string ends at ``end`` for ``$``,
    and ``^`` matches only at index 0 of ``text``, never at ``pos``, while
    the ``(?<=\s)`` lookbehind still sees the character before ``pos``.
    That is exactly the match set of ``search(text[:end])`` restricted to
    the window that can hold a match, so the result is unchanged and the
    work per boundary is bounded (the old slice-and-search was quadratic).
    """
    if end is None:
        end = len(text)
    # Both patterns end in ``\.\s*$``: find the period before trailing space.
    period_end = end
    while period_end > 0 and text[period_end - 1].isspace():
        period_end -= 1
    if period_end == 0 or text[period_end - 1] != ".":
        return False
    start = _abbreviation_window_start(text, period_end)
    two = _FINAL_TWO_TOKEN_RE.search(text, start, end)
    if two is not None and two.group(1).lower() in _ABBREVIATIONS:
        return True
    one = _FINAL_TOKEN_RE.search(text, start, end)
    return one is not None and one.group(1).lower() in _ABBREVIATIONS


def segment_sentences(text: str) -> list[Sentence]:
    """Split text into sentences and record original character offsets."""
    if not text:
        return []

    breaks: list[tuple[int, int]] = []
    for match in _SENTENCE_BREAK_RE.finditer(text):
        # The lookbehind character is the last char before the whitespace.
        # Only a '.' boundary can belong to an abbreviation; '!', '?', and
        # newline boundaries always split.
        if text[match.start() - 1] == "." and _ends_with_abbreviation(
            text, match.start()
        ):
            continue
        breaks.append((match.start(), match.end()))

    sentences: list[Sentence] = []
    prev_end = 0
    for boundary_start, _boundary_end in [*breaks, (len(text), len(text))]:
        segment = text[prev_end:boundary_start]
        segment_start = prev_end
        prev_end = _boundary_end
        stripped = segment.strip()
        if not stripped:
            continue
        lead = len(segment) - len(segment.lstrip())
        start = segment_start + lead
        end = start + len(stripped)
        sentences.append(
            Sentence(
                text=text[start:end],
                start=start,
                end=end,
                index=len(sentences),
            )
        )
    return sentences
