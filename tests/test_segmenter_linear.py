"""The sentence segmenter is linear and splits exactly as the 0.1.0 one did.

0.1.0 sliced the whole prefix and searched it from index 0 at every period
boundary, so a 157k-character message with 5,000 headings took ~20 s in the
gateway (a request-borne CPU denial of service). The fix searches a bounded
window with ``pos``/``endpos``; these tests pin both halves of that claim.
"""

from __future__ import annotations

import random
import re
import time

from tekmyra.learned_compressor import segmenter
from tekmyra.learned_compressor.segmenter import segment_sentences
from tekmyra.sentence_boundaries import ABBREVIATIONS

# The 0.1.0 predicate, copied verbatim (as a nested call on the prefix) as the oracle.
_OLD_ONE = re.compile(r"(?:^|(?<=\s))([A-Za-z]{1,7})\.\s*$")
_OLD_TWO = re.compile(r"(?:^|(?<=\s))([A-Za-z]{1,7}\s+[A-Za-z]{1,7})\.\s*$")


def _old_ends_with_abbreviation(
    fragment: str, abbreviations: frozenset[str] = ABBREVIATIONS
) -> bool:
    two = _OLD_TWO.search(fragment)
    if two is not None and two.group(1).lower() in abbreviations:
        return True
    one = _OLD_ONE.search(fragment)
    return one is not None and one.group(1).lower() in abbreviations


def _old_segment(text: str) -> list[tuple[str, int, int, int]]:
    if not text:
        return []
    breaks = []
    for match in re.compile(r"(?<=[.!?\n])\s+").finditer(text):
        if text[match.start() - 1] == "." and _old_ends_with_abbreviation(
            text[: match.start()]
        ):
            continue
        breaks.append((match.start(), match.end()))
    out: list[tuple[str, int, int, int]] = []
    prev_end = 0
    for boundary_start, boundary_end in [*breaks, (len(text), len(text))]:
        segment = text[prev_end:boundary_start]
        seg_start, prev_end = prev_end, boundary_end
        stripped = segment.strip()
        if not stripped:
            continue
        start = seg_start + len(segment) - len(segment.lstrip())
        out.append(
            (
                text[start : start + len(stripped)],
                start,
                start + len(stripped),
                len(out),
            )
        )
    return out


def _new(text: str) -> list[tuple[str, int, int, int]]:
    return [(s.text, s.start, s.end, s.index) for s in segment_sentences(text)]


_ADVERSARIAL = [
    "Dr. Smith went home. He slept.",
    "Dr. Aris Thorne adjusted the lens.",
    "See e.g. the U.S. Army. It won. C.F. Martin. Fig. 3 shows it.",
    "Pi is 3.14. Next 2.5. Wait... what? Really... yes.",
    "Smith et al. found it. Jones et  al. disagreed. Lee et\nal. too.",
    "1st. 2nd. st. St. Louis. ABCDEFG. ABCDEFGH. x. y z.",
    "Mr. Smith. Ms. Lee. Dr. Who. Prof.\x1cX. vs.\x85Y.",
    "Ünïcödé. Dr. Müller. 東京. 日本語。Dr. 李.",
    "Dr.",
    " Dr. x",
    ". . .",
    "x" * 100 + ". Dr. " + " " * 1000 + "et     al. y.",
    "St.\r\nLouis. Inc.  \t \n  Next.",
]


def test_segmentation_identical_to_0_1_0_on_adversarial_and_fuzz() -> None:
    for text in _ADVERSARIAL:
        assert _new(text) == _old_segment(text), text
    rnd = random.Random(20261214)
    ws = [" ", "  ", "\t", "\n", " ", " ", " ", "\x1c", "\x85"]
    toks = sorted(ABBREVIATIONS) + [
        "Dr",
        "U.S",
        "e.g",
        "ET AL",
        "abcdefgh",
        "x",
        "1",
        "?",
        "!",
    ]
    for _ in range(20_000):
        text = "".join(
            rnd.choice(ws)
            if rnd.random() < 0.4
            else rnd.choice(toks) + rnd.choice([".", "", ". "])
            for _ in range(rnd.randint(1, 25))
        )
        assert _new(text) == _old_segment(text), repr(text)


def test_predicate_identical_on_arbitrary_fragments() -> None:
    rnd = random.Random(7)
    parts = ["Dr", "et", "al", "x", ".", " ", "\t", "\n", "abcdefgh", "Inc", "1", " "]
    for _ in range(20_000):
        fragment = "".join(rnd.choice(parts) for _ in range(rnd.randint(0, 12)))
        assert segmenter._ends_with_abbreviation(
            fragment
        ) == _old_ends_with_abbreviation(fragment), repr(fragment)


def test_window_covers_every_match_the_patterns_allow(monkeypatch) -> None:
    # Today's set has no 7-letter token and no multi-space pair, so a too-narrow
    # window would still split correctly by luck. Widen the set to the patterns'
    # limits so the window itself is pinned, not only today's abbreviations.
    wide = ABBREVIATIONS | {
        "abcdefg",
        "abcdefg hijklmn",
        "ab\u2003\u2003\u2003cd",
        "q" + " " * 40 + "r",
        "xy\tz",
    }
    monkeypatch.setattr(segmenter, "_ABBREVIATIONS", wide)
    fragments = [
        "see abcdefg.",
        "abcdefg.",
        "zabcdefg.",
        "see abcdefg hijklmn.",
        "abcdefg hijklmn.",
        "xabcdefg hijklmn.",
        "ok ab\u2003\u2003\u2003cd.",
        "ok q" + " " * 40 + "r.",
        "q" + " " * 40 + "r.",
        " q" + " " * 39 + "r.",
        "it xy\tz.  ",
        "xy\tz.\n",
        "abcdefgh.",
        "a abcdefg hijklmno.",
    ]
    for fragment in fragments:
        assert segmenter._ends_with_abbreviation(
            fragment
        ) == _old_ends_with_abbreviation(fragment, wide), repr(fragment)
    rnd = random.Random(11)
    parts = [
        "abcdefg",
        "hijklmn",
        "q",
        "r",
        "xy",
        "z",
        "ab",
        "cd",
        " ",
        " " * 40,
        "\t",
        "\u2003",
        ".",
        "zz",
    ]
    for _ in range(20_000):
        fragment = "".join(rnd.choice(parts) for _ in range(rnd.randint(0, 8))) + "."
        assert segmenter._ends_with_abbreviation(
            fragment
        ) == _old_ends_with_abbreviation(fragment, wide), repr(fragment)


def test_isspace_is_exactly_the_regex_whitespace_class() -> None:
    # The window walk uses str.isspace where the patterns use \s.
    ws = re.compile(r"\s")
    assert all(
        (ws.match(chr(c)) is not None) == chr(c).isspace() for c in range(0x110000)
    )


def test_5000_headings_segment_in_linear_time() -> None:
    # ~155k characters, 5,000 headings, 10,000 period boundaries. 0.1.0 took ~40 s
    # here on an M-series Mac; the bounded window takes ~0.02 s. 2 s is a wide margin
    # for slow CI and still far below the quadratic time.
    text = "".join(f"## Part {i:04d}\nAlpha. Gamma del.\n" for i in range(5000))
    assert text.count("## ") == 5000 and 150_000 < len(text) < 160_000
    began = time.perf_counter()
    sentences = segment_sentences(text)
    elapsed = time.perf_counter() - began
    assert len(sentences) == 10_000
    assert elapsed < 2.0, f"segment_sentences took {elapsed:.2f}s on {len(text)} chars"
