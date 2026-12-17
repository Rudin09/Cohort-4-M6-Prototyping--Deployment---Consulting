"""Map a free-text LLM answer to exactly one desk.

Documented rule (applied in order):
  1. Normalise: lower-case, trim, drop surrounding quotes/punctuation/markdown, drop a
     leading "desk:" label.
  2. Exact match against the eight desk names -> that desk.
  3. Otherwise, if exactly ONE desk name appears as a substring -> that desk.
  4. Otherwise -> UNPARSEABLE. Unparseable answers are counted and scored as wrong.
No synonyms or fuzzy matching: anything ambiguous is treated as a failure, not guessed.
"""
import re

from config import DESKS

UNPARSEABLE = "UNPARSEABLE"
_LOWER = {d.lower(): d for d in DESKS}


def normalise(text):
    t = (text or "").strip().lower()
    t = re.sub(r"^[\s\"'`*#>\-]*(desk\s*:)?\s*", "", t)
    return t.strip(" \t\r\n\"'`*.,;:!")


def map_desk(text):
    t = normalise(text)
    if t in _LOWER:
        return _LOWER[t]
    hits = [d for d in DESKS if d.lower() in t]
    return hits[0] if len(hits) == 1 else UNPARSEABLE
