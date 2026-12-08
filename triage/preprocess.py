"""
Text preprocessing utilities for ticket classification and FAQ keyword search.
Cleans raw ticket text while preserving negation words and normalizing noisy
entities (URLs, emails, order numbers) into placeholder tokens.
"""

import re

EMAIL_RE = re.compile(r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", re.IGNORECASE)
URL_RE = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
ORDER_OR_NUM_RE = re.compile(
    r"(?:\bord[-_]?\d+[a-z0-9-]*\b|#\d+[a-z0-9-]*|\b\d+(?:[.,-]\d+)*\b)",
    re.IGNORECASE,
)

# Expand common negation contractions so negation signals remain explicit tokens.
NEGATION_CONTRACTIONS = (
    (re.compile(r"\bcan't\b", re.IGNORECASE), "cannot"),
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\b([a-z]+)n't\b", re.IGNORECASE), r"\1 not"),
)


def clean(text: str) -> str:
    """Normalize text for NLP: lowercase, mask URLs/emails/numbers, keep negation."""
    if not text:
        return ""

    cleaned = text.lower().strip()

    for pattern, replacement in NEGATION_CONTRACTIONS:
        cleaned = pattern.sub(replacement, cleaned)

    # Use temporary markers so punctuation stripping doesn't remove angle brackets.
    cleaned = EMAIL_RE.sub(" __email__ ", cleaned)
    cleaned = URL_RE.sub(" __url__ ", cleaned)
    cleaned = ORDER_OR_NUM_RE.sub(" __num__ ", cleaned)

    # Replace remaining punctuation with spaces so whitespace tokenization works cleanly.
    cleaned = re.sub(r"[^a-z0-9_\s]", " ", cleaned)

    cleaned = cleaned.replace("__email__", "<email>")
    cleaned = cleaned.replace("__url__", "<url>")
    cleaned = cleaned.replace("__num__", "<num>")

    return re.sub(r"\s+", " ", cleaned).strip()
