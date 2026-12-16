"""
Rule-based priority scorer for customer support tickets.
Scores urgency from raw ticket text and predicted intent, returning the priority
tier (High, Medium, Low), numeric score, and human-readable reasons.
"""

import re
from typing import Any

URGENT_PHRASES = (
    "urgent",
    "asap",
    "immediately",
    "cannot login",
    "can't access",
    "down",
    "not working",
    "charged twice",
    "fraud",
    "data loss",
    "security",
)

ANGER_WORDS = ("worst", "terrible", "unacceptable")

# Intents where a problem means money is stuck or lost, so they get a priority bump.
MONEY_INTENTS = ("payment", "refund")

LOW_IMPACT_PHRASES = (
    "just wondering",
    "when you get a chance",
    "no rush",
)


def _contains_phrase(text_lower: str, phrase: str) -> bool:
    """Match a phrase on word boundaries so substrings like 'download' don't match 'down'."""
    pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
    return re.search(pattern, text_lower) is not None


def _is_mostly_caps(text: str) -> bool:
    """Return True when the message has at least 8 letters and >=60% are uppercase."""
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 8:
        return False
    upper_count = sum(1 for ch in letters if ch.isupper())
    return (upper_count / len(letters)) >= 0.6


def score_priority(text: str, intent: str = "") -> dict[str, Any]:
    """Compute rule-based priority ('High', 'Medium', 'Low'), score, and reasons."""
    score = 0
    reasons: list[str] = []
    text_lower = text.lower()

    for phrase in URGENT_PHRASES:
        if _contains_phrase(text_lower, phrase):
            score += 3
            reasons.append(f"urgent keyword: '{phrase}'")

    if intent in MONEY_INTENTS:
        score += 2
        reasons.append(f"intent={intent}")

    # Anger signals (+1): 3+ exclamation marks, mostly ALL CAPS, or strong negative words.
    anger_hit = False
    if "!!!" in text:
        anger_hit = True
        reasons.append("anger signal: 3+ exclamation marks")
    if _is_mostly_caps(text):
        anger_hit = True
        reasons.append("anger signal: mostly ALL CAPS")
    for word in ANGER_WORDS:
        if _contains_phrase(text_lower, word):
            anger_hit = True
            reasons.append(f"anger signal: '{word}'")
    if anger_hit:
        score += 1

    for phrase in LOW_IMPACT_PHRASES:
        if _contains_phrase(text_lower, phrase):
            score -= 1
            reasons.append(f"low-impact phrase: '{phrase}'")

    if score >= 4:
        priority = "High"
    elif score >= 2:
        priority = "Medium"
    else:
        priority = "Low"

    if not reasons:
        reasons.append("standard inquiry")

    return {
        "priority": priority,
        "score": score,
        "reasons": reasons,
    }
