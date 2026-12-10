from __future__ import annotations

import re
import unicodedata
from collections import Counter

from src.preprocessing import SUSPICIOUS_WORDS, extract_unusual_characters


URL_PATTERN = re.compile(
    r"\b(?:https?://|www\.)[^\s<>\"]+|\b[\w.-]+\.[a-z]{2,}(?:/[^\s<>\"]*)?",
    re.IGNORECASE,
)


def explain_prediction(text: str, result: dict) -> list[str]:
    explanations = []
    urls = URL_PATTERN.findall(text)
    if urls:
        explanations.append(f"{len(urls)} URL or web address detected.")
    if result["has_suspicious_url"]:
        explanations.append("A suspicious-looking domain pattern was detected.")

    tokens = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())
    suspicious = sorted({token for token in tokens if token in SUSPICIOUS_WORDS})
    if suspicious:
        explanations.append(
            "Suspicious words detected: " + ", ".join(suspicious[:12]) + "."
        )
    if result["unusual_character_count"] > 0:
        unusual_characters = Counter(extract_unusual_characters(text))
        details = []
        for character, count in unusual_characters.items():
            name = unicodedata.name(character, "unnamed character")
            detail = f"{character} ({name}, U+{ord(character):04X})"
            if count > 1:
                detail += f" × {count}"
            details.append(detail)
        explanations.append("Unusual characters detected: " + ", ".join(details) + ".")
    if not explanations:
        explanations.append(
            "No strong suspicious URL, keyword, or character pattern was found."
        )
    return explanations
