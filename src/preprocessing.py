from __future__ import annotations

import html
import re
from pathlib import Path

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "dataset" / "processed"

URL_PATTERN = re.compile(
    r"\b(?:https?://|www\.)[^\s<>\"]+|\b[\w.-]+\.[a-z]{2,}(?:/[^\s<>\"]*)?",
    re.IGNORECASE,
)
CURRENCY_PATTERN = re.compile(r"[$€£¥₹]")
NUMBER_PATTERN = re.compile(r"\d+")
WHITESPACE_PATTERN = re.compile(r"\s+")
WORD_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
UNUSUAL_CHARACTER_PATTERN = re.compile(
    r"[^\w\s.,!?@#$%&*()_+\-=:;/'\"‘’“”]"
)
SUSPICIOUS_WORDS = {
    "win", "winner", "prize", "cash", "urgent", "free", "claim",
    "password", "bank", "bonus", "reward",
    "lottery", "refund", "credit",
}
GENERIC_MESSAGE_WORDS = {"account", "click", "verify"}

OBFUSCATED_WORDS = {
    "fr33": "free",
    "f r e e": "free",
    "fre3": "free",
    "w1n": "win",
    "c1ick": "click",
    "cl1ck": "click",
    "pr1ze": "prize",
    "ca$h": "cash",
    "0ffer": "offer",
}


def ensure_nltk_resources() -> tuple[set[str], WordNetLemmatizer | None]:
    try:
        stop_words = set(stopwords.words("english"))
        lemmatizer = WordNetLemmatizer()
        return stop_words, lemmatizer
    except LookupError:
        print(
            "NLTK English resources unavailable; using an empty stop-word set "
            "and skipping lemmatization."
        )
        return set(), None


def clean_html(text: object) -> str:
    if text is None:
        return ""
    value = html.unescape(str(text))
    value = re.sub(r"<[^>]+>", " ", value)
    return WHITESPACE_PATTERN.sub(" ", value).strip()


def normalize_obfuscated_words(text: str) -> str:
    value = text.lower()
    for source, replacement in OBFUSCATED_WORDS.items():
        value = re.sub(r"\b" + re.escape(source) + r"\b", replacement, value)
    value = re.sub(r"f[\W_]*r[\W_]*e[\W_]*e", " free ", value)
    value = re.sub(r"([a-z])\1{2,}", r"\1", value)
    return value


def extract_url_features(text: str) -> dict[str, int]:
    urls = URL_PATTERN.findall(text)
    urls = [url for url in urls if len(url) > 0]
    return {
        "url_count": len(urls),
        "has_suspicious_url": int(
            any(
                re.search(r"(?:\.ru|\.tk|\.xyz|\.top|\.click)(?:/|$)", url, re.IGNORECASE)
                or "@" in url
                for url in urls
            )
        ),
    }


def extract_unusual_characters(text: object) -> list[str]:
    value = "" if text is None else str(text)
    return UNUSUAL_CHARACTER_PATTERN.findall(value)


def preprocess_text(
    text: object,
    stop_words: set[str],
    lemmatizer: WordNetLemmatizer | None,
) -> str:
    value = clean_html(text)
    value = normalize_obfuscated_words(value)
    value = URL_PATTERN.sub(" urltoken ", value)
    value = CURRENCY_PATTERN.sub(" currencysymbol ", value)
    value = NUMBER_PATTERN.sub(" numbertoken ", value)
    value = value.lower()
    tokens = WORD_PATTERN.findall(value)
    tokens = [
        token
        for token in tokens
        if token not in stop_words and token not in GENERIC_MESSAGE_WORDS
    ]
    if lemmatizer is not None:
        tokens = [lemmatizer.lemmatize(token) for token in tokens]
    processed = " ".join(tokens)
    if processed:
        return processed
    return " ".join(
        token
        for token in WORD_PATTERN.findall(value)
        if token not in GENERIC_MESSAGE_WORDS
    )


def extract_suspicious_features(text: object) -> dict[str, int]:
    value = "" if text is None else str(text).lower()
    tokens = set(WORD_PATTERN.findall(value))
    suspicious_count = sum(1 for token in tokens if token in SUSPICIOUS_WORDS)
    unusual_char_count = len(extract_unusual_characters(value))
    return {
        "suspicious_word_count": suspicious_count,
        "unusual_character_count": unusual_char_count,
    }


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    stop_words, lemmatizer = ensure_nltk_resources()
    processed = df.copy()
    url_features = processed["text"].map(
        lambda text: extract_url_features("" if text is None else str(text))
    )
    processed["url_count"] = url_features.map(lambda features: features["url_count"])
    processed["has_suspicious_url"] = url_features.map(
        lambda features: features["has_suspicious_url"]
    )
    processed["character_count"] = processed["text"].fillna("").astype(str).str.len()
    processed["word_count"] = processed["text"].fillna("").astype(str).str.split().str.len()
    suspicious_features = processed["text"].map(extract_suspicious_features)
    processed["suspicious_word_count"] = suspicious_features.map(
        lambda features: features["suspicious_word_count"]
    )
    processed["unusual_character_count"] = suspicious_features.map(
        lambda features: features["unusual_character_count"]
    )
    processed["processed_text"] = processed["text"].map(
        lambda text: preprocess_text(text, stop_words, lemmatizer)
    )
    return processed


def main() -> int:
    split_names = ("train", "validation", "test")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for split_name in split_names:
        input_path = DATA_DIR / f"{split_name}.csv"
        if not input_path.exists():
            raise FileNotFoundError(
                f"Missing {input_path}. Run src\\data_preparation.py before Phase 2."
            )
        df = pd.read_csv(input_path)
        processed = preprocess_dataframe(df)
        output_path = DATA_DIR / f"{split_name}_preprocessed.csv"
        processed.to_csv(output_path, index=False)
        print(f"{split_name}: {len(processed)} records -> {output_path}")

    combined = pd.concat(
        [
            pd.read_csv(DATA_DIR / f"{split_name}_preprocessed.csv").assign(split=split_name)
            for split_name in split_names
        ],
        ignore_index=True,
    )
    combined.to_csv(DATA_DIR / "combined_preprocessed.csv", index=False)
    print(f"Combined preprocessed dataset -> {DATA_DIR / 'combined_preprocessed.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
