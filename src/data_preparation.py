from __future__ import annotations

import email
import html
import io
import re
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
RANDOM_SEED = 42

SMS_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
SPAMASSASSIN_URLS = {
    "easy_ham": "https://spamassassin.apache.org/old/publiccorpus/20021010_easy_ham.tar.bz2",
    "hard_ham": "https://spamassassin.apache.org/old/publiccorpus/20021010_hard_ham.tar.bz2",
    "spam": "https://spamassassin.apache.org/old/publiccorpus/20021010_spam.tar.bz2",
}


def download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Using cached download: {destination}")
        return
    print(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=60) as response:
        destination.write_bytes(response.read())
    print(f"Saved: {destination}")


def clean_text(text: object) -> str:
    if text is None:
        return ""
    value = str(text)
    value = re.sub(r"<[^>]+>", " ", value)
    value = html.unescape(value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def download_sms_dataset() -> pd.DataFrame:
    zip_path = RAW_DIR / "sms_spam_collection.zip"
    download_file(SMS_URL, zip_path)

    with zipfile.ZipFile(zip_path) as archive:
        text = archive.read("SMSSpamCollection").decode("utf-8")

    rows = []
    for line in text.splitlines():
        parts = line.split("\t", 1)
        if len(parts) != 2:
            continue
        label, message = parts
        message = clean_text(message)
        if message:
            rows.append({
                "text": message,
                "label": "spam" if label.strip().lower() == "spam" else "legitimate",
                "message_type": "sms",
                "source": "UCI SMS Spam Collection",
            })
    return pd.DataFrame(rows)


def extract_email_payload(raw_bytes: bytes) -> str:
    parsed = email.message_from_bytes(raw_bytes)
    if parsed.is_multipart():
        parts = []
        for part in parsed.walk():
            if part.get_content_maintype() != "multipart":
                if part.get_content_type() in {"text/plain", "text/html"}:
                    try:
                        payload = part.get_payload(decode=True)
                        if payload:
                            parts.append(payload.decode(part.get_content_charset() or "utf-8", errors="replace"))
                    except (LookupError, UnicodeDecodeError):
                        continue
        return clean_text("\n".join(parts))
    try:
        payload = parsed.get_payload(decode=True)
        if payload is None:
            return clean_text(parsed.get_payload())
        return clean_text(payload.decode(parsed.get_content_charset() or "utf-8", errors="replace"))
    except (LookupError, UnicodeDecodeError):
        return ""


def download_email_dataset() -> pd.DataFrame:
    rows = []
    for corpus_name, url in SPAMASSASSIN_URLS.items():
        archive_path = RAW_DIR / f"{corpus_name}.tar.bz2"
        download_file(url, archive_path)

        label = "spam" if "spam" in corpus_name else "legitimate"
        with tarfile.open(archive_path, mode="r:bz2") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                text = extract_email_payload(extracted.read())
                if text:
                    rows.append({
                        "text": text,
                        "label": label,
                        "message_type": "email",
                        "source": f"SpamAssassin {corpus_name}",
                    })
    return pd.DataFrame(rows)


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0]
    df["dedup_key"] = df["text"].str.lower().str.replace(r"\s+", " ", regex=True)
    before = len(df)
    df = df.drop_duplicates(subset=["dedup_key"], keep="first")
    df = df.drop(columns=["dedup_key"])
    print(f"Removed duplicate records: {before - len(df)}")
    return df.reset_index(drop=True)


def balance_classes(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["label"].value_counts()
    target_size = int(counts.min())
    balanced_parts = [
        group.sample(n=target_size, random_state=RANDOM_SEED)
        if len(group) > target_size
        else group
        for _, group in df.groupby("label", sort=False)
    ]
    balanced = pd.concat(balanced_parts, ignore_index=True)
    balanced = balanced.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    print(f"Balanced dataset using downsampling to {target_size} records per class.")
    return balanced


def stratified_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    train_df, temporary_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=df["label"],
    )
    validation_df, test_df = train_test_split(
        temporary_df,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temporary_df["label"],
    )
    return {
        "train": train_df.reset_index(drop=True),
        "validation": validation_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


def verify_no_split_overlap(splits: dict[str, pd.DataFrame]) -> None:
    keys = {}
    for split_name, split_df in splits.items():
        normalized = set(split_df["text"].str.lower().str.replace(r"\s+", " ", regex=True))
        keys[split_name] = normalized
    train_test_overlap = keys["train"] & keys["test"]
    train_validation_overlap = keys["train"] & keys["validation"]
    validation_test_overlap = keys["validation"] & keys["test"]
    if train_test_overlap or train_validation_overlap or validation_test_overlap:
        raise RuntimeError("Duplicate text found across dataset splits.")


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    sms_df = download_sms_dataset()
    email_df = download_email_dataset()
    combined_df = pd.concat([sms_df, email_df], ignore_index=True)
    print(f"Combined raw records: {len(combined_df)}")

    combined_df = deduplicate(combined_df)
    combined_df.to_csv(PROCESSED_DIR / "combined_clean.csv", index=False)

    balanced_df = balance_classes(combined_df)
    balanced_df.to_csv(PROCESSED_DIR / "combined_balanced.csv", index=False)

    splits = stratified_split(balanced_df)
    verify_no_split_overlap(splits)

    for split_name, split_df in splits.items():
        split_df.to_csv(PROCESSED_DIR / f"{split_name}.csv", index=False)

    print("\nCleaned imbalanced dataset:")
    print(combined_df["label"].value_counts().to_string())
    print("\nBalanced dataset:")
    print(balanced_df["label"].value_counts().to_string())
    print("\nSplit sizes:")
    for split_name, split_df in splits.items():
        counts = split_df["label"].value_counts().to_dict()
        print(f"{split_name}: {len(split_df)} records - {counts}")
    print(f"\nFiles saved under: {PROCESSED_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
