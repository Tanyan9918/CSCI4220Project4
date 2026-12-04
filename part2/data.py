"""Data and text helpers (no PyTorch needed)."""
import random
import re

import pandas as pd


def load_texts(path, text_column=None, seed=42, max_rows=None):
    """Read the CSV and return (train_texts, val_texts).

    The split is deterministic, so every run uses the same rows.
    """
    df = pd.read_csv(path)
    if text_column is None:
        # Pick the string column with the longest average entry.
        lengths = {}
        for col in df.columns:
            values = df[col].dropna()
            if len(values) and not pd.api.types.is_numeric_dtype(values):
                lengths[col] = values.astype(str).str.len().mean()
        if not lengths:
            raise ValueError("No text column found. Check the CSV or pass --text-column.")
        text_column = max(lengths, key=lengths.get)
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found. Columns: {list(df.columns)}")

    texts = [t.strip() for t in df[text_column].dropna().astype(str) if t.strip()]
    if len(texts) < 10:
        raise ValueError(f"Only {len(texts)} usable rows; need at least 10.")
    random.Random(seed).shuffle(texts)
    if max_rows:
        texts = texts[:max_rows]
    n_val = max(1, len(texts) // 10)
    print(f"Column '{text_column}': {len(texts) - n_val} training rows, {n_val} validation rows")
    return texts[n_val:], texts[:n_val]


SENTENCE_END = re.compile(r"[.!?][\"')\]]*(?=\s|$)")


def first_sentences(text, n=3):
    """Keep at most n complete sentences; return all text if none is complete."""
    ends = [m.end() for m in SENTENCE_END.finditer(text)]
    if not ends:
        return text.strip()
    return text[: ends[:n][-1]].strip()


def count_sentences(text):
    return len(SENTENCE_END.findall(text))
