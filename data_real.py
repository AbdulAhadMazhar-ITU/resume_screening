"""
Load the public Kaggle-Resume dataset (Hugging Face mirror).

Source: Divyaamith/Kaggle-Resume — resume text scraped from LiveCareer-style
templates, labeled by job category (24 classes). See dataset card for license
and limitations.
"""
from __future__ import annotations

import pandas as pd
from datasets import load_dataset

from config import HF_RESUME_DATASET_ID, MIN_RESUME_CHARS

__all__ = ["load_resume_category_dataframe"]


def load_resume_category_dataframe(
    target_positive_category: str = "INFORMATION-TECHNOLOGY",
) -> pd.DataFrame:
    """
    Returns columns: text, category, label.
    label == 1 iff category matches target_positive_category (binary screening
    for “does this resume belong to candidates in that career bucket?”).
    """
    ds = load_dataset(HF_RESUME_DATASET_ID, split="train")
    texts: list[str] = []
    cats: list[str] = []
    for row in ds:
        t = (row.get("Resume_str") or "").strip()
        if len(t) < MIN_RESUME_CHARS:
            continue
        texts.append(t)
        cats.append(str(row["Category"]).strip().upper())

    df = pd.DataFrame({"text": texts, "category": cats})
    target = target_positive_category.strip().upper()
    df["label"] = (df["category"] == target).astype(int)
    return df
