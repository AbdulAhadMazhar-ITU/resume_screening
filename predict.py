"""
Load trained classifier + sentence encoder for resume screening.
"""
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer

from config import CLASSIFIER_PATH, EMBEDDING_MODEL_NAME, META_PATH


class ResumeScreener:
    def __init__(self):
        if not CLASSIFIER_PATH.exists():
            raise FileNotFoundError(
                f"Missing {CLASSIFIER_PATH}. Run: python train.py"
            )
        self._clf = joblib.load(CLASSIFIER_PATH)
        meta_name = EMBEDDING_MODEL_NAME
        self.meta: dict[str, Any] = {}
        if META_PATH.exists():
            with open(META_PATH, encoding="utf-8") as f:
                self.meta = json.load(f)
                meta_name = self.meta.get("embedding_model", EMBEDDING_MODEL_NAME)
        self._embedder = SentenceTransformer(meta_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._embedder.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        )

    def proba_shortlist(self, texts: list[str]) -> np.ndarray:
        X = self.embed(texts)
        return self._clf.predict_proba(X)[:, 1]

    def predict(self, text: str) -> dict[str, Any]:
        text = (text or "").strip()
        if not text:
            return {
                "decision": "Reject",
                "prob_shortlist": 0.0,
                "prob_reject": 1.0,
            }
        p = float(self.proba_shortlist([text])[0])
        decision = "Shortlist" if p >= 0.5 else "Reject"
        return {
            "decision": decision,
            "prob_shortlist": p,
            "prob_reject": 1.0 - p,
        }

    def rank_candidates(
        self, resumes: list[str], ids: list[str | None] | None = None
    ) -> list[dict[str, Any]]:
        if not resumes:
            return []
        ids = ids or [None] * len(resumes)
        if len(ids) != len(resumes):
            raise ValueError("ids must match resumes length")
        probs = self.proba_shortlist([r or "" for r in resumes])
        rows = []
        for i, (raw, pid) in enumerate(zip(resumes, ids)):
            p = float(probs[i])
            rows.append(
                {
                    "rank": 0,
                    "id": pid if pid is not None else f"Candidate {i + 1}",
                    "text_preview": (raw or "")[:200] + ("…" if len(raw or "") > 200 else ""),
                    "decision": "Shortlist" if p >= 0.5 else "Reject",
                    "prob_shortlist": p,
                }
            )
        rows.sort(key=lambda r: r["prob_shortlist"], reverse=True)
        for idx, r in enumerate(rows, start=1):
            r["rank"] = idx
        return rows


def load_screener() -> ResumeScreener:
    return ResumeScreener()
