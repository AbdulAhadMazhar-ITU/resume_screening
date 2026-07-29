"""
Visualize model evaluation results.
Loads both trained models (Logistic Regression + AdaBoost) + real dataset,
re-creates the same test split, and generates all evaluation charts.

Run:  python visualize.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("TkAgg")  # interactive backend so plt.show() works
import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split

from config import CLASSIFIER_PATH, EMBEDDING_MODEL_NAME, META_PATH, MODELS_DIR
from data_real import load_resume_category_dataframe

ADABOOST_PATH = MODELS_DIR / "adaboost_classifier.joblib"


def split_three_way(X, y, random_state=42):
    """70% train, 15% val, 15% test — same splits as train.py."""
    X_tr_val, X_te, y_tr_val, y_te = train_test_split(
        X, y, test_size=0.15, random_state=random_state, stratify=y
    )
    val_ratio = 0.15 / (1.0 - 0.15)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr_val, y_tr_val, test_size=val_ratio, random_state=random_state, stratify=y_tr_val
    )
    return X_tr, X_val, X_te, y_tr, y_val, y_te


def print_metrics(name, y_true, y_pred, y_proba):
    print(f"\n{'='*55}")
    print(f"  {name}")
    print("="*55)
    print(classification_report(y_true, y_pred, target_names=["Reject (0)", "Shortlist (1)"], digits=3))
    print(f"  Accuracy:           {accuracy_score(y_true, y_pred):.4f}")
    print(f"  Precision:          {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"  Recall:             {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"  F1:                 {f1_score(y_true, y_pred, zero_division=0):.4f}")
    if len(np.unique(y_true)) > 1:
        print(f"  ROC-AUC:            {roc_auc_score(y_true, y_proba):.4f}")
        print(f"  Avg Precision (AP): {average_precision_score(y_true, y_proba):.4f}")


def main():
    # ── Load trained classifiers ──
    if not CLASSIFIER_PATH.exists():
        print(f"ERROR: No trained LR model found at {CLASSIFIER_PATH}")
        print("Run `python train.py` first.")
        return

    clf_lr = joblib.load(CLASSIFIER_PATH)
    has_ada = ADABOOST_PATH.exists()
    clf_ada = joblib.load(ADABOOST_PATH) if has_ada else None
    if not has_ada:
        print("WARNING: AdaBoost model not found — showing LR only. Run `python train.py` first.")

    # ── Load the REAL dataset ──
    print("Loading real Hugging Face Kaggle-Resume dataset...")
    df = load_resume_category_dataframe(target_positive_category="INFORMATION-TECHNOLOGY")
    df = df.dropna(subset=["text", "label"])
    texts = df["text"].astype(str).tolist()
    y = df["label"].astype(int).values

    print(f"Dataset size: {len(texts)} resumes")
    print(f"  Shortlist (1): {int(y.sum())}  |  Reject (0): {int(len(y) - y.sum())}")

    # ── Embed with Sentence-BERT ──
    print(f"\nEncoding with {EMBEDDING_MODEL_NAME}...")
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    X = np.asarray(embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True))

    # ── Same 70/15/15 split as train.py ──
    X_tr, X_val, X_te, y_tr, y_val, y_te = split_three_way(X, y, random_state=42)

    # ── Predictions ──
    te_pred_lr  = clf_lr.predict(X_te)
    te_proba_lr = clf_lr.predict_proba(X_te)[:, 1]

    print_metrics("Embeddings + Logistic Regression — TEST SET", y_te, te_pred_lr, te_proba_lr)

    if clf_ada is not None:
        te_pred_ada  = clf_ada.predict(X_te)
        te_proba_ada = clf_ada.predict_proba(X_te)[:, 1]
        print_metrics("Embeddings + AdaBoost — TEST SET", y_te, te_pred_ada, te_proba_ada)

    # ══════════════════════════════════════════════════════════
    #  CHART 1 — Confusion Matrix (LR)
    # ══════════════════════════════════════════════════════════
    def _cm_fig(y_true, y_pred, title):
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        ax.set(
            xticks=[0, 1], yticks=[0, 1],
            xticklabels=["Pred Reject", "Pred Shortlist"],
            yticklabels=["True Reject", "True Shortlist"],
            title=title, ylabel="True Label", xlabel="Predicted Label",
        )
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        fig.tight_layout()
        return fig

    fig1 = _cm_fig(y_te, te_pred_lr, "Confusion Matrix — LR (Test Set)")

    if clf_ada is not None:
        fig1b = _cm_fig(y_te, te_pred_ada, "Confusion Matrix — AdaBoost (Test Set)")

    # ══════════════════════════════════════════════════════════
    #  CHART 2 — ROC Curve (comparison)
    # ══════════════════════════════════════════════════════════
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    if len(np.unique(y_te)) > 1:
        fpr_lr, tpr_lr, _ = roc_curve(y_te, te_proba_lr)
        auc_lr = roc_auc_score(y_te, te_proba_lr)
        ax2.plot(fpr_lr, tpr_lr, color="darkorange", lw=2, label=f"LR (AUC = {auc_lr:.3f})")

        if clf_ada is not None:
            fpr_ada, tpr_ada, _ = roc_curve(y_te, te_proba_ada)
            auc_ada = roc_auc_score(y_te, te_proba_ada)
            ax2.plot(fpr_ada, tpr_ada, color="green", lw=2, label=f"AdaBoost (AUC = {auc_ada:.3f})")

    ax2.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random")
    ax2.set_xlim([0, 1]); ax2.set_ylim([0, 1.05])
    ax2.set_xlabel("False Positive Rate"); ax2.set_ylabel("True Positive Rate")
    ax2.set_title("ROC Curve Comparison — Test Set")
    ax2.legend(loc="lower right")
    fig2.tight_layout()

    # ══════════════════════════════════════════════════════════
    #  CHART 3 — Precision-Recall Curve (comparison)
    # ══════════════════════════════════════════════════════════
    fig3, ax3 = plt.subplots(figsize=(6, 5))
    if len(np.unique(y_te)) > 1:
        prec_lr, rec_lr, _ = precision_recall_curve(y_te, te_proba_lr)
        ap_lr = average_precision_score(y_te, te_proba_lr)
        ax3.plot(rec_lr, prec_lr, color="darkorange", lw=2, label=f"LR (AP = {ap_lr:.3f})")

        if clf_ada is not None:
            prec_ada, rec_ada, _ = precision_recall_curve(y_te, te_proba_ada)
            ap_ada = average_precision_score(y_te, te_proba_ada)
            ax3.plot(rec_ada, prec_ada, color="green", lw=2, label=f"AdaBoost (AP = {ap_ada:.3f})")

    ax3.set_xlim([0, 1]); ax3.set_ylim([0, 1.05])
    ax3.set_xlabel("Recall"); ax3.set_ylabel("Precision")
    ax3.set_title("Precision-Recall Curve Comparison — Test Set")
    ax3.legend(loc="lower left")
    fig3.tight_layout()

    # ══════════════════════════════════════════════════════════
    #  CHART 4 — PCA Decision Boundary (LR)
    # ══════════════════════════════════════════════════════════
    pca = PCA(n_components=2, random_state=42)
    X_tr_2d = pca.fit_transform(X_tr)
    X_te_2d = pca.transform(X_te)

    clf_2d = LogisticRegression(class_weight="balanced", random_state=42)
    clf_2d.fit(X_tr_2d, y_tr)

    x_min, x_max = X_te_2d[:, 0].min() - 1, X_te_2d[:, 0].max() + 1
    y_min, y_max = X_te_2d[:, 1].min() - 1, X_te_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05),
                         np.arange(y_min, y_max, 0.05))
    Z = clf_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig4, ax4 = plt.subplots(figsize=(6, 5))
    ax4.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    scatter = ax4.scatter(X_te_2d[:, 0], X_te_2d[:, 1], c=y_te,
                          cmap=plt.cm.coolwarm, edgecolors="k", s=40)
    handles, _ = scatter.legend_elements()
    ax4.legend(handles, ["Reject (0)", "Shortlist (1)"], loc="best")
    ax4.set_title("PCA Decision Boundary — Test Set (LR)")
    ax4.set_xlabel("PCA Component 1"); ax4.set_ylabel("PCA Component 2")
    fig4.tight_layout()

    # ── Show all charts ──
    n_charts = 5 if clf_ada is not None else 4
    print(f"\nShowing {n_charts} charts... Close the windows when done.")
    plt.show()


if __name__ == "__main__":
    main()
