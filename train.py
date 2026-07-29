"""
Train: NLP embeddings (Sentence-BERT) + logistic regression.

Default: real Hugging Face dataset Divyaamith/Kaggle-Resume (IT vs other roles).

ML practice used:
- Stratified train / validation / test splits (reproducible random seed)
- Class imbalance: balanced logistic regression + ROC-AUC and average precision
- Baseline model: TF-IDF + logistic regression (same splits, same metrics)
- Held-out test evaluation only for final numbers

Run:
  python train.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import AdaBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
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
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from config import (
    CLASSIFIER_PATH,
    DEFAULT_TARGET_CATEGORY,
    EMBEDDING_MODEL_NAME,
    HF_RESUME_DATASET_ID,
    META_PATH,
    MODELS_DIR,
    REPORTS_DIR,
)
from data_real import load_resume_category_dataframe

ADABOOST_PATH = MODELS_DIR / "adaboost_classifier.joblib"


def _load_frame(target_category: str) -> tuple[pd.DataFrame, dict]:
    df = load_resume_category_dataframe(target_positive_category=target_category)
    meta = {
        "dataset_name": HF_RESUME_DATASET_ID,
        "dataset_url": f"https://huggingface.co/datasets/{HF_RESUME_DATASET_ID}",
        "target_role_category": target_category.strip().upper(),
        "task_summary": (
            f"Binary labels from real resume categories: shortlist (1) = "
            f"{target_category.upper()} resumes; reject (0) = all other categories."
        ),
    }
    return df[["text", "label"]], meta


def _split_three_way(
    X: np.ndarray, y: np.ndarray, random_state: int
) -> tuple[np.ndarray, ...]:
    """70% train, 15% validation, 15% test — stratified on y."""
    X_tr_val, X_te, y_tr_val, y_te = train_test_split(
        X, y, test_size=0.15, random_state=random_state, stratify=y
    )
    val_ratio = 0.15 / (1.0 - 0.15)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr_val, y_tr_val, test_size=val_ratio, random_state=random_state, stratify=y_tr_val
    )
    return X_tr, X_val, X_te, y_tr, y_val, y_te


def _split_three_way_texts(
    texts: list[str], y: np.ndarray, random_state: int
) -> tuple[list[str], list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(len(texts))
    idx_tr_val, idx_te, y_tr_val, y_te = train_test_split(
        idx, y, test_size=0.15, random_state=random_state, stratify=y
    )
    val_ratio = 0.15 / (1.0 - 0.15)
    idx_tr, idx_val, y_tr, y_val = train_test_split(
        idx_tr_val, y_tr_val, test_size=val_ratio, random_state=random_state, stratify=y_tr_val
    )
    tr = [texts[i] for i in idx_tr]
    va = [texts[i] for i in idx_val]
    te = [texts[i] for i in idx_te]
    return tr, va, te, y_tr, y_val, y_te


def _metrics_block(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray) -> dict:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, proba))
        out["avg_precision"] = float(average_precision_score(y_true, proba))
    else:
        out["roc_auc"] = None
        out["avg_precision"] = None
    return out


def _print_report(name: str, y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray) -> None:
    print(f"\n=== {name} ===")
    print(
        classification_report(
            y_true, y_pred, target_names=["Reject (0)", "Shortlist (1)"], digits=3
        )
    )
    m = _metrics_block(y_true, y_pred, proba)
    for k, v in m.items():
        print(f"  {k}: {v}")


def _save_confusion_png(y_true: np.ndarray, y_pred: np.ndarray, path: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=["Pred 0", "Pred 1"],
        yticklabels=["True 0", "True 1"],
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_roc_curve(y_true: np.ndarray, y_proba: np.ndarray, path: Path, title: str) -> None:
    if len(np.unique(y_true)) < 2:
        return
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_score = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {auc_score:.3f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_pr_curve(y_true: np.ndarray, y_proba: np.ndarray, path: Path, title: str) -> None:
    if len(np.unique(y_true)) < 2:
        return
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    ap_score = average_precision_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, color="purple", lw=2, label=f"PR curve (AP = {ap_score:.3f})")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_pca_boundary(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, path: Path, title: str) -> None:
    pca = PCA(n_components=2, random_state=42)
    X_tr_pca = pca.fit_transform(X_tr)
    X_te_pca = pca.transform(X_te)
    
    # Train a 2D logistic regression purely for the visualization
    clf_2d = LogisticRegression(class_weight="balanced", random_state=42)
    clf_2d.fit(X_tr_pca, y_tr)
    
    x_min, x_max = X_te_pca[:, 0].min() - 1, X_te_pca[:, 0].max() + 1
    y_min, y_max = X_te_pca[:, 1].min() - 1, X_te_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.05),
                         np.arange(y_min, y_max, 0.05))
    Z = clf_2d.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    scatter = ax.scatter(X_te_pca[:, 0], X_te_pca[:, 1], c=y_te, cmap=plt.cm.coolwarm, edgecolors='k', s=40)
    
    handles, labels = scatter.legend_elements()
    ax.legend(handles, ["Reject (0)", "Shortlist (1)"], loc="best")
    ax.set_title(title)
    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _run_cross_validation(X: np.ndarray, y: np.ndarray, random_state: int) -> dict:
    """5-Fold Stratified CV to get stable metric estimates."""
    print("\nRunning 5-Fold Stratified Cross-Validation...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    clf = LogisticRegression(max_iter=4000, class_weight="balanced", random_state=random_state)
    
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    cv_results = cross_validate(clf, X, y, cv=skf, scoring=scoring, n_jobs=-1)
    
    summary = {}
    print("CV Results (Mean ± Std):")
    for metric in scoring:
        scores = cv_results[f"test_{metric}"]
        mean_s = float(np.mean(scores))
        std_s = float(np.std(scores))
        summary[metric] = {"mean": mean_s, "std": std_s}
        print(f"  {metric:10}: {mean_s:.4f} ± {std_s:.4f}")
    
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train resume screening model")
    parser.add_argument(
        "--target-category",
        default=DEFAULT_TARGET_CATEGORY,
        help="Category treated as positive class (shortlist)",
    )
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df, ds_meta = _load_frame(args.target_category)
    df = df.dropna(subset=["text", "label"])
    texts = df["text"].astype(str).tolist()
    y = df["label"].astype(int).values

    print(f"Samples after cleaning: {len(texts)}")
    print(f"Label balance — shortlist (1): {int(y.sum())}, reject (0): {int(len(y) - y.sum())}")

    rs = args.random_state
    tr_t, va_t, te_t, y_tr, y_val, y_te = _split_three_way_texts(texts, y, rs)

    # --- Baseline: TF-IDF + logistic regression (same splits) ---
    tfidf_clf = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=12_000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "lr",
                LogisticRegression(
                    max_iter=8000, class_weight="balanced", random_state=rs, solver="saga"
                ),
            ),
        ]
    )
    tfidf_clf.fit(tr_t, y_tr)
    val_pred_b = tfidf_clf.predict(va_t)
    val_proba_b = tfidf_clf.predict_proba(va_t)[:, 1]
    te_pred_b = tfidf_clf.predict(te_t)
    te_proba_b = tfidf_clf.predict_proba(te_t)[:, 1]
    _print_report("Baseline TF-IDF + LR — validation", y_val, val_pred_b, val_proba_b)
    _print_report("Baseline TF-IDF + LR — test", y_te, te_pred_b, te_proba_b)

    # --- Embeddings: encode once, share across classifiers ---
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    X = np.asarray(embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True))
    X_tr, X_val, X_te, y_tr2, y_val2, y_te2 = _split_three_way(X, y, rs)
    assert np.array_equal(y_tr, y_tr2) and np.array_equal(y_val, y_val2)

    # ── Model 1: Logistic Regression (class_weight='balanced') ──
    print("\nTraining Logistic Regression on SBERT embeddings...")
    clf = LogisticRegression(max_iter=4000, class_weight="balanced", random_state=rs)
    clf.fit(X_tr, y_tr)
    val_pred = clf.predict(X_val)
    val_proba = clf.predict_proba(X_val)[:, 1]
    te_pred = clf.predict(X_te)
    te_proba = clf.predict_proba(X_te)[:, 1]

    _print_report("Embeddings + LR — validation", y_val, val_pred, val_proba)
    _print_report("Embeddings + LR — test (held-out)", y_te, te_pred, te_proba)

    # ── 5-Fold Cross-Validation (Robustness Check) ──
    cv_summary = _run_cross_validation(X, y, rs)

    # ── Model 2: AdaBoost ──
    print("\nTraining AdaBoost on SBERT embeddings...")
    ada = AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=rs, algorithm="SAMME")
    ada.fit(X_tr, y_tr)
    val_pred_ada = ada.predict(X_val)
    val_proba_ada = ada.predict_proba(X_val)[:, 1]
    te_pred_ada = ada.predict(X_te)
    te_proba_ada = ada.predict_proba(X_te)[:, 1]

    _print_report("Embeddings + AdaBoost — validation", y_val, val_pred_ada, val_proba_ada)
    _print_report("Embeddings + AdaBoost — test (held-out)", y_te, te_pred_ada, te_proba_ada)

    stem = "embedding_lr"
    stem_ada = "embedding_adaboost"

    # ── Save LR plots ──
    _save_confusion_png(
        y_te, te_pred,
        REPORTS_DIR / f"confusion_matrix_{stem}_test.png",
        "Test Confusion Matrix — Embeddings + LR",
    )
    _save_roc_curve(
        y_te, te_proba,
        REPORTS_DIR / f"roc_curve_{stem}_test.png",
        "Test ROC Curve — Embeddings + LR",
    )
    _save_pr_curve(
        y_te, te_proba,
        REPORTS_DIR / f"pr_curve_{stem}_test.png",
        "Test PR Curve — Embeddings + LR",
    )
    _save_pca_boundary(
        X_tr, y_tr, X_te, y_te,
        REPORTS_DIR / f"pca_boundary_{stem}_test.png",
        "2D PCA Model Boundary — LR",
    )

    # ── Save AdaBoost plots ──
    _save_confusion_png(
        y_te, te_pred_ada,
        REPORTS_DIR / f"confusion_matrix_{stem_ada}_test.png",
        "Test Confusion Matrix — Embeddings + AdaBoost",
    )
    _save_roc_curve(
        y_te, te_proba_ada,
        REPORTS_DIR / f"roc_curve_{stem_ada}_test.png",
        "Test ROC Curve — Embeddings + AdaBoost",
    )
    _save_pr_curve(
        y_te, te_proba_ada,
        REPORTS_DIR / f"pr_curve_{stem_ada}_test.png",
        "Test PR Curve — Embeddings + AdaBoost",
    )
    _save_pca_boundary(
        X_tr, y_tr, X_te, y_te,
        REPORTS_DIR / f"pca_boundary_{stem_ada}_test.png",
        "2D PCA Model Boundary — AdaBoost",
    )

    # ── Save comparison ROC and PR (both models on same plot) ──
    if len(np.unique(y_te)) > 1:
        fpr_lr, tpr_lr, _ = roc_curve(y_te, te_proba)
        fpr_ada, tpr_ada, _ = roc_curve(y_te, te_proba_ada)
        auc_lr = roc_auc_score(y_te, te_proba)
        auc_ada = roc_auc_score(y_te, te_proba_ada)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr_lr, tpr_lr, color="darkorange", lw=2, label=f"LR (AUC={auc_lr:.3f})")
        ax.plot(fpr_ada, tpr_ada, color="green", lw=2, label=f"AdaBoost (AUC={auc_ada:.3f})")
        ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random")
        ax.set(xlim=[0, 1], ylim=[0, 1.05], xlabel="False Positive Rate",
               ylabel="True Positive Rate", title="ROC Curve Comparison — Test Set")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / "roc_comparison_test.png", dpi=150)
        plt.close(fig)

        prec_lr, rec_lr, _ = precision_recall_curve(y_te, te_proba)
        prec_ada, rec_ada, _ = precision_recall_curve(y_te, te_proba_ada)
        ap_lr = average_precision_score(y_te, te_proba)
        ap_ada = average_precision_score(y_te, te_proba_ada)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(rec_lr, prec_lr, color="darkorange", lw=2, label=f"LR (AP={ap_lr:.3f})")
        ax.plot(rec_ada, prec_ada, color="green", lw=2, label=f"AdaBoost (AP={ap_ada:.3f})")
        ax.set(xlim=[0, 1], ylim=[0, 1.05], xlabel="Recall",
               ylabel="Precision", title="PR Curve Comparison — Test Set")
        ax.legend(loc="lower left")
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / "pr_comparison_test.png", dpi=150)
        plt.close(fig)
        print(f"Saved comparison plots -> {REPORTS_DIR / 'roc_comparison_test.png'}")

    joblib.dump(clf, CLASSIFIER_PATH)
    joblib.dump(ada, ADABOOST_PATH)

    metrics_payload = {
        "dataset": "real",
        "random_state": rs,
        "n_total": int(len(y)),
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_te)),
        "cv_5fold_stratified": cv_summary,
        "baseline_tfidf_lr": {
            "validation": _metrics_block(y_val, val_pred_b, val_proba_b),
            "test": _metrics_block(y_te, te_pred_b, te_proba_b),
        },
        "embedding_lr": {
            "validation": _metrics_block(y_val, val_pred, val_proba),
            "test": _metrics_block(y_te, te_pred, te_proba),
        },
        "embedding_adaboost": {
            "validation": _metrics_block(y_val, val_pred_ada, val_proba_ada),
            "test": _metrics_block(y_te, te_pred_ada, te_proba_ada),
        },
    }

    meta = {
        "embedding_model": EMBEDDING_MODEL_NAME,
        **ds_meta,
        "metrics": metrics_payload,
        "positive_class_name": "Shortlist",
        "negative_class_name": "Reject",
        "decision_threshold": 0.5,
        "notes": (
            "Real-data task is proxy screening: model learns category from text; "
            "positive class = resumes labeled as the target category in the dataset."
        ),
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nSaved LR classifier   -> {CLASSIFIER_PATH}")
    print(f"Saved AdaBoost model  -> {ADABOOST_PATH}")
    print(f"Saved metadata        -> {META_PATH}")
    print(f"Saved metrics         -> {REPORTS_DIR / 'metrics.json'}")
    print(f"Saved LR confusion    -> {REPORTS_DIR / f'confusion_matrix_{stem}_test.png'}")
    print(f"Saved Ada confusion   -> {REPORTS_DIR / f'confusion_matrix_{stem_ada}_test.png'}")
    print(f"Saved ROC comparison  -> {REPORTS_DIR / 'roc_comparison_test.png'}")
    print(f"Saved PR comparison   -> {REPORTS_DIR / 'pr_comparison_test.png'}")


if __name__ == "__main__":
    main()
