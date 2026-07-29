# How this resume screening model was built

This document explains the **data**, **machine-learning choices**, and **how to reproduce** training. You can reuse sections in a coursework report (cite the dataset source and this file).

## 1. Real dataset

- **Name (Hugging Face):** `Divyaamith/Kaggle-Resume`
- **Page:** https://huggingface.co/datasets/Divyaamith/Kaggle-Resume
- **What it is:** About **2,484** resume texts (`Resume_str`) collected in a Kaggle-style project; each row has a **job category** label (e.g. `INFORMATION-TECHNOLOGY`, `FINANCE`, `HR`). The Hub card states content comes from **LiveCareer-style** resume examples used for **categorization** research—not real applicant decisions from a company.
- **What we did with it:** We turned it into a **binary** screening task that still uses **real text and real multi-source labels**:
  - Pick a **target category** (default: **`INFORMATION-TECHNOLOGY`**).
  - **Shortlist (label 1)** = resume whose `Category` is exactly that.
  - **Reject (label 0)** = all other categories.
- **Why binary:** Your app asks for *Shortlist vs Reject*. Public resume data rarely contains true “hired / not hired” labels; using **“matches this role bucket vs not”** is a standard way to get a **supervised** signal from **category-labeled** resumes. In a report, say clearly: *the model predicts category alignment from text, not legal hiring outcomes*.

Rows with very short text (`< 40` characters after stripping) are dropped to avoid empty or noisy inputs.

## 2. ML concepts used

| Idea | How we use it |
|------|----------------|
| **Supervised learning** | Labels come from the dataset’s `Category` field (mapped to 0/1 for the chosen target). |
| **Train / validation / test split** | **70% / 15% / 15%**, **stratified** on the binary label so each set has similar class proportions. **Random seed 42** for reproducibility. |
| **Imbalanced classes** | For the default IT task, most resumes are **not** IT—so negatives dominate. We use **`class_weight='balanced'`** in logistic regression so the optimizer penalizes errors on the rare positive class (~7×) more heavily. This consistently outperformed SMOTE oversampling on this high-dimensional SBERT embedding space. |
| **Text representation (main model)** | **Sentence-BERT** embedding model **`all-MiniLM-L6-v2`**: each resume becomes a **384-dimensional** dense vector capturing semantic content. The transformer weights are **frozen** (not fine-tuned on your labels); only the downstream classifier is trained. |
| **Classifiers (comparison)** | Two models are trained on the SBERT embeddings: (1) **Logistic Regression** with `class_weight='balanced'` — simple, fast, linear; (2) **AdaBoost** — ensemble of 200 decision stumps, a boosting algorithm that iteratively focuses on hard examples. Results are compared side-by-side. |
| **Baseline** | **TF–IDF** (word + bigram features, capped vocabulary) + **logistic regression** on the **same splits**. Comparing baseline vs embeddings is a standard way to show whether **semantics** (embeddings) help beyond **lexical overlap** (TF–IDF). |
| **Metrics** | **Accuracy**, **precision**, **recall**, **F1** on the positive class, **ROC-AUC**, and **average precision (PR-AUC)**. We use **5-Fold Stratified Cross-Validation** to ensure our metric estimates are stable and robust against small sample sizes. For details, see [EXPERIMENT_RESULTS.md](file:///c:/Users/Moiz/Desktop/airesumesystem-old/New%20folder%20%282%29/EXPERIMENT_RESULTS.md). |
| **Decision rule** | **Shortlist** if predicted **P(shortlist) ≥ 0.5** (threshold stored in `models/meta.json`). You can tune this on validation data for different precision/recall trade-offs. |

## 3. What runs when you train

Script: **`train.py`**

1. Load real data from Hugging Face.
2. Stratified **70/15/15** split.
3. Fit **TF–IDF + LR** on train; report validation and **held-out test** metrics.
4. Encode all resumes with **SentenceTransformer**, same splits.
5. Fit **Logistic Regression** (`class_weight='balanced'`) on the original training embeddings; report validation and **test** metrics.
6. Fit **AdaBoost** on the same original training embeddings; report validation and **test** metrics.
7. Save:
   - `models/classifier.joblib` — trained logistic regression on embeddings.
   - `models/adaboost_classifier.joblib` — trained AdaBoost model.
   - `models/meta.json` — embedding model id, dataset description, metrics summary.
   - `reports/metrics.json` — numeric metrics for all three models.
   - `reports/confusion_matrix_embedding_lr_test.png` — LR confusion matrix.
   - `reports/confusion_matrix_embedding_adaboost_test.png` — AdaBoost confusion matrix.
   - `reports/roc_comparison_test.png` — ROC curves for both embedding models on one plot.
   - `reports/pr_comparison_test.png` — PR curves for both embedding models on one plot.

Commands:

```bash
# Default: real Hugging Face dataset (downloads on first run)
python train.py

# Other positive category (example)
python train.py --target-category ENGINEERING
```

Dependencies include **`datasets`** (Hugging Face) and **`matplotlib`** (plots).

## 4. Inference and ranking

- **`predict.py`** loads the **same** SentenceTransformer named in `meta.json`, embeds input text, applies the saved logistic regression, and outputs **P(shortlist)**.
- **Ranking** sorts candidates by **P(shortlist)** descending (extra you asked for).

## 5. Limitations (important for coursework)

- Labels are **resume category**, not **HR shortlist decisions**.
- **Bias and fairness:** Real hiring systems must be audited for **demographic and linguistic bias**; this demo is for **education** only.
- **Domain shift:** Models trained on scraped templates may **not generalize** to your PDFs or industries.

## 6. Optional extensions

- Tune the **0.5** threshold on validation data.
- Try **`CalibratedClassifierCV`** for better-calibrated probabilities.
- **Multiclass:** Train a 24-way model on `Category` (different UI: predicted job family).
- **Cross-validation** (e.g. stratified k-fold) for more stable metric estimates on small data.
