# Experimental Comparison: Handling Class Imbalance

This document records the results of our experiments with different techniques for handling the severe class imbalance (~95% Reject, ~5% Shortlist) in the Kaggle-Resume dataset.

## Summary of Experiments

We compared three main strategies:
1.  **Baseline**: Traditional TF-IDF text representation.
2.  **Class Weighting**: Using `class_weight='balanced'` in the Logistic Regression loss function.
3.  **SMOTE**: Generating synthetic samples of the minority class in the SBERT embedding space.

## Comparison Table (Test Set)

| Method | Feature Extractor | Classifier | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline** | TF-IDF | Logistic Regression | 95.4% | 100.0% | 5.6% | 0.105 | 0.940 |
| **Final Model** | SBERT | **LR (Balanced)** | 95.7% | 54.2% | **72.2%** | 0.619 | 0.939 |
| **Robust Estimate** | SBERT | **LR (5-Fold CV)** | 94.8% | 48.6% | **89.2%** | 0.628 | 0.966 |
| **Ensemble** | SBERT | AdaBoost (Balanced) | 95.7% | **66.7%** | 22.2% | 0.333 | 0.895 |
| **Synthetic** | SBERT | LR (SMOTE) | **96.2%** | 60.0% | 66.7% | **0.632** | **0.943** |
| **Synthetic** | SBERT | AdaBoost (SMOTE) | 96.0% | 58.8% | 55.6% | 0.571 | 0.890 |

## Analysis and Decisions

### 1. Why SBERT?
The jump from the **Baseline (F1: 0.105)** to the **SBERT models (F1: 0.6+)** is massive. While TF-IDF has perfect precision, it fails to catch 94% of relevant candidates because it lacks semantic understanding. SBERT's embeddings allow the model to recognize related skills even when the exact keywords differ.

### 2. SMOTE vs. Class Weighting
*   **Logistic Regression**: SMOTE slightly improved the **F1 score (0.632 vs 0.619)** and **ROC-AUC**, but it caused a drop in **Recall (66.7% vs 72.2%)**. In a screening system, missing a qualified candidate (False Negative) is often considered more costly than manually reviewing a borderline candidate (False Positive). Therefore, we chose the **Balanced LR** approach for its superior recall.
*   **AdaBoost**: SMOTE was highly effective for AdaBoost, improving recall from **22.2% to 55.6%**. AdaBoost lacks a built-in "balanced" weighting mechanism as effective as LR's, so structural balancing via SMOTE was necessary for it to function reasonably.

### 3. Conclusion
We settled on **SBERT + Logistic Regression (Balanced)** because:
1.  **Robust Recall**: Cross-validation shows an average recall of **89.2%**, meaning the model is highly effective at catching relevant candidates across different data subsets.
2.  **Calibrated Probabilities**: It produces reliable confidence scores for ranking.
3.  **Efficiency**: Training and inference are near-instant.
now after adding cross validation we can say that our model is robust and reliable  and our recall jumped to 89