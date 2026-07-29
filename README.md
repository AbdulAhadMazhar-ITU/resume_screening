# AI Resume Screening System

An end-to-end machine learning system that automatically screens resumes by converting them into semantic embeddings using a pretrained NLP model (Sentence-BERT) and classifying them with Logistic Regression.

---

## 1. Project Architecture

The system follows a **two-stage pipeline** architecture:

```
                         ┌──────────────────────┐
                         │    Raw Resume Text    │
                         │  (paste / PDF upload) │
                         └──────────┬───────────┘
                                     │
                         ┌──────────▼───────────┐
                         │   PDF Text Extraction │
                         │      (pypdf)          │
                         └──────────┬───────────┘
                                     │
                     ┌───────────────▼───────────────┐
                     │  Stage 1: Feature Extraction   │
                     │  Sentence-BERT (all-MiniLM-L6) │
                     │  Text → 384-dim embedding      │
                     └───────────────┬───────────────┘
                                     │
                     ┌───────────────▼───────────────┐
                     │  Stage 2: Classification       │
                     │  Logistic Regression            │
                     │  embedding → P(Shortlist)       │
                     └───────────────┬───────────────┘
                                     │
                     ┌───────────────▼───────────────┐
                     │  Decision: Shortlist / Reject   │
                     │  Threshold = 0.5                │
                     └───────────────────────────────┘
```

---

## 2. Dataset

### Source
- **Name:** Kaggle-Resume Dataset
- **Hugging Face ID:** [`Divyaamith/Kaggle-Resume`](https://huggingface.co/datasets/Divyaamith/Kaggle-Resume)
- **Origin:** Resume text labeled by job category (24 classes).

### Statistics
| Property | Value |
|---|---|
| Total resumes | **2,483** |
| Target positive class | `INFORMATION-TECHNOLOGY` |
| Reject (0) | ~95.2% |
| Shortlist (1) | ~4.8% |

---

## 3. Models

### Primary Model: Sentence-BERT + Logistic Regression
This is the model used in the live application. It uses `all-MiniLM-L6-v2` to extract semantic features and a Logistic Regression classifier with **balanced class weights** to handle the data imbalance.

### Comparison Model: AdaBoost
During training, we also evaluate an **AdaBoost** ensemble (200 decision stumps) to compare performance. For a detailed comparison of all experiments (including **SMOTE**), see [EXPERIMENT_RESULTS.md](file:///c:/Users/Moiz/Desktop/airesumesystem-old/New%20folder%20%282%29/EXPERIMENT_RESULTS.md).

### Baseline: TF-IDF + Logistic Regression
A traditional NLP baseline is used to measure the gain from using semantic embeddings.

---

## 4. How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train and Evaluate
```bash
python train.py
```
This downloads the dataset, trains the models, and saves the classifier to `models/classifier.joblib`. It also generates evaluation reports in `reports/`.

### 3. Interactive Visualization
```bash
python visualize.py
```
Generates ROC curves, Precision-Recall curves, and PCA decision boundary plots.

### 4. Launch the Web App
```bash
streamlit run app.py
```
Opens the screening interface at `http://localhost:8501`.

---

## 5. Project Structure

- `app.py`: Streamlit web interface.
- `train.py`: Training pipeline and evaluation.
- `predict.py`: Inference logic (used by the app).
- `visualize.py`: Standalone visualization tool.
- `pdf_extract.py`: PDF text extraction utility.
- `config.py`: Shared configuration and paths.
- `models/`: Saved model files and metadata.
- `reports/`: Evaluation charts and metrics.
