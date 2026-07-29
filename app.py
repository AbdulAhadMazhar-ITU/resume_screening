"""
Streamlit UI: single resume (text or PDF) + batch ranking (CSV, text, or PDFs).
Run: streamlit run app.py
"""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from pdf_extract import extract_text_from_pdf
from predict import load_screener


st.set_page_config(page_title="AI Resume Screening", layout="wide")
st.title("AI Resume Screening")

if "screener" not in st.session_state:
    try:
        st.session_state.screener = load_screener()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

screener = st.session_state.screener

meta = getattr(screener, "meta", {}) or {}
if meta.get("dataset_name"):
    st.caption(
        f"Embeddings ({meta.get('embedding_model', '—')}) + logistic regression. "
        f"Data: {meta.get('dataset_name')}. "
        f"{meta.get('task_summary', '')}"
    )
else:
    st.caption(
        "NLP embeddings + logistic regression. "
        "Run `python train.py` (default uses the Hugging Face Kaggle-Resume dataset)."
    )
st.caption(
    "Educational demo only — labels are resume *categories*, not real hire decisions. "
    "Do not use for real hiring without fairness review."
)

with st.expander("How this project works (read this once)", expanded=False):
    st.markdown(
        """
1. **You give text** — Paste a resume, upload a **PDF** (we extract text), or upload files for batch ranking.

2. **Text becomes a vector** — A pretrained language model (**Sentence-BERT**) turns the whole resume into one **numeric embedding** (a list of ~384 numbers) that captures meaning, not just keywords.

3. **Classifier** — A **logistic regression** model (trained on labeled resumes) reads that vector and outputs **probability** that the resume matches the **target category** (default: *Information Technology* style resumes in the training data).

4. **Decision** — If probability ≥ 0.5 → **Shortlist**; otherwise **Reject**. Ranking sorts candidates by **highest probability first**.

**Note:** Scanned PDFs (image-only) may extract little text unless you use OCR elsewhere first.
        """
    )

tab1, tab2 = st.tabs(["Single resume", "Rank candidates"])

with tab1:
    pdf_file = st.file_uploader("Upload resume PDF (optional)", type=["pdf"])
    resume = st.text_area(
        "Or paste resume text",
        height=220,
        placeholder="Full resume or summary… Use this if you do not upload a PDF.",
    )
    if st.button("Classify", type="primary"):
        text_to_score = ""
        if pdf_file is not None:
            try:
                raw = (
                    pdf_file.getvalue()
                    if hasattr(pdf_file, "getvalue")
                    else pdf_file.read()
                )
                text_to_score = extract_text_from_pdf(raw)
            except Exception as e:
                st.error(f"Could not read PDF: {e}")
                text_to_score = ""
            if not text_to_score.strip():
                st.warning(
                    "No text extracted from the PDF. Try pasting the text manually, "
                    "or use a PDF that has selectable text (not a flat scan without OCR)."
                )
        if not text_to_score.strip() and (resume or "").strip():
            text_to_score = resume.strip()
        if not text_to_score.strip():
            st.info("Upload a PDF or paste resume text, then click Classify.")
        else:
            out = screener.predict(text_to_score)
            col1, col2, col3 = st.columns(3)
            col1.metric("Decision", out["decision"])
            col2.metric("P(Shortlist)", f"{out['prob_shortlist']:.1%}")
            col3.metric("P(Reject)", f"{out['prob_reject']:.1%}")
            st.progress(float(out["prob_shortlist"]), text="Probability of Shortlist")
            with st.expander("Extracted text preview (first 1500 chars)"):
                st.text(text_to_score[:1500] + ("…" if len(text_to_score) > 1500 else ""))

with tab2:
    st.markdown(
        "Provide several resumes via **CSV** (`text` column), **paste** blocks separated by blank lines, "
        "and/or **multiple PDFs**."
    )
    up_csv = st.file_uploader("CSV (optional)", type=["csv"])
    up_pdfs = st.file_uploader(
        "PDF resumes (optional, multiple allowed)",
        type=["pdf"],
        accept_multiple_files=True,
    )
    pasted = st.text_area(
        "Or paste one resume per paragraph (blank line between candidates)",
        height=200,
    )
    rows: list[tuple[str, str | None]] = []

    if up_csv is not None:
        raw = up_csv.read()
        df = pd.read_csv(io.BytesIO(raw))
        if "text" not in df.columns:
            st.error("CSV must include a `text` column.")
        else:
            for i, row in df.iterrows():
                tid = None
                if "id" in df.columns and pd.notna(row.get("id")):
                    tid = str(row["id"])
                rows.append((str(row["text"]), tid))

    if up_pdfs:
        for f in up_pdfs:
            try:
                raw = f.getvalue() if hasattr(f, "getvalue") else f.read()
                t = extract_text_from_pdf(raw)
                name = getattr(f, "name", None) or "pdf"
                rows.append((t, name))
            except Exception as e:
                st.error(f"PDF {getattr(f, 'name', '?')}: {e}")

    if pasted.strip():
        chunks = [c.strip() for c in pasted.split("\n\n") if c.strip()]
        for i, c in enumerate(chunks):
            rows.append((c, f"Pasted {i + 1}"))

    if st.button("Rank", type="primary") and rows:
        texts = [t for t, _ in rows]
        ids = [i for _, i in rows]
        ranked = screener.rank_candidates(texts, ids)
        display = pd.DataFrame(ranked)[
            ["rank", "id", "decision", "prob_shortlist", "text_preview"]
        ]
        
        st.subheader("Scores Overview")
        chart_data = display[["id", "prob_shortlist"]].set_index("id")
        st.bar_chart(chart_data)
        
        display["prob_shortlist"] = display["prob_shortlist"].map(lambda x: f"{x:.1%}")
        st.dataframe(display, use_container_width=True, hide_index=True)
