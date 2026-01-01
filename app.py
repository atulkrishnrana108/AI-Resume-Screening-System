import streamlit as st
import pandas as pd
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume Screening System", layout="centered")

st.title("📄 AI Resume Screening System")
st.write("Paste a resume and check how well it matches the job description.")

# Load job description
with open("data/job_description.txt", "r") as f:
    job_description = f.read()

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

clean_job_desc = clean_text(job_description)

# Resume input
resume_text = st.text_area(
    "Paste Resume Text Here",
    height=200,
    placeholder="Enter resume content..."
)

if st.button("Analyze Resume"):
    if resume_text.strip() == "":
        st.warning("Please paste resume text first.")
    else:
        clean_resume = clean_text(resume_text)

        # TF-IDF
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf_matrix = vectorizer.fit_transform(
            [clean_resume, clean_job_desc]
        )

        resume_vector = tfidf_matrix[0]
        job_vector = tfidf_matrix[1]

        # Similarity score
        score = cosine_similarity(resume_vector, job_vector)[0][0]

        st.subheader("📊 Match Result")
        st.progress(min(score, 1.0))
        st.write(f"**Match Score:** {score:.2f}")

        # Explainability
        feature_names = vectorizer.get_feature_names_out()
        resume_array = resume_vector.toarray().flatten()
        top_indices = np.argsort(resume_array)[-5:][::-1]

        keywords = [
            feature_names[i]
            for i in top_indices
            if resume_array[i] > 0
        ]

        st.subheader("🔍 Top Matching Keywords")
        if keywords:
            st.write(", ".join(keywords))
        else:
            st.write("No significant matching keywords found.")

st.markdown("---")
st.caption("AI Resume Screening System | NLP + Machine Learning")
