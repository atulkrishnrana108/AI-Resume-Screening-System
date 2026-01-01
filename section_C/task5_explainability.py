import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load resumes
resumes = pd.read_csv("data/resumes.csv")

# Load job description
with open("data/job_description.txt", "r") as f:
    job_description = f.read()

# Clean text function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

resumes["clean_resume"] = resumes["resume_text"].apply(clean_text)
clean_job_desc = clean_text(job_description)

# TF-IDF vectorization
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(
    resumes["clean_resume"].tolist() + [clean_job_desc]
)

resume_vectors = tfidf_matrix[:-1]
job_vector = tfidf_matrix[-1]

# Cosine similarity
scores = cosine_similarity(resume_vectors, job_vector).flatten()
resumes["match_score"] = scores

# Feature names
feature_names = vectorizer.get_feature_names_out()

# Explain top keywords for each resume
def explain_resume(resume_vector, top_n=5):
    vector_array = resume_vector.toarray().flatten()
    top_indices = np.argsort(vector_array)[-top_n:][::-1]
    return [feature_names[i] for i in top_indices if vector_array[i] > 0]

resumes["top_keywords"] = [
    explain_resume(resume_vectors[i]) for i in range(len(resumes))
]

# Sort resumes
ranked_resumes = resumes.sort_values(by="match_score", ascending=False)

print("Resume Ranking with Explanation:\n")
for _, row in ranked_resumes.iterrows():
    print(f"Resume ID: {row['resume_id']}")
    print(f"Match Score: {row['match_score']:.2f}")
    print(f"Top Matching Keywords: {row['top_keywords']}")
    print("-" * 50)
