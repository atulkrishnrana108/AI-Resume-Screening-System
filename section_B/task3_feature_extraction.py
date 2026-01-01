import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer

# Load data
resumes = pd.read_csv("data/resumes.csv")
with open("data/job_description.txt", "r") as f:
    job_description = f.read()

# Clean text (same logic as Task 2)
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

resumes["clean_resume"] = resumes["resume_text"].apply(clean_text)
clean_job_desc = clean_text(job_description)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words="english")

# Fit on resumes + job description together
tfidf_matrix = vectorizer.fit_transform(
    resumes["clean_resume"].tolist() + [clean_job_desc]
)

# Separate vectors
resume_vectors = tfidf_matrix[:-1]
job_vector = tfidf_matrix[-1]

print("TF-IDF feature matrix shape:", tfidf_matrix.shape)
print("Number of resumes:", resume_vectors.shape[0])
print("Number of features:", resume_vectors.shape[1])
