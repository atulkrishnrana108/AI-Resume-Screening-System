import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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

# Cosine similarity scoring
scores = cosine_similarity(resume_vectors, job_vector)

# Add scores to dataframe
resumes["match_score"] = scores.flatten()

# Sort by score
ranked_resumes = resumes.sort_values(by="match_score", ascending=False)

print("Resume Ranking (Best to Worst):")
print(ranked_resumes[["resume_id", "match_score"]])
