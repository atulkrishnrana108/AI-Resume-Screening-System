import pandas as pd
import re

# Load resumes
resumes = pd.read_csv("data/resumes.csv")

# Text cleaning function
def clean_text(text):
    text = text.lower()                      # lowercase
    text = re.sub(r"[^a-z\s]", "", text)     # remove punctuation & numbers
    text = re.sub(r"\s+", " ", text).strip() # remove extra spaces
    return text

# Apply cleaning
resumes["clean_resume"] = resumes["resume_text"].apply(clean_text)

print("Original Resume:")
print(resumes["resume_text"].iloc[0])

print("\nCleaned Resume:")
print(resumes["clean_resume"].iloc[0])
