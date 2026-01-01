import pandas as pd

# Load resumes
resumes = pd.read_csv("data/resumes.csv")

# Load job description
with open("data/job_description.txt", "r") as f:
    job_description = f.read()

print("Resumes Loaded:")
print(resumes.head())

print("\nJob Description:")
print(job_description)
