"""Stage 1: data ingestion.

This project uses SYNTHETIC (computer generated) data. To use real data, replace
the three CSV files in data/ with files that have the same column names.
"""
import numpy as np
import pandas as pd

from src.config import DATA_DIR, SEED
from src.features import build_features

DOMAINS = {
    "Data Science": ["python", "sql", "statistics", "pandas", "machine learning", "excel"],
    "Web Development": ["html", "css", "javascript", "react", "nodejs", "sql"],
    "AI/ML": ["python", "machine learning", "deep learning", "tensorflow", "numpy", "statistics"],
    "Cloud/DevOps": ["linux", "docker", "aws", "git", "kubernetes", "python"],
    "Cybersecurity": ["networking", "linux", "cryptography", "python", "ethical hacking", "git"],
}
CITIES = ["Bengaluru", "Hyderabad", "Chennai", "Pune"]


def generate(n_students=600, n_internships=60, applications_per_student=10, seed=SEED):
    rng = np.random.default_rng(seed)
    names = list(DOMAINS)

    def pick(options, k):
        return [str(x) for x in rng.choice(options, size=k, replace=False)]

    students = []
    for i in range(n_students):
        interest = str(rng.choice(names))
        skills = set(pick(DOMAINS[interest], int(rng.integers(1, 6))))
        skills |= set(pick(DOMAINS[str(rng.choice(names))], int(rng.integers(0, 3))))
        students.append({
            "student_id": f"S{i:04d}",
            "skills": ";".join(sorted(skills)),
            "cgpa": round(float(np.clip(rng.normal(7.8, 0.9), 5, 10)), 2),
            "projects": int(rng.integers(0, 6)),
            "past_internships": int(rng.integers(0, 3)),
            "certifications": int(rng.integers(0, 5)),
            "interest": interest,
            "location": str(rng.choice(CITIES)),
        })

    internships = []
    for i in range(n_internships):
        domain = names[i % len(names)]
        internships.append({
            "internship_id": f"I{i:03d}",
            "title": f"{domain} Intern",
            "company": f"Company {chr(65 + i % 26)}{i // 26 + 1}",
            "domain": domain,
            "required_skills": ";".join(pick(DOMAINS[domain], int(rng.integers(3, 5)))),
            "min_cgpa": float(rng.choice([6.0, 6.5, 7.0, 7.5, 8.0])),
            "location": str(rng.choice(CITIES + ["Remote"])),
        })

    rows = []
    for s in students:
        for j in rng.choice(n_internships, size=applications_per_student, replace=False):
            job = internships[int(j)]
            f = build_features(s, job)
            # The hidden rule that creates the labels, plus randomness.
            score = (-5.2 + 3.5 * f["skill_match"] + 0.5 * (f["cgpa"] - 7)
                     + 1.0 * f["meets_min_cgpa"] + 0.25 * f["projects"]
                     + 0.5 * f["past_internships"] + 0.15 * f["certifications"]
                     + 1.0 * f["domain_match"] + 0.5 * f["location_match"])
            rows.append({
                "student_id": s["student_id"],
                "internship_id": job["internship_id"],
                "shortlisted": int(rng.random() < 1 / (1 + np.exp(-score))),
            })

    return pd.DataFrame(students), pd.DataFrame(internships), pd.DataFrame(rows)


def ingest():
    """Creates the CSV files only if they are missing, so real data is never overwritten."""
    DATA_DIR.mkdir(exist_ok=True)
    paths = [DATA_DIR / f"{n}.csv" for n in ("students", "internships", "applications")]
    if not all(p.exists() for p in paths):
        for frame, path in zip(generate(), paths):
            frame.to_csv(path, index=False)
    return [pd.read_csv(p) for p in paths]
