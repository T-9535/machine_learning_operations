import numpy as np
import pytest

from src.data import generate
from src.features import build_features, missing_skills
from src.monitor import psi
from src.validate import validate

STUDENT = {"skills": "Python; sql", "cgpa": 8.0, "projects": 2, "past_internships": 0,
           "certifications": 1, "interest": "Data Science", "location": "Pune"}
JOB = {"required_skills": "python;sql;excel;pandas", "min_cgpa": 7.0,
       "domain": "Data Science", "location": "Remote"}


def test_features():
    f = build_features(STUDENT, JOB)
    assert f["skill_match"] == 0.5
    assert f["meets_min_cgpa"] == f["domain_match"] == f["location_match"] == 1
    assert missing_skills(STUDENT, JOB) == ["excel", "pandas"]


def test_validation_accepts_good_data_and_rejects_bad_data():
    students, internships, applications = generate(50, 20, 5)
    validate(students, internships, applications)
    students.loc[0, "cgpa"] = 42
    with pytest.raises(ValueError):
        validate(students, internships, applications)


def test_drift_score():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 5000)
    assert psi(base, base) < 0.01
    assert psi(base, base + 2) > 0.25


def test_duplicate_student_id_is_rejected():
    students, internships, applications = generate(50, 20, 5)
    students.loc[1, "student_id"] = students.loc[0, "student_id"]
    with pytest.raises(ValueError, match="duplicate student_id"):
        validate(students, internships, applications)
