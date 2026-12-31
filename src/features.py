"""Turns one (student, internship) pair into numbers.

Training and the web app BOTH use this file, so the model sees features that are
calculated the same way in both places (this avoids "training-serving skew").
"""


def skill_set(text):
    return {s.strip().lower() for s in str(text).split(";") if s.strip()}


def build_features(student, internship):
    required = skill_set(internship["required_skills"])
    have = skill_set(student["skills"])
    return {
        "skill_match": len(required & have) / len(required) if required else 0.0,
        "cgpa": float(student["cgpa"]),
        "meets_min_cgpa": int(float(student["cgpa"]) >= float(internship["min_cgpa"])),
        "projects": int(student["projects"]),
        "past_internships": int(student["past_internships"]),
        "certifications": int(student["certifications"]),
        "domain_match": int(student["interest"] == internship["domain"]),
        "location_match": int(
            internship["location"] == "Remote" or student["location"] == internship["location"]
        ),
    }


def missing_skills(student, internship):
    return sorted(skill_set(internship["required_skills"]) - skill_set(student["skills"]))
