"""Stage 2: data validation. The pipeline stops if the data is bad."""


def validate(students, internships, applications):
    problems = []
    for name, frame in [("students", students), ("internships", internships),
                        ("applications", applications)]:
        if frame.empty:
            problems.append(f"{name} is empty")
        if frame.isnull().any().any():
            problems.append(f"{name} has missing values")
    if not students["cgpa"].between(0, 10).all():
        problems.append("cgpa must be between 0 and 10")
    if students["student_id"].duplicated().any():
        problems.append("duplicate student_id")
    if internships["internship_id"].duplicated().any():
        problems.append("duplicate internship_id")
    if set(applications["shortlisted"].unique()) != {0, 1}:
        problems.append("shortlisted must contain both 0 and 1")
    if not applications["student_id"].isin(students["student_id"]).all():
        problems.append("applications refer to unknown students")
    if not applications["internship_id"].isin(internships["internship_id"]).all():
        problems.append("applications refer to unknown internships")
    if problems:
        raise ValueError("Data validation failed: " + "; ".join(problems))
