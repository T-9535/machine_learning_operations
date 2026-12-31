"""Explainability with SHAP: how much each feature pushed the score up or down."""
import shap

from src.config import FEATURES

LABELS = {
    "skill_match": "Skill match", "cgpa": "CGPA", "meets_min_cgpa": "Meets minimum CGPA",
    "projects": "Projects", "past_internships": "Past internships",
    "certifications": "Certifications", "domain_match": "Interest matches domain",
    "location_match": "Location match",
}


class Explainer:
    def __init__(self, model, background):
        sample = background[FEATURES].sample(min(100, len(background)), random_state=0)

        def probability(x):
            import pandas as pd
            return model.predict_proba(pd.DataFrame(x, columns=FEATURES))[:, 1]

        # "exact" tries every feature combination; fine for 8 features.
        self.explainer = shap.Explainer(probability, sample.to_numpy(float), algorithm="exact",
                                        feature_names=FEATURES)

    def explain(self, rows):
        """One list per row, biggest effect first. 'impact' is in percentage points."""
        values = self.explainer(rows[FEATURES].to_numpy(float), silent=True).values
        out = []
        for row, effects in zip(rows[FEATURES].to_dict("records"), values):
            items = [{"feature": LABELS[f], "value": round(row[f], 2),
                      "impact": round(float(v) * 100, 1)} for f, v in zip(FEATURES, effects)]
            out.append(sorted(items, key=lambda d: abs(d["impact"]), reverse=True))
        return out
