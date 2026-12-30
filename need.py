"""How long will this pet probably need care? Same model as notebook step 5.

The model is a small table of numbers stored in need_model.json (made by the notebook).
If that file is missing, the app simply hides the suggestion.
"""
import json
import os

import numpy as np

DEFAULT_DAILY_COST = 5      # RM per pet per day for food and litter. An assumption; the rescuer can change it.

_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "need_model.json")
MODEL = json.load(open(_path)) if os.path.exists(_path) else None


def make_features(p):
    """Must stay identical to make_features in the step 5 notebook."""
    age = p["Age"]
    f = {
        "type_cat": p["Type"] == 2,
        "age_0_2": age <= 2, "age_3_5": 3 <= age <= 5, "age_6_11": 6 <= age <= 11,
        "age_12_35": 12 <= age <= 35, "age_36_plus": age >= 36,
        "gender_female": p["Gender"] == 2, "gender_mixed_group": p["Gender"] == 3,
        "size_medium": p["MaturitySize"] == 2, "size_large": p["MaturitySize"] >= 3,
        "fur_medium": p["FurLength"] == 2, "fur_long": p["FurLength"] == 3,
        "vaccinated_yes": p["Vaccinated"] == 1, "vaccinated_unsure": p["Vaccinated"] == 3,
        "dewormed_yes": p["Dewormed"] == 1, "dewormed_unsure": p["Dewormed"] == 3,
        "sterilized_yes": p["Sterilized"] == 1, "sterilized_unsure": p["Sterilized"] == 3,
        "health_not_perfect": p["Health"] >= 2,
        "mixed_breed": p["Breed1"] == 307 or p["Breed2"] != 0,
        "group_of_pets": p["Quantity"] > 1,
        "has_fee": p["Fee"] > 0,
    }
    return [float(f[k]) for k in MODEL["features"]]


def expected_days(p):
    """Typical days in care for pets with these details. None if the model file is missing."""
    if MODEL is None:
        return None
    z = np.array(MODEL["coef"]) @ np.array(make_features(p)) + np.array(MODEL["intercept"])
    prob = np.exp(z - z.max())
    prob /= prob.sum()
    return float(prob @ np.array(MODEL["days"]))
