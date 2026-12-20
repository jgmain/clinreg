"""Generate the synthetic master patient dataset used by the "Try sample data" button.

Usage: python scripts/generate_sample_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

N_PATIENTS = 800
SEED = 2026
OUTPUT = Path(__file__).resolve().parents[1] / "sample_data" / "master_patient_dataset.csv"


def generate(n: int = N_PATIENTS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(67, 13, n), 18, 98).round()
    gender = rng.choice(["Female", "Male"], size=n, p=[0.46, 0.54])
    cci = np.clip(rng.poisson(1.2 + (age - 50).clip(0) / 18), 0, 12)
    frailty = np.clip(rng.beta(2, 6, n) + (age - 65) / 250, 0, 1).round(3)
    admission = rng.choice(["Elective", "Emergency"], size=n, p=[0.6, 0.4])
    bmi = rng.normal(27.5, 5, n).round(1)

    # True data-generating model includes frailty and admission type, which
    # Model 2 can add on top of the Model 1 baseline covariates.
    logit = (
        -7.2 + 0.055 * age + 0.30 * (gender == "Male") + 0.32 * cci
        + 2.4 * frailty + 0.6 * (admission == "Emergency")
    )
    mortality = rng.binomial(1, 1 / (1 + np.exp(-logit)))

    frame = pd.DataFrame(
        {
            "Patient_ID": [f"PT-{i:05d}" for i in range(1, n + 1)],
            "Age": age,
            "Gender": gender,
            "CCI_Score": cci,
            "BMI": bmi,
            "Admission_Type": admission,
            "Frailty_Index": frailty,
            "Mortality_30d": mortality,
        }
    )
    for column, rate in {"Age": 0.02, "CCI_Score": 0.035, "BMI": 0.06, "Frailty_Index": 0.04}.items():
        frame.loc[rng.random(n) < rate, column] = np.nan
    return frame


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data = generate()
    data.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(data)} rows to {OUTPUT} (event rate {data['Mortality_30d'].mean():.1%})")
