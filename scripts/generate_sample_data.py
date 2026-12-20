"""Generate the synthetic Stage 2 cohort used by the "Try sample data" button.

Columns: patient ID, baseline confounders (Age, Gender, CCI_Score), three
phenotype cluster domains (Dx_Cluster, Rx_Cluster, MPI_Cluster) and the
12-month mortality outcome fu1ybin. Mortality depends on the clusters beyond
the confounders, so Model 2 should improve on Model 1.

Usage: python scripts/generate_sample_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

N_PATIENTS = 1200
SEED = 2026
OUTPUT = Path(__file__).resolve().parents[1] / "sample_data" / "stage2_cohort.csv"


def generate(n: int = N_PATIENTS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(72, 11, n), 40, 99).round()
    gender = rng.choice(["Female", "Male"], size=n, p=[0.48, 0.52])
    cci = np.clip(rng.poisson(1.5 + (age - 60).clip(0) / 15), 0, 12)

    # Phenotype clusters: diagnoses (4), medications (3) and Multidimensional
    # Prognostic Index (3, ordered low → high risk, more likely with age).
    dx = rng.choice([1, 2, 3, 4], size=n, p=[0.40, 0.25, 0.20, 0.15])
    rx = rng.choice([1, 2, 3], size=n, p=[0.50, 0.30, 0.20])
    mpi_score = (age - 72) / 11 + 0.3 * cci + rng.normal(0, 1, n)
    mpi = np.digitize(mpi_score, np.quantile(mpi_score, [0.45, 0.8])) + 1

    logit = (
        -6.0 + 0.045 * age + 0.25 * (gender == "Male") + 0.18 * cci
        + np.select([dx == 2, dx == 3, dx == 4], [0.35, 0.75, 1.05], 0.0)
        + np.select([rx == 2, rx == 3], [0.1, 0.55], 0.0)
        + np.select([mpi == 2, mpi == 3], [0.55, 1.25], 0.0)
    )
    died = rng.binomial(1, 1 / (1 + np.exp(-logit)))

    frame = pd.DataFrame(
        {
            "Patient_ID": [f"PT-{i:05d}" for i in range(1, n + 1)],
            "Age": age,
            "Gender": gender,
            "CCI_Score": cci,
            "Dx_Cluster": dx,
            "Rx_Cluster": rx,
            "MPI_Cluster": mpi,
            "fu1ybin": died,
        }
    )
    for column, rate in {"Age": 0.015, "CCI_Score": 0.025, "Rx_Cluster": 0.02}.items():
        frame.loc[rng.random(n) < rate, column] = np.nan
    return frame.astype({"Rx_Cluster": "Int64"})


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data = generate()
    data.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(data)} rows to {OUTPUT} (event rate {data['fu1ybin'].mean():.1%})")
