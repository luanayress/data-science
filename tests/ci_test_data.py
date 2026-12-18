"""Generate deterministic synthetic data for CI integration tests."""

from pathlib import Path

import numpy as np
import pandas as pd


def make_ci_dataset(rows: int = 400, random_state: int = 42) -> pd.DataFrame:
    """Create a non-sensitive dataset that satisfies the churn feature contracts."""
    rng = np.random.RandomState(random_state)
    age = rng.randint(18, 81, rows)
    tenure = rng.randint(0, 11, rows)
    products = rng.randint(1, 5, rows)
    active = rng.randint(0, 2, rows)
    risk = (
        0.025 * (age - 45)
        - 0.05 * (tenure - 5)
        + 0.35 * (products == 1)
        - 0.25 * active
        + rng.normal(0, 0.5, rows)
    )

    return pd.DataFrame({
        "CreditScore": rng.randint(350, 851, rows),
        "Geography": rng.choice(["France", "Spain", "Germany"], rows),
        "Gender": rng.choice(["Female", "Male"], rows),
        "Age": age,
        "Tenure": tenure,
        "Balance": rng.uniform(0, 200000, rows),
        "NumOfProducts": products,
        "HasCrCard": rng.randint(0, 2, rows),
        "IsActiveMember": active,
        "EstimatedSalary": rng.uniform(1000, 200000, rows),
        "Exited": (risk > np.median(risk)).astype(int),
        "Satisfaction Score": rng.randint(1, 6, rows),
        "Card Type": rng.choice(["SILVER", "GOLD", "PLATINUM", "DIAMOND"], rows),
        "Point Earned": rng.randint(100, 1001, rows),
    })


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    raw_data_path = project_root / "data" / "raw" / "Customer-Churn-Records.csv"
    raw_data_path.parent.mkdir(parents=True, exist_ok=True)
    make_ci_dataset().to_csv(raw_data_path, index=False)
    print("Generated deterministic synthetic CI dataset: {}".format(raw_data_path))


if __name__ == "__main__":
    main()
