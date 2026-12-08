import pandas as pd
import numpy as np


def prepare_data():
    df = pd.read_csv("telco.csv")

    data = df.drop(columns=["ID"]).copy()

    # Convert binary variables
    binary_cols = [
        "churn", "retire", "voice",
        "internet", "forward"
    ]

    for col in binary_cols:
        data[col] = data[col].map({"Yes": 1, "No": 0})

    data["gender"] = data["gender"].map({
        "Male": 1, "Female": 0
    })

    data["marital"] = data["marital"].map({
        "Married": 1, "Unmarried": 0
    })

    # Transform skewed income
    data["log_income"] = np.log(data["income"])
    data = data.drop(columns=["income"])

    # Encode categorical variables
    data = pd.get_dummies(
        data,
        columns=["region", "ed", "custcat"],
        drop_first=True,
        dtype=int
    )

    # Simplify column names
    data.columns = (
        data.columns
        .str.lower()
        .str.replace(r"[^a-z0-9_]+", "_", regex=True)
    )

    assert data.isnull().sum().sum() == 0
    assert (data["tenure"] > 0).all()

    return data


if __name__ == "__main__":
    data = prepare_data()

    print("\n--- PREPARED DATA SHAPE ---")
    print(data.shape)

    print("\n--- MODEL VARIABLES ---")
    print(data.columns.tolist())

    print("\n--- FIRST 5 ROWS ---")
    print(data.head().to_string())

    print("\n--- MISSING VALUES ---")
    print(data.isnull().sum().sum())

    print("\n--- EVENT DISTRIBUTION ---")
    print(data["churn"].value_counts())

    print("\nData preparation completed successfully.")
