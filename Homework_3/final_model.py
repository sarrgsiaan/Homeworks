import pandas as pd
import numpy as np
import json

from scipy.stats import chi2
from lifelines import LogNormalAFTFitter
from prepare_data import prepare_data


def fit_model(data, features):
    model = LogNormalAFTFitter()

    model.fit(
        data[["tenure", "churn"] + features],
        duration_col="tenure",
        event_col="churn"
    )

    return model


def select_features(data, alpha=0.05):

    features = data.drop(
        columns=["tenure", "churn"]
    ).columns.tolist()

    groups = {}

    for feature in features:
        if feature.startswith("region_"):
            group = "region"
        elif feature.startswith("ed_"):
            group = "education"
        elif feature.startswith("custcat_"):
            group = "customer_category"
        else:
            group = feature

        groups.setdefault(group, []).append(feature)

    model = fit_model(data, features)
    full_model = model

    removed = []

    print("\n--- BACKWARD FEATURE SELECTION ---")

    while groups:
        tests = []

        for group, columns in groups.items():

            remaining = [
                f for f in features
                if f not in columns
            ]

            reduced = fit_model(data, remaining)

            statistic = max(
                0,
                2 * (
                    model.log_likelihood_
                    - reduced.log_likelihood_
                )
            )

            p_value = chi2.sf(
                statistic, df=len(columns)
            )

            tests.append(
                (p_value, group, remaining, reduced)
            )

        p_value, group, remaining, reduced = max(
            tests, key=lambda x: x[0]
        )

        if p_value <= alpha:
            print("\n--- FINAL FEATURE GROUP TESTS ---")

            for test in tests:
                print(
                    f"{test[1]}: p = {test[0]:.6f}"
                )

            break

        print(
            f"Removing {group}: p = {p_value:.4f}"
        )

        removed.append({
            "Feature": group,
            "p_value": p_value
        })

        features = remaining
        model = reduced
        del groups[group]

    pd.DataFrame(removed).to_csv(
        "removed_features.csv", index=False
    )

    return model, features, full_model


if __name__ == "__main__":

    data = prepare_data()

    model, features, full_model = select_features(data)

    print("\n--- FINAL FEATURES ---")

    for feature in features:
        print(feature)

    print("\n--- FINAL MODEL SUMMARY ---")

    model.print_summary()

    print("\n--- MODEL COMPARISON ---")

    comparison = pd.DataFrame({
        "Model": ["Full Log-Normal", "Final Log-Normal"],
        "Parameters": [
            len(full_model.params_),
            len(model.params_)
        ],
        "AIC": [
            full_model.AIC_,
            model.AIC_
        ],
        "BIC": [
            -2 * full_model.log_likelihood_
            + len(full_model.params_) * np.log(len(data)),
            -2 * model.log_likelihood_
            + len(model.params_) * np.log(len(data))
        ],
        "C-index": [
            full_model.concordance_index_,
            model.concordance_index_
        ]
    })

    print(comparison.round(4).to_string(index=False))

    comparison.to_csv(
        "final_model_comparison.csv", index=False
    )

    model.summary.to_csv(
        "final_model_coefficients.csv"
    )

    with open("final_features.json", "w") as file:
        json.dump(features, file, indent=4)

    print("\nFinal model saved successfully.")
