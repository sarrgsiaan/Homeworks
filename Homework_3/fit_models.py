import pandas as pd
from autograd import numpy as anp

from lifelines import (
    WeibullAFTFitter,
    LogNormalAFTFitter,
    LogLogisticAFTFitter,
    GeneralizedGammaRegressionFitter
)

from lifelines.fitters import ParametricRegressionFitter
from lifelines.utils import concordance_index
from prepare_data import prepare_data


# Exponential AFT model
class ExponentialAFTFitter(ParametricRegressionFitter):
    _fitted_parameter_names = ["lambda_"]

    def _cumulative_hazard(self, params, T, Xs):
        log_scale = Xs["lambda_"] @ params["lambda_"]
        return T * anp.exp(-log_scale)


def fit_models(data):
    features = data.drop(
        columns=["tenure", "churn"]
    ).columns.tolist()

    formula = " + ".join(features)

    candidates = {
        "Exponential": ExponentialAFTFitter(),
        "Weibull": WeibullAFTFitter(),
        "Log-Normal": LogNormalAFTFitter(),
        "Log-Logistic": LogLogisticAFTFitter(),
        "Generalized Gamma": GeneralizedGammaRegressionFitter()
    }

    models = {}
    results = []

    for name, model in candidates.items():
        print(f"\nFitting {name}...", flush=True)

        try:
            if name == "Exponential":
                model.fit(
                    data,
                    "tenure",
                    "churn",
                    regressors={"lambda_": formula}
                )

            elif name == "Generalized Gamma":
                model.fit(
                    data,
                    "tenure",
                    "churn",
                    regressors={
                        "mu_": formula,
                        "sigma_": "1",
                        "lambda_": "1"
                    }
                )

            else:
                model.fit(
                    data,
                    duration_col="tenure",
                    event_col="churn"
                )

            k = len(model.params_)
            n = len(data)

            survival_scores = model.predict_survival_function(
                data, times=[36]
            ).iloc[0]

            c_index = concordance_index(
                data["tenure"],
                survival_scores,
                data["churn"]
            )

            results.append({
                "Model": name,
                "Parameters": k,
                "Log-Likelihood": model.log_likelihood_,
                "AIC": model.AIC_,
                "BIC": -2 * model.log_likelihood_ + k * anp.log(n),
                "C-index": c_index
            })

            models[name] = model

            print(f"{name} fitted successfully.")

            filename = name.lower().replace(" ", "_").replace("-", "_")

            model.summary.to_csv(
                f"{filename}_coefficients.csv"
            )

        except Exception as error:
            print(f"{name} failed: {error}")

    comparison = pd.DataFrame(results).sort_values("AIC")

    return models, comparison


if __name__ == "__main__":
    data = prepare_data()

    models, comparison = fit_models(data)

    print("\n--- MODEL COMPARISON ---")
    print(comparison.round(4).to_string(index=False))

    comparison.to_csv(
        "model_comparison.csv", index=False
    )

    print("\nBest model by AIC:")
    print(comparison.iloc[0]["Model"])

    print("\nModel comparison saved successfully.")
