import json
import numpy as np
import pandas as pd

from prepare_data import prepare_data
from final_model import fit_model


# Business assumptions
MONTHLY_PROFIT = 30
ANNUAL_DISCOUNT_RATE = 0.10
HORIZON = 60

MONTHLY_DISCOUNT_RATE = (
    (1 + ANNUAL_DISCOUNT_RATE) ** (1 / 12) - 1
)

# Load data and selected features
raw = pd.read_csv("telco.csv")
data = prepare_data()

with open("final_features.json") as file:
    features = json.load(file)

# Refit the final model
model = fit_model(data, features)

# Prediction periods
months = np.arange(1, HORIZON + 1)

discount_factors = (
    1 + MONTHLY_DISCOUNT_RATE
) ** months

max_time = int(data["tenure"].max()) + HORIZON

times = np.arange(1, max_time + 1)

# Predict survival probabilities
survival = model.predict_survival_function(
    data[features],
    times=times
).to_numpy()

results = raw.copy()

acquisition_clv = []
remaining_clv = []
churn_risk = []

for i in range(len(data)):

    tenure = int(data.iloc[i]["tenure"])
    churned = int(data.iloc[i]["churn"])

    # CLV estimated from the start of subscription
    initial_survival = survival[:HORIZON, i]

    initial_clv = np.sum(
        MONTHLY_PROFIT
        * initial_survival
        / discount_factors
    )

    acquisition_clv.append(initial_clv)

    # Customers who already churned
    if churned == 1:
        remaining_clv.append(0.0)
        churn_risk.append(np.nan)
        continue

    # Conditional survival for active customers
    current_survival = survival[tenure - 1, i]

    future_survival = survival[
        tenure + months - 1, i
    ]

    conditional_survival = np.clip(
        future_survival / current_survival,
        0,
        1
    )

    # Discounted remaining CLV
    clv = np.sum(
        MONTHLY_PROFIT
        * conditional_survival
        / discount_factors
    )

    # Probability of churn in the next 12 months
    risk = 1 - conditional_survival[11]

    remaining_clv.append(clv)
    churn_risk.append(risk)


results["acquisition_clv_60m"] = acquisition_clv
results["remaining_clv_60m"] = remaining_clv
results["churn_risk_12m"] = churn_risk

active = results[results["churn"] == "No"].copy()

results.to_csv(
    "customer_clv.csv", index=False
)

print("\n--- BUSINESS ASSUMPTIONS ---")
print(f"Monthly profit: ${MONTHLY_PROFIT}")
print(f"Annual discount rate: {ANNUAL_DISCOUNT_RATE:.0%}")
print(f"Forecast horizon: {HORIZON} months")

print("\n--- CLV SUMMARY ---")
print(f"Total customers: {len(results)}")
print(f"Active customers: {len(active)}")

print(
    f"Average acquisition CLV: "
    f"${results['acquisition_clv_60m'].mean():,.2f}"
)

print(
    f"Average remaining CLV: "
    f"${active['remaining_clv_60m'].mean():,.2f}"
)

print(
    f"Median remaining CLV: "
    f"${active['remaining_clv_60m'].median():,.2f}"
)

print(
    f"Total remaining CLV: "
    f"${active['remaining_clv_60m'].sum():,.2f}"
)

print("\n--- REMAINING CLV STATISTICS ---")
print(
    active["remaining_clv_60m"]
    .describe()
    .round(2)
)

print("\n--- CHURN RISK STATISTICS ---")
print(
    active["churn_risk_12m"]
    .describe()
    .round(4)
)

print("\n--- TOP 10 MOST VALUABLE ACTIVE CUSTOMERS ---")

columns = [
    "ID",
    "age",
    "tenure",
    "custcat",
    "remaining_clv_60m",
    "churn_risk_12m"
]

print(
    active.nlargest(10, "remaining_clv_60m")[columns]
    .round(4)
    .to_string(index=False)
)

print("\nCustomer CLV saved to customer_clv.csv")
