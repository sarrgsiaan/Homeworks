import pandas as pd
import matplotlib.pyplot as plt

# Business assumptions
RISK_THRESHOLD = 0.15
COST_PER_CUSTOMER = 25
RETENTION_EFFECTIVENESS = 0.25

df = pd.read_csv("customer_clv.csv")

active = df[df["churn"] == "No"].copy()

# Retention priority score
active["priority_score"] = (
    active["remaining_clv_60m"]
    * active["churn_risk_12m"]
)

# Identify at-risk customers
at_risk = active[
    active["churn_risk_12m"] >= RISK_THRESHOLD
].copy()

at_risk = at_risk.sort_values(
    "priority_score", ascending=False
)

# Population-level expected churn
expected_churns = active["churn_risk_12m"].sum()

# Expected churn among targeted customers
targeted_churns = at_risk["churn_risk_12m"].sum()

# Annual campaign budget
annual_budget = len(at_risk) * COST_PER_CUSTOMER

# Expected customers retained under the assumption
expected_saved = (
    targeted_churns * RETENTION_EFFECTIVENESS
)

# Risk-weighted CLV proxy
value_at_risk = at_risk["priority_score"].sum()

# Illustrative benefit proxy
potential_benefit = (
    value_at_risk * RETENTION_EFFECTIVENESS
)

net_benefit_proxy = potential_benefit - annual_budget

print("\n--- RETENTION ASSUMPTIONS ---")
print(f"Risk threshold: {RISK_THRESHOLD:.0%}")
print(f"Cost per targeted customer: ${COST_PER_CUSTOMER}")
print(f"Assumed effectiveness: {RETENTION_EFFECTIVENESS:.0%}")

print("\n--- ANNUAL RETENTION ANALYSIS ---")
print(f"Active customers: {len(active)}")
print(f"Expected annual churns: {expected_churns:.2f}")
print(f"At-risk customers: {len(at_risk)}")

print(
    f"Percentage of active customers at risk: "
    f"{len(at_risk) / len(active):.2%}"
)

print(
    f"Expected churns among targeted customers: "
    f"{targeted_churns:.2f}"
)

print(
    f"Average CLV of at-risk customers: "
    f"${at_risk['remaining_clv_60m'].mean():,.2f}"
)

print(
    f"Total CLV of at-risk customers: "
    f"${at_risk['remaining_clv_60m'].sum():,.2f}"
)

print(f"Risk-weighted CLV proxy: ${value_at_risk:,.2f}")
print(f"Proposed annual retention budget: ${annual_budget:,.2f}")
print(f"Expected customers retained: {expected_saved:.2f}")
print(f"Illustrative benefit proxy: ${potential_benefit:,.2f}")
print(f"Net benefit proxy: ${net_benefit_proxy:,.2f}")

# Sensitivity analysis
scenarios = []

for threshold in [0.10, 0.15, 0.20, 0.25, 0.30]:

    target = active[
        active["churn_risk_12m"] >= threshold
    ]

    scenarios.append({
        "Risk_Threshold": threshold,
        "Targeted_Customers": len(target),
        "Expected_Churns": target["churn_risk_12m"].sum(),
        "Annual_Budget": len(target) * COST_PER_CUSTOMER,
        "Expected_Retained": (
            target["churn_risk_12m"].sum()
            * RETENTION_EFFECTIVENESS
        )
    })

sensitivity = pd.DataFrame(scenarios)

print("\n--- BUDGET SENSITIVITY ANALYSIS ---")
print(sensitivity.round(2).to_string(index=False))

sensitivity.to_csv(
    "retention_budget_scenarios.csv",
    index=False
)

# Save main results
summary = pd.DataFrame([{
    "Active_Customers": len(active),
    "Expected_Annual_Churns": expected_churns,
    "Risk_Threshold": RISK_THRESHOLD,
    "At_Risk_Customers": len(at_risk),
    "Expected_Targeted_Churns": targeted_churns,
    "Total_At_Risk_CLV": at_risk["remaining_clv_60m"].sum(),
    "Risk_Weighted_CLV_Proxy": value_at_risk,
    "Annual_Budget": annual_budget,
    "Expected_Customers_Retained": expected_saved,
    "Benefit_Proxy": potential_benefit,
    "Net_Benefit_Proxy": net_benefit_proxy
}])

summary.to_csv(
    "retention_budget_summary.csv",
    index=False
)

at_risk.to_csv(
    "at_risk_customers.csv",
    index=False
)

print("\n--- TOP 10 RETENTION PRIORITIES ---")

columns = [
    "ID",
    "age",
    "tenure",
    "custcat",
    "remaining_clv_60m",
    "churn_risk_12m",
    "priority_score"
]

print(
    at_risk[columns].head(10)
    .round(4).to_string(index=False)
)

# Visualization
plt.figure(figsize=(11, 7))

plt.scatter(
    active["churn_risk_12m"] * 100,
    active["remaining_clv_60m"],
    color="steelblue",
    alpha=0.4,
    label="All active customers"
)

plt.scatter(
    at_risk["churn_risk_12m"] * 100,
    at_risk["remaining_clv_60m"],
    color="tomato",
    alpha=0.7,
    label="At-risk customers"
)

plt.axvline(
    RISK_THRESHOLD * 100,
    color="red",
    linestyle="--",
    label="Risk threshold"
)

plt.title("Customer Retention Priorities: CLV vs Churn Risk")
plt.xlabel("12-month churn probability (%)")
plt.ylabel("Remaining CLV ($)")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("retention_priorities.png", dpi=300)
plt.close()

print("\nRetention budget analysis completed successfully.")
