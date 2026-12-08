import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lifelines import KaplanMeierFitter
from prepare_data import prepare_data
from fit_models import fit_models

data = prepare_data()
models, comparison = fit_models(data)

times = np.linspace(0.1, 120, 400)

fig, ax = plt.subplots(figsize=(12, 7))

# Empirical survival curve
km = KaplanMeierFitter()

km.fit(
    data["tenure"],
    event_observed=data["churn"],
    label="Kaplan-Meier (Observed)"
)

km.plot_survival_function(
    ax=ax,
    ci_show=False,
    color="black",
    linestyle="--",
    linewidth=2
)

# Average predicted survival for each model
for name, model in models.items():

    survival = model.predict_survival_function(
        data, times=times
    ).mean(axis=1)

    ax.plot(
        times,
        survival,
        label=name,
        linewidth=2
    )

# Highlight extrapolation beyond observed data
ax.axvline(
    data["tenure"].max(),
    color="gray",
    linestyle=":",
    label="Maximum observed tenure"
)

ax.axvspan(
    data["tenure"].max(),
    120,
    color="gray",
    alpha=0.08
)

ax.set_title(
    "Comparison of Parametric AFT Survival Models",
    fontsize=16
)

ax.set_xlabel("Tenure (months)", fontsize=12)
ax.set_ylabel("Survival probability", fontsize=12)
ax.set_xlim(0, 120)
ax.set_ylim(0, 1.02)
ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig("survival_curves.png", dpi=300)
plt.close()

# Compare survival probabilities at selected months
months = [12, 24, 36, 60, 72, 120]

results = {}

for name, model in models.items():

    results[name] = model.predict_survival_function(
        data, times=months
    ).mean(axis=1).values

table = pd.DataFrame(results, index=months)
table.index.name = "Month"

print("\n--- AVERAGE SURVIVAL PROBABILITIES ---")
print(table.round(4).to_string())

table.to_csv("survival_probabilities.csv")

print("\nSurvival plot saved: survival_curves.png")
print("Survival probabilities saved successfully.")
