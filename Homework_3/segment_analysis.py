import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("customer_clv.csv")

# Focus on active customers
active = df[df["churn"] == "No"].copy()

# Create age segments
active["age_group"] = pd.cut(
    active["age"],
    bins=[17, 29, 39, 49, 59, 100],
    labels=["18-29", "30-39", "40-49",
            "50-59", "60+"]
)

# Create tenure segments
active["tenure_group"] = pd.cut(
    active["tenure"],
    bins=[0, 12, 24, 36, 48, 60, 72],
    labels=["1-12", "13-24", "25-36",
            "37-48", "49-60", "61-72"]
)

segments = {
    "custcat": "Customer Category",
    "age_group": "Age Group",
    "tenure_group": "Tenure Group",
    "marital": "Marital Status",
    "internet": "Internet Service",
    "voice": "Voice Service",
    "region": "Region"
}

all_results = []

for column, name in segments.items():

    summary = active.groupby(
        column, observed=True
    ).agg(
        Customers=("ID", "count"),
        Average_CLV=("remaining_clv_60m", "mean"),
        Median_CLV=("remaining_clv_60m", "median"),
        Total_CLV=("remaining_clv_60m", "sum"),
        Average_Churn_Risk=("churn_risk_12m", "mean"),
        Expected_Churns=("churn_risk_12m", "sum")
    )

    summary["Average_Churn_Risk"] *= 100

    summary = summary.sort_values(
        "Average_CLV", ascending=False
    )

    print(f"\n--- {name.upper()} ---")
    print(summary.round(2).to_string())

    summary = summary.reset_index()

    summary = summary.rename(
        columns={column: "Segment"}
    )

    summary.insert(0, "Segment_Type", name)

    all_results.append(summary)

pd.concat(
    all_results, ignore_index=True
).to_csv("segment_summary.csv", index=False)

# Visualizations
sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(2, 2, figsize=(15, 11))

plot_columns = [
    "custcat",
    "age_group",
    "tenure_group",
    "internet"
]

for ax, column in zip(axes.flat, plot_columns):

    summary = active.groupby(
        column, observed=True
    )["remaining_clv_60m"].mean()

    bars = ax.bar(
        summary.index.astype(str),
        summary.values,
        color=sns.color_palette(
            "crest", len(summary)
        )
    )

    ax.bar_label(
        bars,
        fmt="$%.0f",
        padding=3,
        fontsize=10
    )

    ax.set_title(
        f"Average CLV by {segments[column]}"
    )

    ax.set_ylabel("Average remaining CLV ($)")
    ax.set_ylim(0, summary.max() * 1.18)

    ax.tick_params(axis="x", rotation=20)

fig.suptitle(
    "Customer Lifetime Value Across Segments",
    fontsize=18
)

plt.tight_layout()
plt.savefig("clv_segments.png", dpi=300)
plt.close()

# CLV distribution
plt.figure(figsize=(10, 6))

sns.histplot(
    data=active,
    x="remaining_clv_60m",
    bins=30,
    kde=True,
    color="steelblue"
)

plt.axvline(
    active["remaining_clv_60m"].mean(),
    color="red",
    linestyle="--",
    label="Mean CLV"
)

plt.title("Distribution of Remaining Customer Lifetime Value")
plt.xlabel("Remaining CLV ($)")
plt.ylabel("Number of Customers")
plt.legend()
plt.tight_layout()
plt.savefig("clv_distribution.png", dpi=300)
plt.close()

print("\n--- FILES CREATED ---")
print("segment_summary.csv")
print("clv_segments.png")
print("clv_distribution.png")

print("\nSegment analysis completed successfully.")
