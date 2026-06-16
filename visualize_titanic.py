import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DATA_DIR = Path(__file__).parent
PLOTS_DIR = DATA_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_DIR / "titanic_original.csv")
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
df["SurvivedLabel"] = df["Survived"].map({0: "Did Not Survive", 1: "Survived"})
df["PclassLabel"] = df["Pclass"].map({1: "1st Class", 2: "2nd Class", 3: "3rd Class"})

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (8, 5)

# 1. Bar chart - survival counts
fig, ax = plt.subplots()
survival_counts = df["SurvivedLabel"].value_counts().reindex(["Did Not Survive", "Survived"])
colors = ["#c44e52", "#55a868"]
survival_counts.plot(kind="bar", ax=ax, color=colors, edgecolor="black")
ax.set_title("Titanic Survival Counts")
ax.set_xlabel("Outcome")
ax.set_ylabel("Number of Passengers")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
for i, v in enumerate(survival_counts):
    ax.text(i, v + 8, str(v), ha="center", fontweight="bold")
plt.tight_layout()
fig.savefig(PLOTS_DIR / "01_survival_counts_bar.png", dpi=150)
plt.close()

# 2. Pie chart - passenger class distribution
fig, ax = plt.subplots()
class_counts = df["PclassLabel"].value_counts().reindex(["1st Class", "2nd Class", "3rd Class"])
ax.pie(class_counts, labels=class_counts.index, autopct="%1.1f%%", startangle=90,
       colors=["#8172b3", "#ccb974", "#64b5cd"], explode=(0.03, 0.03, 0.03))
ax.set_title("Passenger Class Distribution")
plt.tight_layout()
fig.savefig(PLOTS_DIR / "02_class_distribution_pie.png", dpi=150)
plt.close()

# 3. Histogram - age distribution
fig, ax = plt.subplots()
df["Age"].dropna().hist(bins=30, ax=ax, color="#4c72b0", edgecolor="white")
ax.set_title("Age Distribution of Passengers")
ax.set_xlabel("Age")
ax.set_ylabel("Frequency")
ax.axvline(df["Age"].median(), color="red", linestyle="--", label=f"Median: {df['Age'].median():.0f}")
ax.legend()
plt.tight_layout()
fig.savefig(PLOTS_DIR / "03_age_histogram.png", dpi=150)
plt.close()

# 4. Boxplot - age by passenger class
fig, ax = plt.subplots()
order = ["1st Class", "2nd Class", "3rd Class"]
sns.boxplot(data=df, x="PclassLabel", y="Age", order=order, ax=ax, palette="Set2")
ax.set_title("Age Distribution by Passenger Class")
ax.set_xlabel("Passenger Class")
ax.set_ylabel("Age")
plt.tight_layout()
fig.savefig(PLOTS_DIR / "04_age_by_class_boxplot.png", dpi=150)
plt.close()

# 5. Heatmap - correlations between numerical variables
fig, ax = plt.subplots(figsize=(8, 6))
numeric = df[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]].copy()
corr = numeric.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, square=True)
ax.set_title("Correlation Heatmap of Numerical Variables")
plt.tight_layout()
fig.savefig(PLOTS_DIR / "05_correlation_heatmap.png", dpi=150)
plt.close()

# 6. Survival rates by gender
fig, ax = plt.subplots()
gender_survival = df.groupby("Sex")["Survived"].mean().reindex(["female", "male"]) * 100
bars = ax.bar(["Female", "Male"], gender_survival.values, color=["#e377c2", "#1f77b4"], edgecolor="black")
ax.set_title("Survival Rate by Gender")
ax.set_ylabel("Survival Rate (%)")
ax.set_ylim(0, 100)
for bar, val in zip(bars, gender_survival.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 2, f"{val:.1f}%", ha="center", fontweight="bold")
plt.tight_layout()
fig.savefig(PLOTS_DIR / "06_survival_by_gender.png", dpi=150)
plt.close()

# 7. Survival rates by passenger class
fig, ax = plt.subplots()
class_survival = df.groupby("Pclass")["Survived"].mean().reindex([1, 2, 3]) * 100
bars = ax.bar(["1st Class", "2nd Class", "3rd Class"], class_survival.values,
              color=["#8172b3", "#ccb974", "#64b5cd"], edgecolor="black")
ax.set_title("Survival Rate by Passenger Class")
ax.set_ylabel("Survival Rate (%)")
ax.set_ylim(0, 100)
for bar, val in zip(bars, class_survival.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 2, f"{val:.1f}%", ha="center", fontweight="bold")
plt.tight_layout()
fig.savefig(PLOTS_DIR / "07_survival_by_class.png", dpi=150)
plt.close()

# 8. Scatter plot - age vs fare
fig, ax = plt.subplots(figsize=(9, 5))
scatter_df = df.dropna(subset=["Age", "Fare"])
sns.scatterplot(data=scatter_df, x="Age", y="Fare", hue="SurvivedLabel",
                alpha=0.7, ax=ax, palette={"Did Not Survive": "#c44e52", "Survived": "#55a868"})
ax.set_title("Age vs Fare (colored by Survival)")
ax.set_xlabel("Age")
ax.set_ylabel("Fare")
ax.set_yscale("log")
plt.tight_layout()
fig.savefig(PLOTS_DIR / "08_age_vs_fare_scatter.png", dpi=150)
plt.close()

# 9. Stacked bar charts - class and survival
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Stacked by class
class_surv = pd.crosstab(df["PclassLabel"], df["SurvivedLabel"])[["Did Not Survive", "Survived"]]
class_surv = class_surv.reindex(["1st Class", "2nd Class", "3rd Class"])
class_surv.plot(kind="bar", stacked=True, ax=axes[0], color=["#c44e52", "#55a868"], edgecolor="black")
axes[0].set_title("Survival Counts by Class (Stacked)")
axes[0].set_xlabel("Passenger Class")
axes[0].set_ylabel("Count")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)
axes[0].legend(title="Outcome")

# Stacked by gender
gender_surv = pd.crosstab(df["Sex"], df["SurvivedLabel"])[["Did Not Survive", "Survived"]]
gender_surv = gender_surv.reindex(["female", "male"])
gender_surv.index = ["Female", "Male"]
gender_surv.plot(kind="bar", stacked=True, ax=axes[1], color=["#c44e52", "#55a868"], edgecolor="black")
axes[1].set_title("Survival Counts by Gender (Stacked)")
axes[1].set_xlabel("Gender")
axes[1].set_ylabel("Count")
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
axes[1].legend(title="Outcome")

plt.tight_layout()
fig.savefig(PLOTS_DIR / "09_stacked_bar_class_survival.png", dpi=150)
plt.close()

# Bonus: class x gender survival rate (best for Q10 discussion)
fig, ax = plt.subplots(figsize=(8, 5))
combo = df.groupby(["PclassLabel", "Sex"])["Survived"].mean().unstack() * 100
combo = combo.reindex(["1st Class", "2nd Class", "3rd Class"])
combo.columns = ["Female", "Male"]
combo.plot(kind="bar", ax=ax, color=["#e377c2", "#1f77b4"], edgecolor="black")
ax.set_title("Survival Rate by Class and Gender")
ax.set_ylabel("Survival Rate (%)")
ax.set_xlabel("Passenger Class")
ax.set_ylim(0, 105)
ax.legend(title="Gender")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
for container in ax.containers:
    ax.bar_label(container, fmt="%.0f%%", padding=2)
plt.tight_layout()
fig.savefig(PLOTS_DIR / "10_survival_class_gender.png", dpi=150)
plt.close()

print("All plots saved to:", PLOTS_DIR)
for p in sorted(PLOTS_DIR.glob("*.png")):
    print(" ", p.name)