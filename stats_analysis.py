import pandas as pd
from pathlib import Path
from math import sqrt
from scipy.stats import chi2_contingency

df = pd.read_csv(Path(__file__).parent / "titanic_original.csv")
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")

def cramers_v(ct):
    chi2, p, dof, expected = chi2_contingency(ct)
    n = ct.values.sum()
    r, k = ct.shape
    return sqrt(chi2 / (n * (min(r - 1, k - 1))))

print("=== Q1: Survival vs Gender ===")
ct_sex = pd.crosstab(df["Sex"], df["Survived"])
print(ct_sex)
chi2, p, dof, expected = chi2_contingency(ct_sex)
print(f"Chi-square: {chi2:.4f}, df={dof}, p-value: {p:.2e}")
print("Independent at alpha=0.05?", "Yes" if p > 0.05 else "No")
print(f"Cramer's V: {cramers_v(ct_sex):.4f}")
for sex in ["female", "male"]:
    rate = df.loc[df["Sex"] == sex, "Survived"].mean() * 100
    print(f"  {sex}: {rate:.2f}% survived")

print("\n=== Q2: Survival vs Passenger Class ===")
ct_class = pd.crosstab(df["Pclass"], df["Survived"])
print(ct_class)
chi2, p, dof, expected = chi2_contingency(ct_class)
print(f"Chi-square: {chi2:.4f}, df={dof}, p-value: {p:.2e}")
print("Independent at alpha=0.05?", "Yes" if p > 0.05 else "No")
print(f"Cramer's V: {cramers_v(ct_class):.4f}")
for c in [1, 2, 3]:
    rate = df.loc[df["Pclass"] == c, "Survived"].mean() * 100
    print(f"  Class {c}: {rate:.2f}% survived")

print("\n=== Q4 and Q5: Correlations with Survived ===")
numeric = df[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]]
corr = numeric.corr()["Survived"].drop("Survived").sort_values(ascending=False)
for var, val in corr.items():
    print(f"  {var:8s}: {val:+.4f}")
print("\nPositive:", ", ".join(f"{v} ({corr[v]:+.4f})" for v in corr.index if corr[v] > 0))
print("Negative:", ", ".join(f"{v} ({corr[v]:+.4f})" for v in corr.index if corr[v] < 0))

print("\n=== Q3: Strongest factors ===")
v_emb = cramers_v(pd.crosstab(df["Embarked"].fillna("Missing"), df["Survived"]))
print(f"Cramer's V - Sex:      {cramers_v(ct_sex):.4f}")
print(f"Cramer's V - Pclass:   {cramers_v(ct_class):.4f}")
print(f"Cramer's V - Embarked: {v_emb:.4f}")
print(f"|Pearson r| - Fare:    {abs(corr['Fare']):.4f}")
print(f"|Pearson r| - Pclass:  {abs(corr['Pclass']):.4f}")
print(f"|Pearson r| - Age:     {abs(corr['Age']):.4f}")