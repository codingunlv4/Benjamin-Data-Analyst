import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).parent
PLOTS_DIR = DATA_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

# Load and prepare data (same cleaning as clean_titanic.py)
df = pd.read_csv(DATA_DIR / "titanic_original.csv")

def is_missing(series):
    return series.isna() | (series.astype(str).str.strip() == "")

row_missing = df.apply(lambda row: is_missing(row).sum(), axis=1)
df = df[row_missing < 2].copy()
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
df["Embarked"] = df["Embarked"].map({"C": 0, "Q": 1, "S": 2})

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
TARGET = "Survived"

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Models
lr = LogisticRegression(max_iter=1000, random_state=42)
dt = DecisionTreeClassifier(max_depth=4, random_state=42)

lr.fit(X_train, y_train)
dt.fit(X_train, y_train)

models = {"Logistic Regression": lr, "Decision Tree": dt}

print("=" * 60)
print("Q1: Can you build a model to predict survival?")
print("=" * 60)
print("Yes. Binary classification models trained on 7 features.")
print(f"Training set: {len(X_train)} rows | Test set: {len(X_test)} rows")

print("\n" + "=" * 60)
print("Q2: Which features should be used for prediction?")
print("=" * 60)
print("Recommended features:", ", ".join(FEATURES))
print("Excluded: PassengerId, Name, Ticket, Cabin (IDs/text/too many missing)")

print("\n" + "=" * 60)
print("Q3: Compare Logistic Regression and Decision Tree")
print("=" * 60)

results = []
for name, model in models.items():
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    cv_acc = cross_val_score(model, X, y, cv=5, scoring="accuracy").mean()
    row = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "CV Accuracy (5-fold)": cv_acc,
    }
    results.append(row)

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nLogistic Regression - Classification Report:")
print(classification_report(y_test, lr.predict(X_test), target_names=["Died", "Survived"]))

print("Decision Tree - Classification Report:")
print(classification_report(y_test, dt.predict(X_test), target_names=["Died", "Survived"]))

print("\nConfusion Matrices (Test Set):")
for name, model in models.items():
    cm = confusion_matrix(y_test, model.predict(X_test))
    print(f"\n{name}:")
    print(f"  [[TN={cm[0,0]}, FP={cm[0,1]}],")
    print(f"   [FN={cm[1,0]}, TP={cm[1,1]}]]")

print("\n" + "=" * 60)
print("Q4: Most important predictor of survival")
print("=" * 60)

# Logistic regression coefficients (absolute value)
lr_importance = pd.Series(np.abs(lr.coef_[0]), index=FEATURES).sort_values(ascending=False)
print("\nLogistic Regression (|coefficients|):")
for feat, val in lr_importance.items():
    sign = "+" if lr.coef_[0][list(FEATURES).index(feat)] > 0 else "-"
    print(f"  {feat:10s}: {val:.4f} ({sign} effect on survival)")

# Decision tree feature importances
dt_importance = pd.Series(dt.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nDecision Tree (feature importances):")
for feat, val in dt_importance.items():
    print(f"  {feat:10s}: {val:.4f}")

top_lr = lr_importance.index[0]
top_dt = dt_importance.index[0]
print(f"\nMost important - Logistic Regression: {top_lr}")
print(f"Most important - Decision Tree:         {top_dt}")

print("\n" + "=" * 60)
print("Q5: Model evaluation metrics")
print("=" * 60)
print("Metrics used: Accuracy, Precision, Recall, F1-Score, ROC-AUC,")
print("Confusion Matrix, 5-fold Cross-Validation Accuracy")

# ROC curve plot
fig, ax = plt.subplots(figsize=(7, 5))
for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", label="Random guess")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves - Survival Prediction")
ax.legend()
plt.tight_layout()
fig.savefig(PLOTS_DIR / "11_roc_curves.png", dpi=150)
plt.close()

# Feature importance bar chart
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
lr_importance.sort_values().plot(kind="barh", ax=axes[0], color="#4c72b0")
axes[0].set_title("Logistic Regression |Coefficients|")
dt_importance.sort_values().plot(kind="barh", ax=axes[1], color="#55a868")
axes[1].set_title("Decision Tree Feature Importance")
plt.tight_layout()
fig.savefig(PLOTS_DIR / "12_feature_importance.png", dpi=150)
plt.close()

print("\nSaved: plots/11_roc_curves.png, plots/12_feature_importance.png")

best = results_df.loc[results_df["F1"].idxmax(), "Model"]
print(f"\nBest model by F1-Score on test set: {best}")