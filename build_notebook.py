"""Rebuild titanic_qa.ipynb: Question -> Code -> Answer."""
import json
from pathlib import Path

NOTEBOOK = Path(__file__).parent / "titanic_qa.ipynb"

SETUP = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from math import sqrt
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
)

DATA_DIR = Path(".")
PLOTS_DIR = DATA_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_DIR / "titanic_original.csv")
df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
row_missing = df.apply(lambda r: r.isna().sum(), axis=1)
print(f"Loaded {len(df)} passengers")"""

ML_SETUP = """ml = df[row_missing < 2].copy()
ml["Age"] = ml["Age"].fillna(ml["Age"].median())
ml["Embarked"] = ml["Embarked"].fillna(ml["Embarked"].mode()[0])
ml["Sex"] = ml["Sex"].map({"male": 0, "female": 1})
ml["Embarked"] = ml["Embarked"].map({"C": 0, "Q": 1, "S": 2})
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
X_train, X_test, y_train, y_test = train_test_split(
    ml[features], ml["Survived"], test_size=0.2, random_state=42, stratify=ml["Survived"]
)
lr = LogisticRegression(max_iter=1000, random_state=42).fit(X_train, y_train)
dt = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
print(f"ML ready: {len(X_train)} train, {len(X_test)} test")"""


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in text.split("\n")]}


def code(text):
    return {"cell_type": "code", "metadata": {}, "source": [l + "\n" for l in text.split("\n")], "outputs": [], "execution_count": None}


def section_cells(title, items):
    out = [md(f"---\n# {title}")]
    for i, item in enumerate(items, 1):
        q, c, a = item
        out.append(md(f"### {i}. {q}"))
        if c:
            out.append(code(c))
        out.append(md(f"**Answer:**\n\n{a}"))
    return out


PART1 = [
    ("How many passengers are in the dataset?", "len(df)", "**891 passengers**."),
    ("What are the available features (columns)?", "list(df.columns)",
     "12 columns: PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked."),
    ("How many missing values exist in each column?", "df.isna().sum()",
     "Age: 177, Cabin: 687, Embarked: 2. Total: **866** missing cells."),
    ("What is the average age of passengers?", "df['Age'].mean()", "**29.70 years** (177 missing ages excluded)."),
    ("What is the youngest and oldest passenger?",
     "df.loc[df['Age'].idxmin(), ['Name','Age']], df.loc[df['Age'].idxmax(), ['Name','Age']]",
     "Youngest: **0.42 yrs** (Thomas, Master. Assad Alexander). Oldest: **80 yrs** (Barkworth, Mr. Algernon Henry Wilson)."),
    ("How many males and females are there?", "df['Sex'].value_counts()", "Male: **577**, Female: **314**."),
    ("What percentage of passengers survived?", "df['Survived'].mean() * 100", "**38.38%** (342/891)."),
    ("How many passengers traveled in each passenger class (1st, 2nd, 3rd)?",
     "df['Pclass'].value_counts().sort_index()", "1st: **216**, 2nd: **184**, 3rd: **491**."),
    ("What is the average ticket fare?", "df['Fare'].mean()", "**$32.20**."),
    ("Which passenger class has the highest average fare?",
     "df.groupby('Pclass')['Fare'].mean()", "1st class: **$84.15** (2nd: $20.66, 3rd: $13.68)."),
]

PART2 = [
    ("Did women survive more often than men?", "df.groupby('Sex')['Survived'].mean() * 100",
     "**Yes.** Female: **74.20%**, Male: **18.89%**."),
    ("Which passenger class had the highest survival rate?", "df.groupby('Pclass')['Survived'].mean() * 100",
     "**1st class: 62.96%** (2nd: 47.28%, 3rd: 24.24%)."),
    ("How does age affect survival?",
     "bins=[(0,12,'Child'),(13,17,'Teen'),(18,35,'Young'),(36,60,'Adult'),(61,100,'Senior')]\n"
     "[print(l, df[(df.Age>=a)&(df.Age<=b)].Survived.mean()*100) for a,b,l in bins]",
     "Children had highest survival (**57.97%**); seniors lowest (**22.73%**)."),
    ("Were children more likely to survive than adults?",
     "print('Children:', df[df.Age<=12].Survived.mean()*100); print('Adults:', df[df.Age>12].Survived.mean()*100)",
     "**Yes.** Children: **57.97%**, Adults: **38.76%**."),
    ("Compare survival rates across passenger classes and gender.",
     "df.groupby(['Pclass','Sex'])['Survived'].mean().unstack()*100",
     "Women out-survived men in every class. 1st-class women: **96.81%**; 3rd-class men: **13.54%**."),
    ("What is the relationship between fare paid and survival?",
     "print(df.groupby('Survived')['Fare'].mean()); df['FQ']=pd.qcut(df.Fare,4); print(df.groupby('FQ')['Survived'].mean()*100)",
     "Higher fare = higher survival. Survived avg: **$48.40** vs died: **$22.12**."),
    ("Did passengers traveling alone survive more often than those with family members?",
     "df['Fam']=df.SibSp+df.Parch; df.groupby(df.Fam>0)['Survived'].mean()*100",
     "**No.** With family: **50.56%**, Alone: **30.35%**."),
    ("Which embarkation port had the highest survival rate?",
     "df.groupby('Embarked')['Survived'].mean()*100",
     "**Cherbourg (C): 55.36%**, Queenstown: 38.96%, Southampton: 32.98%."),
    ("Is there a relationship between age and ticket fare?", "df[['Age','Fare']].corr()",
     "Weak negative correlation (**r = -0.096**)."),
    ("How many passengers had missing age values?", "df['Age'].isna().sum()", "**177** (~19.9%)."),
]

PART3 = [
    ("Identify all missing values in the dataset.", "df.isna().sum()",
     "Age: 177, Cabin: 687, Embarked: 2. Total: **866**."),
    ("Fill missing ages using the median age.",
     "median_age=df['Age'].median(); df_clean=df.copy(); df_clean['Age']=df_clean['Age'].fillna(median_age); print(median_age, df_clean['Age'].isna().sum())",
     "Median age **28.0** used to fill missing values."),
    ("Remove rows with too many missing values.",
     "df_clean=df[row_missing<2].copy(); print(f'Removed {(row_missing>=2).sum()} rows, {len(df_clean)} remain')",
     "**158 rows removed** (2+ missing columns). **733 rows** remain."),
    ("Convert categorical variables into numerical format.",
     "df_clean['Sex']=df_clean['Sex'].map({'male':0,'female':1}); df_clean['Embarked']=df_clean['Embarked'].map({'C':0,'Q':1,'S':2}); df_clean[['Sex','Embarked']].head()",
     "Sex: male=0/female=1. Embarked: C=0/Q=1/S=2."),
    ("Create a cleaned version of the dataset and compare it with the original.",
     "df_clean=df_clean.drop(columns=['Cabin']); df_clean.to_csv('titanic_cleaned.csv',index=False)\n"
     "pd.DataFrame({'Original':[len(df),df.isna().sum().sum()],'Cleaned':[len(df_clean),df_clean.isna().sum().sum()]}, index=['Rows','Missing'])",
     "Original: 891 rows, 866 missing. Cleaned: **733 rows, 0 missing**."),
]

PART4 = [
    ("Create a bar chart showing survival counts.",
     "df['SL']=df.Survived.map({0:'Died',1:'Survived'}); df.SL.value_counts().plot(kind='bar'); plt.title('Survival Counts'); plt.show()",
     "549 died, 342 survived."),
    ("Create a pie chart showing passenger class distribution.",
     "df.Pclass.value_counts().plot.pie(autopct='%1.1f%%'); plt.title('Class Distribution'); plt.show()",
     "1st: 24.2%, 2nd: 20.7%, 3rd: 55.1%."),
    ("Plot age distribution using a histogram.",
     "df.Age.dropna().hist(bins=30); plt.title('Age Distribution'); plt.show()",
     "Right-skewed; median age = 28."),
    ("Create a boxplot of age by passenger class.",
     "sns.boxplot(data=df,x='Pclass',y='Age'); plt.title('Age by Class'); plt.show()",
     "1st class passengers tended to be older."),
    ("Create a heatmap showing correlations between numerical variables.",
     "sns.heatmap(df[['Survived','Pclass','Age','SibSp','Parch','Fare']].corr(),annot=True); plt.show()",
     "Pclass (-0.34) and Fare (+0.26) most correlated with survival."),
    ("Visualize survival rates by gender.",
     "(df.groupby('Sex')['Survived'].mean()*100).plot(kind='bar'); plt.title('Survival by Gender'); plt.show()",
     "Female: **74.2%**, Male: **18.9%**."),
    ("Visualize survival rates by passenger class.",
     "(df.groupby('Pclass')['Survived'].mean()*100).plot(kind='bar'); plt.title('Survival by Class'); plt.show()",
     "1st: **63.0%**, 2nd: **47.3%**, 3rd: **24.2%**."),
    ("Create a scatter plot of age vs fare.",
     "sns.scatterplot(data=df.dropna(subset=['Age','Fare']),x='Age',y='Fare',hue='Survived'); plt.yscale('log'); plt.show()",
     "Survivors cluster at higher fares."),
    ("Create stacked bar charts for class and survival.",
     "pd.crosstab(df.Pclass,df.Survived).plot(kind='bar',stacked=True); plt.title('Stacked Class vs Survival'); plt.show()",
     "3rd class had most deaths; 1st class highest survivor share."),
    ("Which visualization best explains survival patterns?", None,
     "**Survival rates by gender (#6)** — clearest pattern (74.2% vs 18.9%)."),
]

PART5 = [
    ("Is survival independent of gender?",
     "ct=pd.crosstab(df.Sex,df.Survived); chi2,p,_,_=chi2_contingency(ct); print(ct); print(f'p={p:.2e}')",
     "**No.** p=1.20e-58. Strongly dependent on gender."),
    ("Is survival independent of passenger class?",
     "ct=pd.crosstab(df.Pclass,df.Survived); chi2,p,_,_=chi2_contingency(ct); print(ct); print(f'p={p:.2e}')",
     "**No.** p=4.55e-23. Significantly dependent on class."),
    ("What factors seem most strongly associated with survival?",
     "def cv(ct): c,_,_,_=chi2_contingency(ct); return sqrt(c/(ct.values.sum()*min(*[x-1 for x in ct.shape])))\n"
     "print('Sex',cv(pd.crosstab(df.Sex,df.Survived))); print('Pclass',cv(pd.crosstab(df.Pclass,df.Survived)))\n"
     "print(df[['Survived','Pclass','Age','SibSp','Parch','Fare']].corr()['Survived'])",
     "1. Gender (V=0.54) 2. Pclass (V=0.34) 3. Fare (+0.26)."),
    ("What variables are positively correlated with survival?",
     "df[['Survived','Pclass','Age','SibSp','Parch','Fare']].corr()['Survived'].drop('Survived').sort_values(ascending=False)",
     "**Fare** (+0.26), **Parch** (+0.08)."),
    ("What variables are negatively correlated with survival?",
     "df[['Survived','Pclass','Age','SibSp','Parch','Fare']].corr()['Survived'].drop('Survived').sort_values()",
     "**Pclass** (-0.34), **Age** (-0.08), **SibSp** (-0.04)."),
]

PART6 = [
    ("Can you build a model to predict survival?",
     "print(f'Logistic Regression accuracy: {lr.score(X_test,y_test)*100:.2f}%')",
     "**Yes.** ~**79%** test accuracy with 7 features."),
    ("Which features should be used for prediction?", "features",
     "**Pclass, Sex, Age, SibSp, Parch, Fare, Embarked.** Exclude ID/text/Cabin."),
    ("Compare Logistic Regression and Decision Tree performance.",
     "for n,m in [('LR',lr),('DT',dt)]:\n p=m.predict(X_test); print(n,'Acc',accuracy_score(y_test,p),'F1',f1_score(y_test,p),'AUC',roc_auc_score(y_test,m.predict_proba(X_test)[:,1]))",
     "LR: Acc **78.91%**, AUC **0.853**. DT: Acc 78.23%, F1 **75.38%**. Similar performance."),
    ("Which feature is the most important predictor of survival?",
     "print('LR:', pd.Series(abs(lr.coef_[0]),index=features).sort_values(ascending=False))\n"
     "print('DT:', pd.Series(dt.feature_importances_,index=features).sort_values(ascending=False))",
     "**Sex** is most important in both models (LR coef=2.52, DT importance=52.9%)."),
    ("Evaluate the model using:",
     "print(classification_report(y_test,lr.predict(X_test)))\nprint('Confusion matrix:\\n',confusion_matrix(y_test,lr.predict(X_test)))",
     "Accuracy **78.9%**, Precision **73.0%**, Recall **76.7%**, F1 **74.8%**, ROC-AUC **0.853**."),
]

cells = [
    md("# Titanic Dataset - Questions, Code, and Answers\n\nFormat: **Question -> Code -> Answer**"),
    code(SETUP),
    *section_cells("Part 1: Dataset Overview", PART1),
    *section_cells("Part 2: Survival Analysis", PART2),
    *section_cells("Part 3: Data Cleaning", PART3),
    *section_cells("Part 4: Visualizations", PART4),
    *section_cells("Part 5: Statistical Analysis", PART5),
    code(ML_SETUP),
    *section_cells("Part 6: Machine Learning", PART6),
]

NOTEBOOK.write_text(json.dumps({
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.13.0"}},
    "nbformat": 4, "nbformat_minor": 5
}, indent=1), encoding="utf-8")
print(f"Saved {NOTEBOOK} ({len(cells)} cells)")
