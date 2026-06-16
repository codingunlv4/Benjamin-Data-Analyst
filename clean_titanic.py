import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent
ORIGINAL_PATH = DATA_DIR / "titanic_original.csv"
CLEANED_PATH = DATA_DIR / "titanic_cleaned.csv"
DROP_COLUMNS = ["Cabin"]
MISSING_ROW_THRESHOLD = 2

def is_missing(series):
    return series.isna() | (series.astype(str).str.strip() == "")

def count_missing(df):
    return pd.Series({col: is_missing(df[col]).sum() for col in df.columns})

def main():
    df = pd.read_csv(ORIGINAL_PATH)
    original = df.copy()

    print("=" * 60)
    print("STEP 1: Identify all missing values")
    print("=" * 60)
    missing_before = count_missing(df)
    print("\nMissing values per column:")
    for col, count in missing_before.items():
        pct = 100 * count / len(df)
        print(f"  {col:14s}: {count:4d} ({pct:5.1f}%)")
    print(f"\nTotal missing cells: {missing_before.sum()}")

    row_missing = df.apply(lambda row: is_missing(row).sum(), axis=1)
    print("\nMissing values per row:")
    print(row_missing.value_counts().sort_index().to_string())

    print("\n" + "=" * 60)
    print("STEP 3: Remove rows with too many missing values")
    print(f"  (threshold: {MISSING_ROW_THRESHOLD}+ missing columns per row)")
    print("=" * 60)
    rows_before = len(df)
    df = df[row_missing < MISSING_ROW_THRESHOLD].copy()
    print(f"Removed {rows_before - len(df)} rows -> {len(df)} rows remain")

    print("\n" + "=" * 60)
    print("STEP 2: Fill missing ages using median age")
    print("=" * 60)
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    median_age = df["Age"].median()
    age_missing = df["Age"].isna().sum()
    df["Age"] = df["Age"].fillna(median_age)
    print(f"Median age: {median_age:.1f}")
    print(f"Filled {age_missing} missing Age values")

    embarked_mode = df["Embarked"].mode()[0]
    embarked_missing = is_missing(df["Embarked"]).sum()
    df["Embarked"] = df["Embarked"].fillna(embarked_mode)
    print(f"Filled {embarked_missing} missing Embarked values with mode {embarked_mode!r}")

    df = df.drop(columns=DROP_COLUMNS)
    print(f"Dropped columns with excessive missing data: {DROP_COLUMNS}")

    print("\n" + "=" * 60)
    print("STEP 4: Convert categorical variables to numerical format")
    print("=" * 60)
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df["Embarked"] = df["Embarked"].map({"C": 0, "Q": 1, "S": 2})
    print("  Sex:      male=0, female=1")
    print("  Embarked: C=0, Q=1, S=2")

    df.to_csv(CLEANED_PATH, index=False)
    print(f"\nSaved cleaned dataset to: {CLEANED_PATH}")

    print("\n" + "=" * 60)
    print("STEP 5: Compare original vs cleaned dataset")
    print("=" * 60)
    print(f"\n{'Metric':<30} {'Original':>15} {'Cleaned':>15}")
    print("-" * 62)
    print(f"{'Rows':<30} {len(original):>15} {len(df):>15}")
    print(f"{'Columns':<30} {len(original.columns):>15} {len(df.columns):>15}")
    print(f"{'Total missing values':<30} {count_missing(original).sum():>15} {count_missing(df).sum():>15}")

    print("\nColumn comparison:")
    print(f"{'Column':<14} {'Orig missing':>12} {'Clean missing':>13} {'dtype':>10}")
    print("-" * 52)
    for col in df.columns:
        orig_miss = count_missing(original)[col] if col in original.columns else "N/A"
        clean_miss = count_missing(df)[col]
        print(f"{col:<14} {str(orig_miss):>12} {clean_miss:>13} {str(df[col].dtype):>10}")

    dropped = sorted(set(original.columns) - set(df.columns))
    if dropped:
        print(f"\nDropped columns: {dropped}")

    print("\nOriginal describe (numeric):")
    print(original.describe().to_string())
    print("\nCleaned describe:")
    print(df.describe().to_string())

if __name__ == "__main__":
    main()