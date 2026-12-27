"""Turns a raw CSV table into clean numbers for machine learning.

python preprocess.py                                   example: penguins.csv, target "species"
python preprocess.py RawData.csv --target price        your own file
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor() -> ColumnTransformer:
    """Numbers: fill gaps with the median, then scale. Text: fill gaps, then one column per category."""
    numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    texts = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    return ColumnTransformer(
        [("numbers", numbers, make_column_selector(dtype_include="number")),
         ("texts", texts, make_column_selector(dtype_exclude="number"))],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def prepare(table: pd.DataFrame, target: str, test_size: float = 0.2, seed: int = 42):
    """Returns X_train, X_test, y_train, y_test. Everything is learned from the training rows only."""
    if target not in table:
        raise ValueError(f"No column '{target}'. Columns: {', '.join(table.columns)}")
    table = table.dropna(subset=[target]).drop_duplicates()
    X, y = table.drop(columns=target), table[target]
    is_class = not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 20
    stratify = y if is_class and y.value_counts().min() >= 2 else None  # keep the class shares equal in both parts
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=stratify)
    preprocessor = build_preprocessor()
    return preprocessor.fit_transform(X_train), preprocessor.transform(X_test), y_train, y_test


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", nargs="?", default=Path(__file__).with_name("penguins.csv"))
    parser.add_argument("--target", default="species", help="the column to predict")
    parser.add_argument("--out", type=Path, default=Path("prepared"), help="folder for train.csv and test.csv")
    args = parser.parse_args()

    table = pd.read_csv(args.file)
    print(f"Read {len(table)} rows, {table.shape[1]} columns, {int(table.isna().sum().sum())} empty cells")
    try:
        X_train, X_test, y_train, y_test = prepare(table, args.target)
    except ValueError as error:
        raise SystemExit(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{args.target: y_train}).to_csv(args.out / "train.csv", index=False)
    X_test.assign(**{args.target: y_test}).to_csv(args.out / "test.csv", index=False)
    print(X_train.head().round(2).to_string())
    print(f"Saved {len(X_train)} training and {len(X_test)} test rows, {X_train.shape[1]} features, in {args.out}/")


if __name__ == "__main__":
    main()
