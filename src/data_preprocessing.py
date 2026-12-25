
"""
data_cleaning.py

Reusable data cleaning functions for the
Video Game Sales Analysis project.
"""

import pandas as pd
from pathlib import Path


def load_data(file_path):
    """
    Load a CSV dataset.

    Parameters
    ----------
    file_path : str or Path
        Path to the CSV file.

    Returns
    -------
    pandas.DataFrame
        Loaded dataset.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    df = pd.read_csv(file_path)

    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    return df


def standardize_columns(df):
    """
    Standardize column names:
    lowercase, remove spaces and special characters.
    """
    df = df.copy()

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )

    return df


def remove_duplicates(df):
    """Remove exact duplicate rows."""
    df = df.copy()

    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)

    print(f"Removed {removed} duplicate rows.")

    return df


def handle_missing_values(df):
    """
    Remove records without a game name.
    Keep missing year and publisher values as NaN.
    """
    df = df.copy()

    if "name" in df.columns:
        df["name"] = df["name"].astype("string").str.strip()

        df = df[
            df["name"].notna() & (df["name"] != "")
        ]

    print("Missing values handled.")

    return df


def convert_data_types(df):
    """
    Convert year and sales columns to numeric types.
    Invalid values are converted to NaN.
    """
    df = df.copy()

    if "year" in df.columns:
        df["year"] = pd.to_numeric(
            df["year"], errors="coerce"
        )

    sales_columns = [
        col for col in df.columns
        if col.endswith("_sales") or col == "global_sales"
    ]

    for col in sales_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    return df


def clean_data(df):
    """
    Execute the complete data cleaning workflow.

    Parameters
    ----------
    df : pandas.DataFrame
        Raw video game sales dataset.

    Returns
    -------
    pandas.DataFrame
        Cleaned dataset.
    """
    print("Starting data cleaning...")

    df = standardize_columns(df)
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = convert_data_types(df)

    print("Data cleaning completed!")
    print(f"Final dataset shape: {df.shape}")

    return df


def save_cleaned_data(df, output_path):
    """
    Save cleaned data to a CSV file.
    """
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output_path, index=False)

    print(f"Cleaned data saved to: {output_path}")

