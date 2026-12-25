
"""
eda.py

Reusable Exploratory Data Analysis (EDA) functions
for the Video Game Sales Analysis project.

Author: Na Ren
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Set visualization style
sns.set_theme(style="whitegrid", palette="Set2")


def dataset_overview(df):
    """
    Display basic information about the dataset.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataset.
    """
    print("Dataset Overview")
    print("-" * 40)

    print(f"Number of rows: {df.shape[0]:,}")
    print(f"Number of columns: {df.shape[1]}")

    print("\nColumn Information:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    print("\nStatistical Summary:")
    display(df.describe(include="all"))


def missing_values_analysis(df):
    """
    Analyze and visualize missing values.
    """
    missing = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (
            df.isnull().mean() * 100
        ).round(2)
    })

    missing = missing[
        missing["Missing Count"] > 0
    ].sort_values(
        "Missing Percentage",
        ascending=False
    )

    if missing.empty:
        print("No missing values found.")
        return missing

    print("Missing Values Summary:")
    display(missing)

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=missing.reset_index(),
        x="Missing Percentage",
        y="index"
    )

    plt.title("Missing Values by Column")
    plt.xlabel("Missing Values (%)")
    plt.ylabel("Column")

    plt.tight_layout()
    plt.show()

    return missing


def numerical_distribution(df, column):
    """
    Visualize the distribution of a numerical variable.

    Parameters
    ----------
    df : pandas.DataFrame
    column : str
        Numerical column name.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found.")

    data = df[column].dropna()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(
        data=data,
        bins=40,
        kde=True,
        ax=axes[0]
    )

    axes[0].set_title(f"Distribution of {column}")

    sns.boxplot(
        x=data,
        ax=axes[1]
    )

    axes[1].set_title(f"Boxplot of {column}")

    plt.tight_layout()
    plt.show()

    print(f"Mean: {data.mean():.2f}")
    print(f"Median: {data.median():.2f}")
    print(f"Standard Deviation: {data.std():.2f}")
    print(f"Skewness: {data.skew():.2f}")


def sales_by_category(
    df,
    category_column,
    sales_column="global_sales",
    top_n=None
):
    """
    Calculate and visualize total sales by category.

    Examples:
        Sales by genre
        Sales by platform
        Sales by publisher
    """
    required_columns = [
        category_column,
        sales_column
    ]

    if not all(col in df.columns for col in required_columns):
        raise ValueError("Required columns are missing.")

    summary = (
        df.groupby(category_column)[sales_column]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )

    if top_n is not None:
        summary = summary.head(top_n)

    display(summary)

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=summary,
        x=sales_column,
        y=category_column
    )

    plt.title(f"Global Sales by {category_column.title()}")
    plt.xlabel("Sales (Millions of Units)")
    plt.ylabel(category_column.title())

    plt.tight_layout()
    plt.show()

    return summary


def yearly_sales_trend(
    df,
    year_column="year",
    sales_column="global_sales"
):
    """
    Visualize annual global video game sales.
    """
    required_columns = [year_column, sales_column]

    if not all(col in df.columns for col in required_columns):
        raise ValueError("Required columns are missing.")

    yearly_sales = (
        df.dropna(subset=[year_column])
        .groupby(year_column)[sales_column]
        .sum()
        .reset_index()
        .sort_values(year_column)
    )

    plt.figure(figsize=(12, 6))

    sns.lineplot(
        data=yearly_sales,
        x=year_column,
        y=sales_column,
        marker="o"
    )

    plt.title("Global Video Game Sales by Year")
    plt.xlabel("Release Year")
    plt.ylabel("Global Sales (Millions of Units)")

    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    return yearly_sales


def correlation_analysis(df, columns=None):
    """
    Calculate and visualize correlations between
    numerical sales variables.
    """
    if columns is None:
        columns = [
            "na_sales",
            "eu_sales",
            "jp_sales",
            "other_sales",
            "global_sales"
        ]

    available_columns = [
        col for col in columns
        if col in df.columns
    ]

    if len(available_columns) < 2:
        raise ValueError(
            "At least two numerical columns are required."
        )

    correlation = df[available_columns].corr()

    display(correlation)

    plt.figure(figsize=(9, 6))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        center=0
    )

    plt.title("Correlation Matrix")

    plt.tight_layout()
    plt.show()

    return correlation


def top_selling_games(
    df,
    top_n=10,
    sales_column="global_sales"
):
    """
    Display the top-selling video games.
    """
    if "name" not in df.columns:
        raise ValueError("Column 'name' not found.")

    if sales_column not in df.columns:
        raise ValueError(f"Column '{sales_column}' not found.")

    columns = [
        col for col in [
            "name",
            "platform",
            "year",
            "genre",
            sales_column
        ]
        if col in df.columns
    ]

    result = (
        df.sort_values(
            sales_column,
            ascending=False
        )[columns]
        .head(top_n)
    )

    display(result)

    return result

