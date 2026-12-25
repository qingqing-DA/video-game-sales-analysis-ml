
"""
statistical_analysis.py

Reusable statistical analysis functions for the
Video Game Sales Analysis project.

Methods:
- Descriptive Statistics
- Correlation Analysis
- Pearson Correlation Test
- One-Way ANOVA
- Levene's Test
- Paired T-Test
- Confidence Interval

Author: Na Ren
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats


# --------------------------------------------------
# 1. Descriptive Statistics
# --------------------------------------------------

def descriptive_statistics(df, columns=None):
    """
    Calculate descriptive statistics for numerical columns.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataset.
    columns : list, optional
        Numerical columns to analyze.

    Returns
    -------
    pandas.DataFrame
        Descriptive statistics including mean, median,
        standard deviation, variance, skewness, and kurtosis.
    """

    if columns is None:
        columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

    available_columns = [
        col for col in columns if col in df.columns
    ]

    if not available_columns:
        raise ValueError("No valid numerical columns found.")

    data = df[available_columns]

    results = data.describe().T

    results["median"] = data.median()
    results["variance"] = data.var()
    results["skewness"] = data.skew()
    results["kurtosis"] = data.kurtosis()

    print("Descriptive Statistics")
    print("-" * 40)

    display(results)

    return results


# --------------------------------------------------
# 2. Correlation Analysis
# --------------------------------------------------

def correlation_analysis(df, columns=None, method="pearson"):
    """
    Calculate and visualize correlation coefficients.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataset.
    columns : list, optional
        Columns for correlation analysis.
    method : str
        pearson, spearman, or kendall.

    Returns
    -------
    pandas.DataFrame
        Correlation matrix.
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
        col for col in columns if col in df.columns
    ]

    if len(available_columns) < 2:
        raise ValueError(
            "At least two numerical columns are required."
        )

    correlation = df[available_columns].corr(
        method=method
    )

    print(f"{method.title()} Correlation Matrix")
    display(correlation)

    plt.figure(figsize=(9, 6))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        center=0,
        fmt=".2f"
    )

    plt.title(f"{method.title()} Correlation Matrix")
    plt.tight_layout()
    plt.show()

    return correlation


# --------------------------------------------------
# 3. Pearson Correlation Hypothesis Test
# --------------------------------------------------

def pearson_correlation_test(df, column_x, column_y):
    """
    Test the Pearson correlation between two variables.

    H0: Population correlation is zero.
    H1: Population correlation is not zero.
    """

    if column_x not in df.columns or column_y not in df.columns:
        raise ValueError("One or both columns were not found.")

    paired_data = df[[column_x, column_y]].dropna()

    if len(paired_data) < 3:
        raise ValueError(
            "At least three complete observations are required."
        )

    r, p_value = stats.pearsonr(
        paired_data[column_x],
        paired_data[column_y]
    )

    print("Pearson Correlation Test")
    print("-" * 40)
    print(f"Variables: {column_x} and {column_y}")
    print(f"Sample size: {len(paired_data)}")
    print(f"Correlation coefficient: {r:.4f}")
    print(f"P-value: {p_value:.6g}")

    if p_value < 0.05:
        print("Reject H0: statistically significant correlation.")
    else:
        print("Fail to reject H0: insufficient evidence of correlation.")

    return {
        "correlation": r,
        "p_value": p_value,
        "sample_size": len(paired_data)
    }


# --------------------------------------------------
# 4. One-Way ANOVA
# --------------------------------------------------

def one_way_anova(
    df,
    group_column,
    value_column
):
    """
    Perform one-way ANOVA to compare means across groups.

    H0: All group population means are equal.
    H1: At least one group mean is different.
    """

    if group_column not in df.columns or value_column not in df.columns:
        raise ValueError("Required columns were not found.")

    data = df[[group_column, value_column]].dropna()

    groups = [
        group[value_column].to_numpy()
        for _, group in data.groupby(group_column)
        if len(group) >= 2
    ]

    if len(groups) < 2:
        raise ValueError(
            "At least two groups with two observations each are required."
        )

    f_stat, p_value = stats.f_oneway(*groups)

    print("One-Way ANOVA")
    print("-" * 40)
    print(f"Grouping variable: {group_column}")
    print(f"Response variable: {value_column}")
    print(f"Number of groups: {len(groups)}")
    print(f"F-statistic: {f_stat:.4f}")
    print(f"P-value: {p_value:.6g}")

    if p_value < 0.05:
        print("Reject H0: at least one group mean differs.")
    else:
        print("Fail to reject H0: insufficient evidence of mean differences.")

    return {
        "f_statistic": f_stat,
        "p_value": p_value,
        "number_of_groups": len(groups)
    }


# --------------------------------------------------
# 5. Levene's Test for Equal Variances
# --------------------------------------------------

def levene_test(
    df,
    group_column,
    value_column
):
    """
    Test whether group variances are equal.

    H0: Group variances are equal.
    H1: At least one group variance is different.
    """

    if group_column not in df.columns or value_column not in df.columns:
        raise ValueError("Required columns were not found.")

    data = df[[group_column, value_column]].dropna()

    groups = [
        group[value_column].to_numpy()
        for _, group in data.groupby(group_column)
        if len(group) >= 2
    ]

    if len(groups) < 2:
        raise ValueError("At least two valid groups are required.")

    statistic, p_value = stats.levene(
        *groups,
        center="median"
    )

    print("Levene's Test")
    print("-" * 40)
    print(f"Test statistic: {statistic:.4f}")
    print(f"P-value: {p_value:.6g}")

    if p_value < 0.05:
        print("Evidence suggests unequal group variances.")
    else:
        print("No significant evidence of unequal group variances.")

    return {
        "statistic": statistic,
        "p_value": p_value
    }


# --------------------------------------------------
# 6. Paired T-Test
# --------------------------------------------------

def paired_t_test(
    df,
    column_a,
    column_b
):
    """
    Perform a paired t-test between two related variables.

    H0: Mean paired difference is zero.
    H1: Mean paired difference is not zero.
    """

    if column_a not in df.columns or column_b not in df.columns:
        raise ValueError("Required columns were not found.")

    paired_data = df[[column_a, column_b]].dropna()

    if len(paired_data) < 2:
        raise ValueError(
            "At least two complete pairs are required."
        )

    t_stat, p_value = stats.ttest_rel(
        paired_data[column_a],
        paired_data[column_b]
    )

    differences = (
        paired_data[column_a] - paired_data[column_b]
    )

    print("Paired T-Test")
    print("-" * 40)
    print(f"Variables: {column_a} and {column_b}")
    print(f"Sample size: {len(paired_data)}")
    print(f"Mean difference: {differences.mean():.4f}")
    print(f"T-statistic: {t_stat:.4f}")
    print(f"P-value: {p_value:.6g}")

    if p_value < 0.05:
        print("Reject H0: significant difference in paired means.")
    else:
        print("Fail to reject H0: insufficient evidence of a difference.")

    return {
        "t_statistic": t_stat,
        "p_value": p_value,
        "mean_difference": differences.mean(),
        "sample_size": len(paired_data)
    }


# --------------------------------------------------
# 7. Confidence Interval
# --------------------------------------------------

def confidence_interval(
    df,
    column,
    confidence=0.95
):
    """
    Calculate a confidence interval for the population mean
    using the Student's t distribution.
    """

    if column not in df.columns:
        raise ValueError(f"Column '{column}' was not found.")

    data = df[column].dropna()

    n = len(data)

    if n < 2:
        raise ValueError(
            "At least two observations are required."
        )

    mean = data.mean()
    standard_error = stats.sem(data)

    ci_low, ci_high = stats.t.interval(
        confidence=confidence,
        df=n - 1,
        loc=mean,
        scale=standard_error
    )

    print(f"{confidence:.0%} Confidence Interval")
    print("-" * 40)
    print(f"Variable: {column}")
    print(f"Sample size: {n}")
    print(f"Sample mean: {mean:.4f}")
    print(f"Lower bound: {ci_low:.4f}")
    print(f"Upper bound: {ci_high:.4f}")

    return {
        "mean": mean,
        "lower_bound": ci_low,
        "upper_bound": ci_high,
        "confidence_level": confidence,
        "sample_size": n
    }


# --------------------------------------------------
# 8. Group Statistics
# --------------------------------------------------

def group_statistics(
    df,
    group_column,
    value_column
):
    """
    Calculate descriptive statistics for each group.
    """

    if group_column not in df.columns or value_column not in df.columns:
        raise ValueError("Required columns were not found.")

    summary = (
        df.groupby(group_column)[value_column]
        .agg([
            "count",
            "mean",
            "median",
            "std",
            "min",
            "max",
            "sum"
        ])
        .sort_values("sum", ascending=False)
    )

    print(f"Statistical Summary by {group_column}")
    display(summary)

    return summary

