
"""
model_training.py

Reusable machine learning functions for the
Video Game Sales Analysis project.

Models:
- Linear Regression
- Random Forest Regression
- Random Forest Classification

Author: Na Ren
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier
)

from sklearn.model_selection import (
    cross_val_score,
    KFold,
    StratifiedKFold
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)


RANDOM_STATE = 42


# --------------------------------------------------
# 1. Build Preprocessing Pipeline
# --------------------------------------------------

def build_preprocessor(X, scale_numeric=True):
    """
    Build preprocessing pipeline for numerical
    and categorical features.

    Numerical features:
    - Missing value imputation
    - Optional standardization

    Categorical features:
    - Missing value imputation
    - One-hot encoding
    """

    numeric_features = (
        X.select_dtypes(include=["number"]).columns.tolist()
    )

    categorical_features = (
        X.select_dtypes(exclude=["number"]).columns.tolist()
    )

    if scale_numeric:
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
    else:
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ])

    return preprocessor


# --------------------------------------------------
# 2. Train Linear Regression
# --------------------------------------------------

def train_linear_regression(X_train, y_train):
    """
    Train a Linear Regression model.

    Returns
    -------
    Pipeline
        Fitted Linear Regression pipeline.
    """

    preprocessor = build_preprocessor(
        X_train,
        scale_numeric=True
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ])

    model.fit(X_train, y_train)

    print("Linear Regression training completed.")

    return model


# --------------------------------------------------
# 3. Train Random Forest Regression
# --------------------------------------------------

def train_random_forest_regression(
    X_train,
    y_train,
    n_estimators=200,
    min_samples_leaf=2
):
    """
    Train a Random Forest Regression model.
    """

    preprocessor = build_preprocessor(
        X_train,
        scale_numeric=False
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    print("Random Forest Regression training completed.")

    return model


# --------------------------------------------------
# 4. Evaluate Regression Model
# --------------------------------------------------

def evaluate_regression(model, X_test, y_test):
    """
    Evaluate a regression model using:
    MAE, RMSE, and R-squared.
    """

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    results = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

    print("\nRegression Model Evaluation")
    print("-" * 35)

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    return results, predictions


# --------------------------------------------------
# 5. Cross-Validation for Regression
# --------------------------------------------------

def regression_cross_validation(
    model,
    X_train,
    y_train,
    cv_folds=5
):
    """
    Evaluate regression model using K-Fold
    cross-validation.

    Returns mean and standard deviation of MAE.
    """

    cv = KFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=-1
    )

    mae_scores = -scores

    print("\nRegression Cross-Validation")
    print("-" * 35)

    print(f"Mean MAE: {mae_scores.mean():.4f}")
    print(f"Std MAE:  {mae_scores.std():.4f}")

    return mae_scores


# --------------------------------------------------
# 6. Train Random Forest Classifier
# --------------------------------------------------

def train_random_forest_classifier(
    X_train,
    y_train,
    n_estimators=200,
    min_samples_leaf=2
):
    """
    Train a Random Forest Classification model.
    """

    preprocessor = build_preprocessor(
        X_train,
        scale_numeric=False
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    print("Random Forest Classification training completed.")

    return model


# --------------------------------------------------
# 7. Evaluate Classification Model
# --------------------------------------------------

def evaluate_classification(
    model,
    X_test,
    y_test
):
    """
    Evaluate a classification model using:
    Accuracy, Precision, Recall, and F1-score.
    """

    predictions = model.predict(X_test)

    results = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_test, predictions, zero_division=0
        )
    }

    print("\nClassification Model Evaluation")
    print("-" * 35)

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    return results, predictions


# --------------------------------------------------
# 8. Cross-Validation for Classification
# --------------------------------------------------

def classification_cross_validation(
    model,
    X_train,
    y_train,
    cv_folds=5
):
    """
    Evaluate classification model using
    Stratified K-Fold cross-validation.
    """

    cv = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
        n_jobs=-1
    )

    print("\nClassification Cross-Validation")
    print("-" * 35)

    print(f"Mean F1-score: {scores.mean():.4f}")
    print(f"Std F1-score:  {scores.std():.4f}")

    return scores


# --------------------------------------------------
# 9. Plot Actual vs Predicted Values
# --------------------------------------------------

def plot_regression_predictions(
    y_test,
    predictions,
    model_name="Regression Model"
):
    """
    Visualize actual and predicted sales.
    """

    plt.figure(figsize=(8, 6))

    sns.scatterplot(
        x=y_test,
        y=predictions,
        alpha=0.5
    )

    max_value = max(
        float(np.max(y_test)),
        float(np.max(predictions))
    )

    plt.plot(
        [0, max_value],
        [0, max_value],
        linestyle="--"
    )

    plt.title(f"{model_name}: Actual vs Predicted")
    plt.xlabel("Actual Global Sales")
    plt.ylabel("Predicted Global Sales")

    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# 10. Plot Confusion Matrix
# --------------------------------------------------

def plot_confusion_matrix(
    y_test,
    predictions,
    model_name="Classification Model"
):
    """
    Display confusion matrix for classification.
    """

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        cmap="Blues"
    )

    plt.title(f"{model_name}: Confusion Matrix")
    plt.tight_layout()
    plt.show()


# --------------------------------------------------
# 11. Plot Feature Importance
# --------------------------------------------------

def plot_feature_importance(
    model,
    top_n=15
):
    """
    Visualize feature importance from a fitted
    Random Forest model pipeline.
    """

    preprocessor = model.named_steps["preprocessor"]
    forest = model.named_steps["model"]

    if not hasattr(forest, "feature_importances_"):
        raise ValueError(
            "The supplied model does not support feature importance."
        )

    feature_names = preprocessor.get_feature_names_out()

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": forest.feature_importances_
    })

    importance_df = (
        importance_df
        .sort_values("Importance", ascending=False)
        .head(top_n)
    )

    display(importance_df)

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature"
    )

    plt.title("Random Forest Feature Importance")
    plt.tight_layout()
    plt.show()

    return importance_df

