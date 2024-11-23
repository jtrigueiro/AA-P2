import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

from data_preprocessing import create_base_x_y


def cmse(y, y_hat, c):
    err = y - y_hat
    censored_err = (1 - c) * (err**2) + c * (np.maximum(0, err)**2)
    return np.mean(censored_err)


def impute_and_evaluate(X, y, c, imputer, strategy_name, degree=1):
    """
    Impute missing values and evaluate performance using cMSE, Test RMSE, and CV RMSE.

    Parameters:
    - X: Feature DataFrame with missing values.
    - y: Target Series.
    - c: Censored Series.
    - imputer: Imputation method.
    - strategy_name: Name of the imputation strategy.
    - degree: Polynomial degree for features.

    Returns:
    - A dictionary with evaluation metrics (Test RMSE, CV RMSE, cMSE).
    """
    X_imputed = imputer.fit_transform(X)

    X_train, X_test, y_train, y_test, c_train, c_test = train_test_split(
        X_imputed, y, c, test_size=0.2, random_state=42
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=degree)),
        ("model", LinearRegression())
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    val_rmse = np.sqrt(-cross_val_score(
        pipeline, X_train, y_train, scoring="neg_mean_squared_error", cv=5
    ).mean())

    c_mse = cmse(y_test, y_pred, c_test)

    print(f"Strategy: {strategy_name}")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Validation RMSE: {val_rmse:.4f}")
    print(f"cMSE: {c_mse:.4f}")
    print("-" * 30)

    plt.scatter(y_test, y_pred, alpha=0.7)
    plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color="red")
    plt.xlabel("Actual Target")
    plt.ylabel("Predicted Target")
    plt.title(f"Actual vs Predicted ({strategy_name})")
    plt.show()

    return {
        "Strategy": strategy_name,
        "Test RMSE": test_rmse,
        "Validation RMSE": val_rmse,
        "cMSE": c_mse
    }


X, y, c = create_base_x_y()

valid_indices = ~y.isna()
X = X[valid_indices]
y = y[valid_indices]
c = c[valid_indices]

strategies = {
    "Mean Imputation": SimpleImputer(strategy="mean"),
    "Constant Imputation (0)": SimpleImputer(strategy="constant", fill_value=0),
    "KNN Imputation (k=25)": KNNImputer(n_neighbors=25),
    "Iterative Imputation": IterativeImputer()
}

results = []
for strategy_name, imputer in strategies.items():
    result = impute_and_evaluate(X, y, c, imputer, strategy_name, degree=1)
    results.append(result)

results_df = pd.DataFrame(results)
print("Summary Table:")
print(results_df)
