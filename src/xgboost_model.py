import os
import sys
from sklearn.model_selection import train_test_split, KFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from data_visualization import yyhat_plot
from submission_generation import generate_missing_data_submission
from utils.model_stats import cmse, cross_val_cmse, cross_val_rmse, rmse
from xgboost import XGBRegressor
from itertools import product
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_preprocessing import create_base_x_y

X, y, c = create_base_x_y()

valid_indices = ~y.isna()
X = X[valid_indices]
y = y[valid_indices]
c = c[valid_indices]


def xgboost_model_optimal():
    """
    Best XGBoost model given the hyperparameter combination tested in the function below.
    """
    X_imputed = SimpleImputer(strategy="constant", fill_value=0).fit_transform(X)
    
    X_train, X_test, y_train, y_test, c_train, c_test = train_test_split(
        X_imputed, y, c, test_size=0.2, random_state=42
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", XGBRegressor(
            learning_rate=0.01,
            n_estimators=300,
            max_depth=3,
            min_child_weight=5,
            subsample=1.0,
            colsample_bytree=1.0,
            verbosity=0,
            objective='reg:squarederror',
            random_state=42
        ))
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Stats
    rmse(y_test, y_pred, "Test")
    cross_val_rmse(model, X_train, y_train)
    cmse(y_test, y_pred, c_test)
    cross_val_cmse(model, X_train, y_train, c_train, splits=10)

    yyhat_plot(y_test, y_pred)

    generate_missing_data_submission(model, "handle-missing-submission-xgboost")


def optimize_xgboost_params():
    """
    Test multiple XGBoost hyperparameter combinations based on cross-validation cMSE.
    CAUTION: Computationally heavy...
    """
    # Hyperparameter ranges
    learning_rates = [0.01, 0.05, 0.1]
    n_estimators = [100, 300, 500]
    max_depths = [3, 5, 7]
    min_child_weights = [1, 3, 5]
    subsamples = [0.6, 0.8, 1.0]
    colsample_bytrees = [0.6, 0.8, 1.0]

    best_params = None
    best_cmse_score = float('inf')
    best_model = None

    # Prepare data
    X_imputed = SimpleImputer(strategy="constant", fill_value=0).fit_transform(X)
    
    for lr, n_est, max_d, min_cw, sub, col in product(
        learning_rates, n_estimators, max_depths, min_child_weights, subsamples, colsample_bytrees
    ):
        
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("model", XGBRegressor(
                learning_rate=lr,
                n_estimators=n_est,
                max_depth=max_d,
                min_child_weight=min_cw,
                subsample=sub,
                colsample_bytree=col,
                verbosity=0,
                objective='reg:squarederror',
                random_state=42
            ))
        ])

        current_cmse = cross_val_cmse(model, X_imputed, y, c, splits=10)

        if current_cmse < best_cmse_score:
            best_cmse_score = current_cmse
            best_params = {
                "learning_rate": lr,
                "n_estimators": n_est,
                "max_depth": max_d,
                "min_child_weight": min_cw,
                "subsample": sub,
                "colsample_bytree": col
            }
            best_model = model

        print(f"Tested params: {lr=}, {n_est=}, {max_d=}, {min_cw=}, {sub=}, {col=}, Cross-Validation cMSE={current_cmse:.4f}")

    print("\nBest Parameters:")
    print(best_params)
    print(f"Best Cross-Validation cMSE: {best_cmse_score:.4f}")

    y_pred = best_model.predict(X_imputed)
    yyhat_plot(y, y_pred)
    generate_missing_data_submission(best_model, "optimized-xgboost-submission")

    return best_model, best_params


# optimized_model, optimal_params = optimize_xgboost_params()
xgboost_model_optimal()
