from itertools import product
from catboost import CatBoostRegressor
import numpy as np
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from lightgbm import LGBMRegressor
from bayes_opt import BayesianOptimization
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from utils.data_preprocessing import create_x_y_c
from utils.data_visualization import yyhat_plot
from utils.model_stats import cross_val_cmse, metrics_table
from collections import Counter

from utils.submission_generation import generate_submission


def xgboost_hyperparameter_search(runs=30):
    """
    Test multiple XGBoost hyperparameter combinations based on cross-validation cMSE.
    CAUTION: Computationally heavy...
    """
    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing_label=True)

    param_grid = {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.1, 0.2],
        "max_depth": [3, 6, 10],
        "min_child_weight": [1, 5, 10],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0]
    }

    # All combinations of hyperparameters
    param_combinations = list(product(
        param_grid["n_estimators"],
        param_grid["learning_rate"],
        param_grid["max_depth"],
        param_grid["min_child_weight"],
        param_grid["subsample"],
        param_grid["colsample_bytree"]
    ))

    overall_best_score = float("inf")
    best_param_count = Counter()

    # Runs of hyperparameter search
    for run in range(runs):
        print(f"Run {run + 1}/{runs}")
        best_score = float("inf")
        best_params = {}

        # All parameter combinations
        for (n_estimators, learning_rate, max_depth, min_child_weight, subsample, colsample_bytree) in param_combinations:
            imp = SimpleImputer(strategy="mean")
            scaler = StandardScaler()
            regressor = XGBRegressor(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                random_state=42
            )
            model = make_pipeline(imp, scaler, regressor)

            cmse = cross_val_cmse(model, X_train.to_numpy(), y_train.to_numpy(), c_train.to_numpy(), verbose=False)

            if cmse < best_score:
                best_score = cmse
                best_params = {
                    "n_estimators": n_estimators,
                    "learning_rate": learning_rate,
                    "max_depth": max_depth,
                    "min_child_weight": min_child_weight,
                    "subsample": subsample,
                    "colsample_bytree": colsample_bytree
                }

        best_param_count[frozenset(best_params.items())] += 1
        if best_score < overall_best_score:
            overall_best_score = best_score

    most_common_params = best_param_count.most_common(1)[0]
    final_best_params = dict(most_common_params[0])

    print("Final Best Parameters (Most Frequent):", final_best_params)
    print("Frequency of Final Best Parameters:", most_common_params[1])
    print("Best Cross-Validation CMSE Across All Runs:", overall_best_score)


def random_forest_hyperparameter_search(runs=30):
    """
    Test multiple RandomForrestRegressor hyperparameter combinations based on cross-validation cMSE.
    CAUTION: VERY computationally heavy...
    """
    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing_label=True)

    param_grid = {
        "n_estimators": [50, 100, 200, 300],
        "max_depth": [3, 5, 7, 10],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None],
    }

    # All possible combinations of parameters
    param_combinations = list(product(
        param_grid["n_estimators"],
        param_grid["max_depth"],
        param_grid["min_samples_split"],
        param_grid["min_samples_leaf"],
        param_grid["max_features"]
    ))

    overall_best_score = float("inf")
    best_param_count = Counter()

    for run in range(runs):
        print(f"Run {run + 1}/{runs}")
        best_score = float("inf")
        best_params = {}

        # All parameter combinations
        for (n_estimators, max_depth, min_samples_split, min_samples_leaf, max_features) in param_combinations:

            imp = SimpleImputer(strategy="mean")
            scaler = StandardScaler()
            regressor = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                max_features=max_features,
                random_state=42,
            )
            model = make_pipeline(imp, scaler, regressor)

            cmse = cross_val_cmse(model, X_train.to_numpy(), y_train.to_numpy(), c_train.to_numpy(), verbose=False)

            if cmse < best_score:
                best_score = cmse
                best_params = {
                    "n_estimators": n_estimators,
                    "max_depth": max_depth,
                    "min_samples_split": min_samples_split,
                    "min_samples_leaf": min_samples_leaf,
                    "max_features": max_features,
                }

        best_param_count[frozenset(best_params.items())] += 1
        if best_score < overall_best_score:
            overall_best_score = best_score

    most_common_params = best_param_count.most_common(1)[0]
    final_best_params = dict(most_common_params[0])

    print("Final Best Parameters (Most Frequent):", final_best_params)
    print("Frequency of Final Best Parameters:", most_common_params[1])
    print("Best Cross-Validation CMSE Across All Runs:", overall_best_score)


def ensemble_model(X_train, y_train):
    imp = SimpleImputer(strategy="mean")
    scaler = StandardScaler()

    # Best XGBoost
    xgb_reg = XGBRegressor(
        n_estimators=200,
        learning_rate=0.01,
        max_depth=3,
        min_child_weight=1,
        subsample=1.0,
        colsample_bytree=1.0,
        random_state=42
    )
    
    # Best RandomForestRegressor
    forrest_reg = RandomForestRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=1,
        random_state=42
    )
    
    estimators = [
        ('xgb', xgb_reg),
        ('random_forest', forrest_reg),
    ]
    
    ensemble = StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=0.1)
    )
    
    model = make_pipeline(imp, scaler, ensemble)
    model.fit(X_train, y_train)
    return model


def ensemble():
    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing_label=True)
    X_test, y_test, _ = create_x_y_c("val_split.csv", filter_missing_label=False)

    model = ensemble_model(X_train, y_train)
    y_pred = model.predict(X_test)

    result = metrics_table("ensemble", model, X_train.to_numpy(), y_train.to_numpy(), c_train.to_numpy())
    print(result)

    yyhat_plot(y_test, y_pred)
    generate_submission(model, "optional-submission-3")


def xgboost():
    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing_label=True)
    X_test, y_test, _ = create_x_y_c("val_split.csv", filter_missing_label=False)

    imp = SimpleImputer(strategy="mean")
    scaler = StandardScaler()
    regressor = XGBRegressor(
        n_estimators=200,
        learning_rate=0.01,
        max_depth=3,
        min_child_weight=1,
        subsample=1.0,
        colsample_bytree=1.0,
        random_state=42
    )

    model = make_pipeline(imp, scaler, regressor)

    result = metrics_table("xgboost", model, X_train.to_numpy(), y_train.to_numpy(), c_train.to_numpy())
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    yyhat_plot(y_test, y_pred)
    print(result)
    generate_submission(model, "optional-submission-3")


# xgboost()

# xgboost_hyperparameter_search()
# random_forest_hyperparameter_search()

ensemble()
