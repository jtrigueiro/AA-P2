import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

from utils.data_preprocessing import create_base_x_y, create_x_y_c
from utils.data_visualization import yyhat_plot
from utils.model_stats import cmse, cross_val_cmse


def compare_plots():
    strategy = SimpleImputer(strategy="mean")
    models = {
        "knn": Pipeline([("scaler", StandardScaler()), ("model", KNeighborsRegressor(n_neighbors=18))]),
        "poly": Pipeline(
            [
                ("poly_features", PolynomialFeatures(degree=1)),  # Adds polynomial features up to degree 2
                ("linear_regression", LinearRegression()),  # Linear regression model
            ]
        ),
    }

    X_train, y_train, _ = create_x_y_c("train_split.csv", filter_missing_label=True, imputer=strategy)
    X_test, y_test, _ = create_x_y_c("val_split.csv", filter_missing_label=True, imputer=strategy)

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        print(f"Showing: {model_name}")
        yyhat_plot(y_test, y_pred)


def find_best_strat():
    def impute_and_evaluate(model, imputer, strategy_name, model_name):
        X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing_label=True, imputer=imputer)
        return cross_val_cmse(model, X_train, y_train.to_numpy(), c_train.to_numpy(), splits=10, verbose=False)

    strategies = {
        "Mean Imputation": SimpleImputer(strategy="mean"),
        "Constant Imputation (0)": SimpleImputer(strategy="constant", fill_value=0),
        "KNN Imputation (k=10)": KNNImputer(n_neighbors=10),
        "KNN Imputation (k=15)": KNNImputer(n_neighbors=15),
        "KNN Imputation (k=20)": KNNImputer(n_neighbors=20),
        "KNN Imputation (k=25)": KNNImputer(n_neighbors=25),
        "Iterative Imputation": IterativeImputer(),
    }

    models = {
        "knn": Pipeline([("scaler", StandardScaler()), ("model", KNeighborsRegressor(n_neighbors=18))]),
        "poly": Pipeline(
            [
                ("poly_features", PolynomialFeatures(degree=1)),  # Adds polynomial features up to degree 2
                ("linear_regression", LinearRegression()),  # Linear regression model
            ]
        ),
    }

    results = pd.DataFrame(columns=["Model", "Imputer", "Max Error", "Min Error", "Mean Error", "Std.Dev Error"])
    i = 0
    for model_name, model in models.items():
        for strategy_name, imputer in strategies.items():
            score = [impute_and_evaluate(model, imputer, strategy_name, model_name) for _ in range(10)]
            results.loc[i] = [model_name, strategy_name, np.max(score), np.min(score), np.mean(score), np.std(score)]
            i += 1

    print("Summary Table:")
    print(results)


# find_best_strat()
compare_plots()
