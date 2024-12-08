from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from utils.submission_generation import generate_submission
from utils.model_stats import cross_val_cmse

from utils.data_preprocessing import create_x_y_c


def knn_model(X, y, c, n_neighbors, should_generate_submission=False):

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", KNeighborsRegressor(n_neighbors=n_neighbors)),
        ]
    )

    # Cross-validation
    score = cross_val_cmse(model, X.to_numpy(), y.to_numpy(), c.to_numpy(), splits=10, verbose=False)

    # Generate submission
    if should_generate_submission:
        model.fit(X, y)
        generate_submission(model, "Nonlinear-submission-11", filter_missing=True)

    return score


def find_best_params_knn():
    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing=True)
    n_neighbors = [x for x in range(1, 31)]

    scores = {}
    for n in n_neighbors:
        score = knn_model(X_train, y_train, c_train, n)
        scores[n] = score
        print(f"{n}: {score}")

    keys = list(scores.keys())
    values = list(scores.values())

    # Plot
    plt.figure(figsize=(8, 6))
    plt.plot(keys, values, marker="o", linestyle="-", color="b", label="Data")
    plt.title("Best n_neighbour")
    plt.xlabel("n_neighbours")
    plt.ylabel("Cross-Val cMSE Score")
    plt.legend()
    plt.grid(True)
    plt.show()

    return scores


def poly_model(X, y, c, degree, should_generate_submission=False):

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("poly_features", PolynomialFeatures(degree=degree)),  # Adds polynomial features up to degree 2
            ("linear_regression", LinearRegression()),  # Linear regression model
        ]
    )

    # Cross-validation
    score = cross_val_cmse(model, X.to_numpy(), y.to_numpy(), c.to_numpy(), splits=10, verbose=False)

    # Generate submission
    if should_generate_submission:
        model.fit(X, y)
        generate_submission(model, "Nonlinear-submission-11", filter_missing=True)

    return score


def find_best_params_poly():
    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing=True)
    degrees = [x for x in range(1, 10)]

    scores = {}
    for d in degrees:
        score = poly_model(X_train, y_train, c_train, d)
        scores[d] = score
        print(f"{d}: {score}")

    keys = list(scores.keys())
    values = list(scores.values())

    # Plot
    plt.figure(figsize=(8, 6))
    plt.plot(keys, values, marker="o", linestyle="-", color="b", label="Data")
    plt.title("Best degree")
    plt.xlabel("degrees")
    plt.ylabel("Cross-Val cMSE Score")
    plt.legend()
    plt.grid(True)
    plt.show()

    return scores


def model_evaluation_results():
    iterations = 10
    results = pd.DataFrame(columns=["Model", "Max Error", "Min Error", "Mean Error", "Std.Dev Error"])

    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing=True)
    scores_knn = [knn_model(X_train, y_train, c_train, 18) for _ in range(iterations)]  # Best 'k' from experience
    scores_poly = [
        poly_model(X_train, y_train, c_train, 1) for _ in range(iterations)
    ]  # Best 'degree' from experience

    results.loc[0] = ["kNN", np.max(scores_knn), np.min(scores_knn), np.mean(scores_knn), np.std(scores_knn)]
    results.loc[1] = ["poly", np.max(scores_poly), np.min(scores_poly), np.mean(scores_poly), np.std(scores_poly)]

    print("Model Evaluation Results")
    print(results)


# find_best_params_knn()

# X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing=True)
# score = knn_model(X_train, y_train, c_train, 18, should_generate_submission=True)
# print(score)

# find_best_params_poly()

# X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing=True)
# score = poly_model(X_train, y_train, c_train, 1, should_generate_submission=True)
# print(score)

model_evaluation_results()
