import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold, cross_val_score, train_test_split
import numpy as np
from data_preprocessing import create_uncensored_x_y
from submission_generation import generate_submission

X, y = create_uncensored_x_y()

def train_polynomial_regression(X_train, y_train, X_val, y_val):
    degrees = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # Degrees
    rmse_values = []

    best_degree = None
    best_score = float('inf')

    for degree in degrees:
        pipeline = Pipeline([
            ('poly_features', PolynomialFeatures(degree=degree)),
            ('linear_regression', LinearRegression())
        ])

        pipeline.fit(X_train, y_train)
        y_val_pred = pipeline.predict(X_val)
        val_rmse = np.sqrt(np.mean((y_val - y_val_pred) ** 2))  # RMSE on validation set
        rmse_values.append(val_rmse)

        print(f"Degree: {degree}, Validation RMSE: {val_rmse}")

        if val_rmse < best_score:
            best_score = val_rmse
            best_degree = degree

    print(f"Best degree: {best_degree}, Best Validation RMSE: {best_score}")

    # Plot RMSE evolution
    plt.figure(figsize=(10, 5))
    plt.plot(degrees, rmse_values, marker='o', label="Polynomial Regression RMSE")
    plt.xlabel("Degree of Polynomial")
    plt.ylabel("Validation RMSE")
    plt.title("RMSE vs Polynomial Degree")
    plt.legend()
    plt.show()

    # Train final model with best degree on the full training set
    best_pipeline = Pipeline([
        ('poly_features', PolynomialFeatures(degree=best_degree)),
        ('linear_regression', LinearRegression())
    ])
    best_pipeline.fit(X_train, y_train)
    return best_pipeline


def train_knn(X_train, y_train, X_val, y_val):
    k_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]  # Values of k
    rmse_values = []

    best_k = None
    best_score = float('inf')

    for k in k_values:
        pipeline = Pipeline([
            ('knn', KNeighborsRegressor(n_neighbors=k))
        ])

        pipeline.fit(X_train, y_train)
        y_val_pred = pipeline.predict(X_val)
        val_rmse = np.sqrt(np.mean((y_val - y_val_pred) ** 2))  # RMSE on validation set
        rmse_values.append(val_rmse)

        print(f"k: {k}, Validation RMSE: {val_rmse}")

        if val_rmse < best_score:
            best_score = val_rmse
            best_k = k

    print(f"Best k: {best_k}, Best Validation RMSE: {best_score}")

    # Plot RMSE evolution
    plt.figure(figsize=(10, 5))
    plt.plot(k_values, rmse_values, marker='o', label="k-NN RMSE")
    plt.xlabel("Number of Neighbors (k)")
    plt.ylabel("Validation RMSE")
    plt.title("RMSE vs k in k-NN")
    plt.legend()
    plt.show()

    # Train final model with best k on the full training set
    best_pipeline = Pipeline([
        ('knn', KNeighborsRegressor(n_neighbors=best_k))
    ])
    best_pipeline.fit(X_train, y_train)
    return best_pipeline


def evaluate_model(model_name, pipeline, X, y):
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = -cross_val_score(pipeline, X, y, cv=kfold, scoring='neg_root_mean_squared_error')

    return {
        "Model": model_name,
        "Max Error": np.max(scores),
        "Min Error": np.min(scores),
        "Mean Error": np.mean(scores),
        "Std Dev Error": np.std(scores)
    }


def get_best_polynomial_non_polynomial_model():
    # Train-Test-Validation Split (80% train+val, 20% test)
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Further split training+validation into 60% train and 20% validation
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42)

    # Baseline Model (Linear Regression)
    baseline_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('linear_regression', LinearRegression())
    ])
    baseline_pipeline.fit(X_train, y_train)

    # Polynomial Regression
    print("Training Polynomial Regression...")
    polynomial_model = train_polynomial_regression(X_train, y_train, X_val, y_val)

    # k-Nearest Neighbors
    print("\nTraining k-Nearest Neighbors...")
    knn_model = train_knn(X_train, y_train, X_val, y_val)

    # Evaluate Models
    results = []
    results.append(evaluate_model("Baseline (Linear Regression)", baseline_pipeline, X_test, y_test))
    results.append(evaluate_model(f"Polynomial Regression", polynomial_model, X_test, y_test))
    results.append(evaluate_model(f"k-NN", knn_model, X_test, y_test))
    
    # Convert to DataFrame for a cleaner display
    results_df = pd.DataFrame(results)
    
    # Display Results
    print("\nModel Evaluation Results:")
    print(results_df)

    # Generate final submission (here we're using the k-NN model)
    generate_submission(knn_model, "Nonlinear-submission-02")


if __name__ == "__main__":
    get_best_polynomial_non_polynomial_model()
