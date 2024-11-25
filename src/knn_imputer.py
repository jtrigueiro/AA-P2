from matplotlib import pyplot as plt
import numpy as np
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from data_preprocessing import create_base_x_y


def cmse(y, y_hat, c):
    """
    Compute censored mean squared error (cMSE).
    
    Parameters:
    - y: True target values.
    - y_hat: Predicted target values.
    - c: Censorship indicator array (1 if censored, 0 otherwise).
    """
    err = y - y_hat
    censored_err = (1 - c) * (err**2) + c * (np.maximum(0, err)**2)
    return np.mean(censored_err)


def test_knn_imputation(X, y, c, k_values, degree=1):
    """
    Test KNN imputation for a range of k values and evaluate the performance.

    Parameters:
    - X: Features DataFrame with missing values.
    - y: Target Series.
    - c: Censorship indicator Series.
    - k_values: List of k values for KNNImputer.
    - degree: Degree of polynomial features to use in the pipeline.
    """
    results = []
    best_k = None
    best_cmse = float("inf")  # For selecting best k based on validation cMSE

    for k in k_values:
        print(f"Testing KNN Imputation with k={k}")
        knn_imputer = KNNImputer(n_neighbors=k)

        # Impute missing values
        X_imputed = knn_imputer.fit_transform(X)

        # Split data
        X_train, X_val, y_train, y_val, c_train, c_val = train_test_split(
            X_imputed, y, c, test_size=0.2, random_state=42
        )

        # Create pipeline
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=degree)),
            ("model", LinearRegression())
        ])

        # Train pipeline
        pipeline.fit(X_train, y_train)

        # Predict on validation set
        y_val_pred = pipeline.predict(X_val)
        val_cmse = cmse(y_val, y_val_pred, c_val)

        # Store results
        results.append((k, val_cmse))

        # Update best k based on validation cMSE
        if val_cmse < best_cmse:
            best_cmse = val_cmse
            best_k = k

        # Log metrics
        print(f"k={k}: Validation cMSE: {val_cmse:.4f}")
        print("-" * 30)

    # Extract results for plotting
    k_values, val_cmses = zip(*results)

    # Plot validation cMSE vs k
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, val_cmses, label="Validation cMSE", marker="o")
    plt.xlabel("k (Number of Neighbors)")
    plt.ylabel("Validation cMSE")
    plt.title("KNN Imputation: Validation cMSE vs k")
    plt.legend()
    plt.grid()
    plt.show()

    print(f"Best k based on validation cMSE: {best_k}, Best Validation cMSE: {best_cmse:.4f}")
    return best_k, best_cmse


# Load data
X, y, c = create_base_x_y()

# Filter out invalid indices
valid_indices = ~y.isna()
X = X[valid_indices]
y = y[valid_indices]
c = c[valid_indices]

# Test KNN imputation for a range of k values
k_values = range(5, 50)
best_k, best_cmse = test_knn_imputation(X, y, c, k_values, degree=1)

# Present final result
print(f"The optimal k is {best_k} with a validation cMSE of {best_cmse:.4f}")
