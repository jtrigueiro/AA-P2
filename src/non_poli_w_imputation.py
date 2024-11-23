import os
import sys
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from data_visualization import yyhat_plot
from submission_generation import generate_submission
from utils.model_stats import cross_val_rmse, modded_cmse, rmse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_preprocessing import create_base_x_y, split_data

X, y, c = create_base_x_y()

valid_indices = ~y.isna()
X = X[valid_indices]
y = y[valid_indices]
c = c[valid_indices]

def knn_model_imputation():
    X_imputed = KNNImputer(n_neighbors=25).fit_transform(X)

    X_train, X_test, y_train, y_test, c_train, c_test = train_test_split(
        X_imputed, y, c, test_size=0.2, random_state=42
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsRegressor(n_neighbors=26, weights='uniform', algorithm='auto', leaf_size=1, p=4, metric='minkowski'))
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    val_rmse = np.sqrt(-cross_val_score(
        model, X_train, y_train, scoring="neg_mean_squared_error", cv=5
    ).mean())

    c_mse = modded_cmse(y_test, y_pred, c_test)

    # Print the results
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Validation RMSE: {val_rmse:.4f}")
    print(f"cMSE: {c_mse:.4f}")

    # Generate yy_hat plot (true values vs predicted values)
    yyhat_plot(y_test, y_pred)

    # generate_submission(model, "Nonlinear-submission-03")

knn_model_imputation()
