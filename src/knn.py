import os
import sys
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from data_visualization import yyhat_plot
from utils.submission_generation import generate_submission
from utils.model_stats import cross_val_rmse, rmse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.data_preprocessing import create_uncensored_x_y, split_data
from sklearn.model_selection import GridSearchCV


X, y = create_uncensored_x_y()


def knn_model():
    X_train, X_test, y_train, y_test = split_data(X, y, 0.2)

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                KNeighborsRegressor(
                    n_neighbors=26, weights="uniform", algorithm="auto", leaf_size=1, p=4, metric="minkowski"
                ),
            ),
        ]
    )

    # Cross-validation
    cross_val_rmse(model, X, y, 5)

    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # RMSE
    rmse(y_train, y_train_pred, "Training")
    rmse(y_test, y_test_pred, "Test")

    # y vs y_hat
    yyhat_plot(y_test, y_test_pred)

    # Generate submission
    generate_submission(model, "Nonlinear-submission-03")


def find_best_params(X, y):
    param_grid = {
        "model__n_neighbors": [15, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
        "model__weights": ["uniform", "distance"],
        "model__algorithm": ["auto", "ball_tree", "kd_tree", "brute"],
        "model__leaf_size": [1, 2, 3, 4, 5],
        "model__p": [1, 2, 3, 4, 5, 6],
    }

    pipeline = Pipeline([("scaler", StandardScaler()), ("model", KNeighborsRegressor())])

    grid_search = GridSearchCV(pipeline, param_grid, cv=5, scoring="neg_mean_squared_error")
    grid_search.fit(X, y)

    print("Best parameters found: ", grid_search.best_params_)
    print("Best cross-validation RMSE: ", (-grid_search.best_score_) ** 0.5)

    # return grid_search.best_estimator_


# find_best_params(X, y)
knn_model()
