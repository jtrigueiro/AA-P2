import os
import sys
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from data_visualization import yyhat_plot
from utils.submission_generation import generate_submission
from utils.model_stats import cross_val_rmse, rmse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.data_preprocessing import create_uncensored_x_y, split_data


X, y = create_uncensored_x_y()


def baseline_model():
    X_train, X_test, y_train, y_test = split_data(X, y, 0.2)

    # baseline = make_pipeline(StandardScaler(), LinearRegression())
    baseline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=1)),
            ("model", LinearRegression()),
        ]
    )

    # Cross-validation
    cross_val_rmse(baseline, X, y, 5)

    baseline.fit(X_train, y_train)

    y_train_pred = baseline.predict(X_train)
    y_test_pred = baseline.predict(X_test)

    # RMSE
    rmse(y_train, y_train_pred, "Training")
    rmse(y_test, y_test_pred, "Test")

    # y vs y_hat
    yyhat_plot(y_test, y_test_pred)

    # Generate submission
    generate_submission(baseline, "baseline-submission-00")


baseline_model()
