from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from utils.data_visualization import yyhat_plot
from utils.model_stats import cross_val_cmse
from utils.submission_generation import generate_submission
from utils.data_preprocessing import create_x_y_c


def baseline_model():
    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing=True)
    X_test, y_test, _ = create_x_y_c("val_split.csv", filter_missing=True)

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=1)),
            ("model", LinearRegression()),
        ]
    )

    # Cross-validation
    cross_val_cmse(model, X_train.to_numpy(), y_train.to_numpy(), c_train.to_numpy(), splits=10)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # y vs y_hat
    yyhat_plot(y_test, y_pred)

    # Generate submission
    generate_submission(model, "baseline-submission-10", filter_missing=True)


# baseline_model()
