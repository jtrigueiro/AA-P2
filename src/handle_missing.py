import os
import sys
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from data_visualization import yyhat_plot
from utils.submission_generation import generate_missing_data_submission
from utils.model_stats import cmse, cross_val_rmse, rmse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.data_preprocessing import create_base_x_y

X, y, c = create_base_x_y()

valid_indices = ~y.isna()
X = X[valid_indices]
y = y[valid_indices]
c = c[valid_indices]


def handle_imputation():
    # X_imputed = KNNImputer(n_neighbors=25).fit_transform(X)
    X_imputed = SimpleImputer(strategy="constant", fill_value=0).fit_transform(X)

    X_train, X_test, y_train, y_test, c_train, c_test = train_test_split(
        X_imputed, y, c, test_size=0.2, random_state=42
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                HistGradientBoostingRegressor(learning_rate=0.01, max_iter=481, max_depth=3, min_samples_leaf=34),
            ),
            # ("model", DecisionTreeRegressor( max_depth=31, min_samples_split=20, min_samples_leaf=2))
            # ("model", CatBoostRegressor(learning_rate=0.03, iterations=197, depth=3, min_data_in_leaf=1, verbose=0))
        ]
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # Stats
    rmse(y_test, y_pred, "Test")
    cross_val_rmse(model, X_train, y_train)
    cmse(y_test, y_pred, c_test)

    # Generate yy_hat plot (true values vs predicted values)
    yyhat_plot(y_test, y_pred)

    # Generate submission
    generate_missing_data_submission(model, "handle-missing-submission-00")


handle_imputation()
