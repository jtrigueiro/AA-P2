from catboost import CatBoostRegressor
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from utils.data_visualization import yyhat_plot
from utils.model_stats import cmse, cross_val_cmse, metrics_table
from utils.data_preprocessing import create_x_y_c
from sklearn.model_selection import GridSearchCV

from utils.submission_generation import generate_submission


def best_imputation_and_model():
    strategies = {
        "Mean Imputation": SimpleImputer(strategy="mean"),
        "KNN Imputation (k=25)": KNNImputer(n_neighbors=25),
    }

    regressor = HistGradientBoostingRegressor(
        learning_rate=0.02,
        max_iter=200,
        max_depth=2,
    )

    ov_results = pd.DataFrame()
    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing_label=True)
    for name, imp in strategies.items():
        model = make_pipeline(imp, StandardScaler(), regressor)
        results = metrics_table(name, model, X_train.to_numpy(), y_train.to_numpy(), c_train.to_numpy())
        ov_results = pd.concat([ov_results, results], axis=0)

    print(ov_results)


def kaggle_submission_task3():
    imp_strat = SimpleImputer(strategy="mean")
    scaler = StandardScaler()
    poly = PolynomialFeatures(degree=1)
    reg = LinearRegression()

    model = make_pipeline(imp_strat, scaler, poly, reg)

    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing_label=True)
    results = metrics_table("poly_mean_imp", model, X_train.to_numpy(), y_train.to_numpy(), c_train.to_numpy())
    print(results)

    model.fit(X_train, y_train)
    generate_submission(model, "handle-missing-submission-10")


# best_imputation_and_model()
kaggle_submission_task3()
