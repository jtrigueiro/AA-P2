from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.experimental import enable_iterative_imputer
from sklearn.discriminant_analysis import StandardScaler
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from sklearn.base import BaseEstimator

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import Isomap
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression

from utils.data_preprocessing import create_labeled_unlabled_x_y_c
from utils.data_visualization import yyhat_plot
from utils.model_stats import cross_val_cmse, metrics_table
from utils.submission_generation import generate_submission


def linear_baseline_compare():
    best_imputers = {
        "mean": SimpleImputer(strategy="mean"),
        "knn": KNNImputer(n_neighbors=25),
    }

    X_train_labeled, y_train_labeled, c_train_labeled, X_train_unlabeled, _, _ = create_labeled_unlabled_x_y_c(
        "train_split.csv"
    )
    X_test_labeled, y_test_labeled, _, _, _, _ = create_labeled_unlabled_x_y_c("val_split.csv")
    X_combined = pd.concat([X_train_labeled, X_train_unlabeled], axis=0)

    # Train imputers
    Xs_labeled_imputed = {}
    for name, imp in best_imputers.items():
        imp.fit(X_combined)
        Xs_labeled_imputed[name] = [imp.transform(X_train_labeled), imp.transform(X_test_labeled)]

    model = make_pipeline(StandardScaler(), LinearRegression())
    ov_results = pd.DataFrame()
    for name, Xs in Xs_labeled_imputed.items():
        print(name)
        # Unpack
        X_train = Xs[0]
        y_train = y_train_labeled
        c_train = c_train_labeled

        X_test = Xs[1]
        y_test = y_test_labeled

        # Fit
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        # Stats
        results = metrics_table(name, model, X_train, y_train.to_numpy(), c_train.to_numpy())
        ov_results = pd.concat([ov_results, results])

        # Generate yy_hat plot (true values vs predicted values)
        yyhat_plot(y_test, y_pred)

    print(ov_results)


def isomap_reduction(iso_comp, regressor=LinearRegression(), show_plot=False, should_generate_submission=False):
    # Wrapper for Frozen Transformer
    class FrozenTransformer(BaseEstimator):
        def __init__(self, fitted_transformer):
            self.fitted_transformer = fitted_transformer

        def __getattr__(self, name):
            return getattr(self.fitted_transformer, name)

        def __sklearn_clone__(self):
            return self

        def fit(self, X, y=None):
            return self

        def transform(self, X, y=None):
            return self.fitted_transformer.transform(X)

        def fit_transform(self, X, y=None):
            return self.fitted_transformer.transform(X)

    X_train_labeled, y_train_labeled, c_train_labeled, X_train_unlabeled, _, _ = create_labeled_unlabled_x_y_c(
        "train_split.csv"
    )
    X_test_labeled, y_test_labeled, _, _, _, _ = create_labeled_unlabled_x_y_c("val_split.csv")
    X_combined = pd.concat([X_train_labeled, X_train_unlabeled], axis=0)

    # Pipeline components (try different number of components for both)
    imp = SimpleImputer(strategy="mean")
    scaler = StandardScaler()
    iso = Isomap(n_components=iso_comp)

    # Fit transformer
    X_combined = imp.fit_transform(X_combined)
    X_combined = scaler.fit_transform(X_combined)
    iso.fit(X_combined)

    model = make_pipeline(
        imp,
        scaler,
        FrozenTransformer(iso),
        regressor,
    )

    # Translating
    X_train = X_train_labeled
    y_train = y_train_labeled
    c_train = c_train_labeled

    X_test = X_test_labeled
    y_test = y_test_labeled

    # Fitting
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Generate yy_hat plot (true values vs predicted values)
    if show_plot:
        yyhat_plot(y_test, y_pred)

    if should_generate_submission:
        generate_submission(model, "semisupervised-submission-10")

    results = metrics_table(f"iso:{iso_comp}", model, X_train.to_numpy(), y_train.to_numpy(), c_train.to_numpy())
    # Stats
    return results


def find_best_isomap_settings(regressor):
    iso_comps = [x for x in range(3, 8)]

    ov_metrics = pd.DataFrame()
    for iso_comp in iso_comps:
        ov_metrics = pd.concat([ov_metrics, isomap_reduction(iso_comp, regressor=regressor)])

    print(ov_metrics)


# linear_baseline_compare()

# find_best_isomap_settings(regressor=LinearRegression())
# find_best_isomap_settings(regressor=HistGradientBoostingRegressor(learning_rate=0.02, max_iter=200, max_depth=2))

# isomap_reduction(3, regressor=LinearRegression(), show_plot=True)
# isomap_reduction(4, regressor=HistGradientBoostingRegressor(learning_rate=0.02, max_iter=200, max_depth=2), show_plot=True)

# isomap_reduction(3, regressor=LinearRegression(), should_generate_submission=True)
