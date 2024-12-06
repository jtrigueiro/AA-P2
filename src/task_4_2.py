from catboost import CatBoostRegressor
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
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

from utils.data_preprocessing import create_imputed_x_y, create_labeled_unlabled_x_y
from data_visualization import yyhat_plot
from utils.submission_generation import generate_submission
from utils.model_stats import cross_val_cmse


def isomap_reduction(pca_comp, iso_comp):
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

    X_labeled, y_labeled, c_labeled, X_unlabeled, y_unlabeled, c_unlabeled = create_labeled_unlabled_x_y()
    X_train, X_test, y_train, y_test = train_test_split(X_labeled, y_labeled, test_size=0.2)

    # X is the union of the unsupervised and (train) supervised feature datasets
    X_combined = np.vstack([X_unlabeled, X_train])

    # Pipeline components (try different number of components for both)
    imp = KNNImputer(n_neighbors=25)
    pca = PCA(n_components=pca_comp)
    scaler = StandardScaler()
    iso = Isomap(n_components=iso_comp)

    # Fit transformer
    X_combined = imp.fit_transform(X_combined)
    X_combined = pca.fit_transform(X_combined)
    X_combined = scaler.fit_transform(X_combined)
    iso.fit(X_combined)

    model = make_pipeline(
        imp,
        scaler,
        pca,
        FrozenTransformer(iso),
        # CatBoostRegressor(learning_rate=0.03, iterations=197, depth=3, min_data_in_leaf=1, verbose=0),
        LinearRegression(),
    )

    model.fit(X_train, y_train)

    generate_submission(model)


def generate_submission(model):
    X_test = pd.read_csv("./data/test_data.csv").drop(columns=["id"])
    submission_name = "./data/semisupervised-submission-01.csv"

    y_pred = model.predict(X_test)
    df = pd.DataFrame(y_pred, columns=["0"])
    df.to_csv(submission_name, header=True, index_label="id")


isomap_reduction(6, 5)
