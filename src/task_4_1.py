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
from utils.model_stats import cross_val_cmse, cross_val_rmse


def linear_baseline_compare():
    best_imputers = [
        SimpleImputer(strategy="constant", fill_value=0),
        KNNImputer(n_neighbors=25),
    ]

    imputed_data = [create_imputed_x_y(imp) for imp in best_imputers]
    model = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])

    for X, y, c in imputed_data:
        c = c.to_numpy()

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        # Stats
        cross_val_cmse(model, X, y, c)

        # Generate yy_hat plot (true values vs predicted values)
        yyhat_plot(y_test, y_pred)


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
        LinearRegression(),
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Generate yy_hat plot (true values vs predicted values)
    yyhat_plot(y_test, y_pred)

    # Stats
    X, y, c = create_imputed_x_y(imp)
    c = c.to_numpy()
    return cross_val_cmse(model, X, y, c)


def find_best_isomap_settings():
    pca_comps = [x for x in range(1, 8)]
    iso_comps = [x for x in range(1, 8)]

    scores = []
    for pca_comp in pca_comps:
        for iso_comp in iso_comps:
            print(f"PCA: {pca_comp}, ISO: {iso_comp}")
            scores.append((pca_comp, iso_comp, isomap_reduction(pca_comp, iso_comp)))

    results = {}
    for pca_comp, iso_comp, score in scores:
        if pca_comp not in results:
            results[pca_comp] = []
        results[pca_comp].append((iso_comp, score))

    # Plot the results
    plt.figure(figsize=(10, 6))
    for pca_comp, iso_scores in results.items():
        iso_comps, iso_results = zip(*iso_scores)
        plt.plot(iso_comps, iso_results, marker="o", label=f"PCA: {pca_comp}")

    plt.xlabel("ISO Components")
    plt.ylabel("Isomap Reduction Result")
    plt.title("Isomap Reduction Results vs ISO Components for Different PCA Components")
    plt.legend(title="PCA Components")
    plt.grid(True)
    plt.show()


# linear_baseline_compare()
# find_best_isomap_settings()
isomap_reduction(5, 6)
