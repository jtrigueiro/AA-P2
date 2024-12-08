from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import missingno as msno
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score

from utils.data_preprocessing import create_x_y_c


def visualize_data():
    train_data = pd.read_csv("./data/train_data.csv").drop(columns=["Unnamed: 0"])

    print("Info: ")
    print(train_data.info())
    print("\nDescribe: ")
    print(train_data.describe())
    print("\nData types: ")
    print(train_data.dtypes)

    msno.bar(train_data)
    plt.show()

    msno.heatmap(train_data)
    plt.show()

    msno.matrix(train_data)
    plt.show()

    msno.dendrogram(train_data)
    plt.show()


def pairplot_analysis():
    X, y, _ = create_x_y_c("train_data.csv", filter_missing=True, filter_censored=True)
    X = X.drop(columns=["Unnamed: 0"])
    data = pd.concat([X, y], axis=1)

    sns.pairplot(data, diag_kind="kde", y_vars=["SurvivalTime"])
    plt.show()


def split_vs_cross():
    def train_test_val():
        X_train, y_train, _ = create_x_y_c("train_split.csv", filter_missing=True, filter_censored=True)
        X_val, y_val, _ = create_x_y_c("val_split.csv", filter_missing=True, filter_censored=True)

        model = LinearRegression()
        model.fit(X_train, y_train)

        # Predictions
        y_val_pred = model.predict(X_val)

        # RMSE
        val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))

        print(f"Validation RMSE: {val_rmse:.4f}")

    def cross_val():
        X_train, y_train, _ = create_x_y_c("train_split.csv", filter_missing=True, filter_censored=True)

        # Cross-validation
        model = LinearRegression()
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="neg_mean_squared_error")
        cv_rmse = np.sqrt(np.mean(-cv_scores))
        print(f"Cross-validation RMSE: {cv_rmse:.4f}")

    train_test_val()
    cross_val()


# visualize_data()
# pairplot_analysis()
# split_vs_cross()
