import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def generate_stratified_split():
    closeness = 0.01
    val_size = 0.2
    test_size = 0.1
    train_data = pd.read_csv("./data/train_data.csv")

    y = train_data["SurvivalTime"]
    c = train_data["Censored"]
    X = train_data.drop(columns=["SurvivalTime", "Censored"])
    X = X.drop(columns=["Unnamed: 0"])

    while True:
        X_train, X_test, y_train, y_test, c_train, c_test = train_test_split(X, y, c, test_size=test_size)
        X_train, X_val, y_train, y_val, c_train, c_val = train_test_split(
            X_train, y_train, c_train, test_size=val_size / (1 - test_size)
        )

        if abs(np.mean(y_train) - np.mean(y_test)) < closeness and abs(np.mean(y_train) - np.mean(y_val)) < closeness:
            print(
                f"Found: y_train mean: {np.mean(y_train)}, y_test mean: {np.mean(y_test)}, y_val mean: {np.mean(y_val)}"
            )
            break

    # Merge data
    train_split = pd.concat([X_train, y_train, c_train], axis=1)
    test_split = pd.concat([X_test, y_test, c_test], axis=1)
    val_split = pd.concat([X_val, y_val, c_val], axis=1)

    # Save the splits to CSV
    print("Writing to csv...")
    train_split.to_csv("./data/train_split.csv", index=False)
    test_split.to_csv("./data/test_split.csv", index=False)
    val_split.to_csv("./data/val_split.csv", index=False)


def create_x_y_c(csv_file, filter_missing=False, filter_censored=False, filter_missing_label=False, imputer=None):
    """
    Parameters:
    csv_file: file.csv string
    filter: remove nulls and only keep uncensored data
    """
    data = pd.read_csv(f"./data/{csv_file}")

    if "id" in data.columns:  # Special treatment to handle submission data
        data = data.drop(columns=["id"])

    if filter_missing:
        # Drop columns with missing values
        data = data.drop(columns=["GeneticRisk", "ComorbidityIndex", "TreatmentResponse"])
        if "SurvivalTime" in data.columns:
            data = data.dropna(subset=["SurvivalTime"])

    if filter_censored:
        # Drop rows with missing SurvivalTime or censored
        data = data.loc[data["Censored"] == 0]

    if filter_missing_label:
        data = data.dropna(subset=["SurvivalTime"])

    X = data.drop(columns=["SurvivalTime", "Censored"], errors="ignore")

    if imputer is not None:
        X = imputer.fit_transform(X)

    y = pd.DataFrame()  # Special treatment to handle submission data
    if "SurvivalTime" in data.columns:
        y = data["SurvivalTime"]

    c = pd.DataFrame()  # Special treatment to handle submission data
    if "Censored" in data.columns:
        c = data["Censored"]

    return X, y, c


def create_base_x_y():
    train_data = pd.read_csv("./data/train_data.csv")

    y = train_data["SurvivalTime"]
    c = train_data["Censored"]
    X = train_data.drop(columns=["SurvivalTime", "Censored"])

    return X, y, c


def create_uncensored_x_y():
    train_data = pd.read_csv("./data/train_data.csv")
    filtered_data = train_data.dropna(subset=["SurvivalTime"]).loc[train_data["Censored"] == 0]

    filtered_data = filtered_data.dropna(axis=1)

    y = filtered_data["SurvivalTime"]
    c = filtered_data["Censored"]
    X = filtered_data.drop(columns=["SurvivalTime", "Censored"])

    return X, y


def create_imputed_x_y(imputer):
    train_data = pd.read_csv("./data/train_data.csv")

    y = pd.DataFrame(train_data["SurvivalTime"])
    c = pd.DataFrame(train_data["Censored"])
    X = train_data.drop(columns=["SurvivalTime", "Censored"])
    X = X.drop(columns=["Unnamed: 0"])

    return imputer.fit_transform(X), imputer.fit_transform(y), c


def create_labeled_unlabled_x_y():
    train_data = pd.read_csv("./data/train_data.csv")

    y = pd.DataFrame(train_data["SurvivalTime"])
    c = pd.DataFrame(train_data["Censored"])
    X = train_data.drop(columns=["SurvivalTime", "Censored"])
    X = X.drop(columns=["Unnamed: 0"])

    # Create labeled
    labeled_mask = ~y["SurvivalTime"].isna()  # True for rows with labels
    X_labeled = X[labeled_mask].reset_index(drop=True)
    y_labeled = y[labeled_mask].reset_index(drop=True)
    c_labeled = c[labeled_mask].reset_index(drop=True)

    # Create unlabeled
    unlabeled_mask = y["SurvivalTime"].isna()  # True for rows without labels
    X_unlabeled = X[unlabeled_mask].reset_index(drop=True)
    y_unlabeled = y[unlabeled_mask].reset_index(drop=True)  # This will contain all NaNs
    c_unlabeled = c[unlabeled_mask].reset_index(drop=True)

    return X_labeled, y_labeled, c_labeled, X_unlabeled, y_unlabeled, c_unlabeled


def split_data(X, y, test_size):
    return train_test_split(X, y, test_size=test_size)
