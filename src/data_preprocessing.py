import pandas as pd
from sklearn.model_selection import train_test_split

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

def split_data(X, y, test_size):
    return train_test_split(X, y, test_size=test_size)

