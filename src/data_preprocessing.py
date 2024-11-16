import pandas as pd


def create_uncensored_x_y():
    train_data = pd.read_csv("./data/X_train_raw.csv")
    filtered_data = train_data.dropna(subset=["SurvivalTime"]).loc[train_data["Censored"] == 0]

    filtered_data = filtered_data.dropna(axis=1)

    y = filtered_data["SurvivalTime"]
    c = filtered_data["Censored"]
    X = filtered_data.drop(columns=["SurvivalTime", "Censored"])


    return X, y



