from matplotlib import pyplot as plt
import pandas as pd
import missingno as msno
import seaborn as sns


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
    plt.figure(figsize=(20, 10))  # Adjust width and height
    plt.show()

    msno.matrix(train_data)
    plt.show()

    msno.dendrogram(train_data)
    plt.show()


def _unlabeled_data():
    train_data = pd.read_csv("./data/train_data.csv").drop(columns=["Unnamed: 0"])

    # Drop columns with missing values
    filtered_data = train_data.drop(columns=["GeneticRisk", "ComorbidityIndex", "TreatmentResponse"])

    # Drop rows with missing SurvivalTime or censored
    filtered_data = filtered_data.dropna(subset=["SurvivalTime"]).loc[filtered_data["Censored"] == 0]

    # Display the count of remaining rows and columns
    print(f"Remaining data points: {len(filtered_data)}")
    print(f"Remaining features: {filtered_data.shape[1] - 2}")  # Exclude SurvivalTime and Censored

    return filtered_data


def pairplot_analysis(filtered_data):
    sns.pairplot(filtered_data, diag_kind="kde", y_vars=["SurvivalTime"])
    plt.show()


visualize_data()
pairplot_analysis(_unlabeled_data())
