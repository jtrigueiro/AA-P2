from matplotlib import pyplot as plt
import pandas as pd
import missingno as msno
import seaborn as sns



def visualize_data(train_data):
    print("Info: ")
    print(train_data.info())
    print("\nDescribe: ")
    print(train_data.describe())
    print("\nData types: ")
    print(train_data.dtypes)

    msno.bar(train_data)
    plt.show()

    # msno.heatmap(train_data) TODO: this doesn't run (missing values)
    # plt.show() 

    msno.matrix(train_data)
    plt.show()

    msno.dendrogram(train_data)
    plt.show()



def unlabeled_data(train_data):
    # Drop rows with missing SurvivalTime or censored
    filtered_data = train_data.dropna(subset=["SurvivalTime"]).loc[train_data["Censored"] == 0]

    # Drop columns with missing values
    filtered_data = filtered_data.dropna(axis=1)

    # Display the count of remaining rows and columns
    print(f"Remaining data points: {len(filtered_data)}")
    print(f"Remaining features: {filtered_data.shape[1] - 2}")  # Exclude SurvivalTime and Censored

    return filtered_data



def pairplot_analysis(filtered_data):
    sns.pairplot(filtered_data, diag_kind="kde", y_vars=["SurvivalTime"])
    plt.show()

def yyhat_plot(y_test, y_test_pred):
    run_comparisons = input("View y-y hat plot? (y/n): ").strip().lower()
    if run_comparisons == "y" or run_comparisons == "yes":
        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, y_test_pred, label='Test Data')
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red')
        plt.xlabel('True Survival Time (y)')
        plt.ylabel('Predicted Survival Time (y_hat)')
        plt.title('True vs Predicted Survival Time (Test Data)')
        plt.show()


if __name__ == "__main__":
    # Import .csv
    train_data = pd.read_csv("./data/X_train_raw.csv")
    visualize_data(train_data)
    filtered_data = unlabeled_data(train_data)
    pairplot_analysis(filtered_data)

