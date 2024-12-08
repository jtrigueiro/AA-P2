from matplotlib import pyplot as plt


def yyhat_plot(y_test, y_test_pred):
    run_comparisons = input("View y-y hat plot? (y/n): ").strip().lower()
    if run_comparisons == "y" or run_comparisons == "yes":
        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, y_test_pred, label="Test Data")
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red")
        plt.xlabel("True Survival Time (y)")
        plt.ylabel("Predicted Survival Time (y_hat)")
        plt.title("True vs Predicted Survival Time (Test Data)")
        plt.show()
