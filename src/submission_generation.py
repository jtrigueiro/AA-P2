import pandas as pd


def _get_modified_test_csv():
    cols = pd.read_csv("./data/test_data.csv", nrows=0).columns  # Read only the headers
    x_test = pd.DataFrame(columns=cols).drop(columns=["ComorbidityIndex", "GeneticRisk", "TreatmentResponse"], axis=1)

    x_test_raw = pd.read_csv("./data/test_data.csv").drop(columns=["ComorbidityIndex", "GeneticRisk", "TreatmentResponse"], axis=1)

    x_test[x_test_raw.columns] = x_test_raw.copy()

    return x_test

#TODO - Improve code duplication
def _get_modified_missing_data_test_csv():
    cols = pd.read_csv("./data/test_data.csv", nrows=0).columns  # Read only the headers
    x_test = pd.DataFrame(columns=cols)

    x_test_raw = pd.read_csv("./data/test_data.csv")

    x_test[x_test_raw.columns] = x_test_raw.copy()

    return x_test



def generate_submission(model, name):
    run_comparisons = input("Generate Submission? (y/n): ").strip().lower()
    if run_comparisons == "y" or run_comparisons == "yes":
        y_cols = ["0"]

        print("Generating submission...")

        submission = pd.DataFrame(model.predict(_get_modified_test_csv()), columns=y_cols)
            
        submission_name = "./data/" + name + ".csv"

        submission.to_csv(submission_name, header=True, index_label="id")

        print("Submission generated.")

#TODO - Improve code duplication
def generate_missing_data_submission(model, name):
    run_comparisons = input("Generate Submission? (y/n): ").strip().lower()
    if run_comparisons == "y" or run_comparisons == "yes":
        y_cols = ["0"]

        print("Generating submission...")

        submission = pd.DataFrame(model.predict(_get_modified_missing_data_test_csv()), columns=y_cols)
            
        submission_name = "./data/" + name + ".csv"

        submission.to_csv(submission_name, header=True, index_label="id")

        print("Submission generated.")
