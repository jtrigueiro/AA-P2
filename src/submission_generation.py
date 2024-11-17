import pandas as pd

def _get_modified_test_csv():
    cols = pd.read_csv("./data/test_data.csv", nrows=0).columns  # Read only the headers
    x_test = pd.DataFrame(columns=cols).drop(columns=["ComorbidityIndex", "GeneticRisk", "TreatmentResponse"], axis=1)

    x_test_raw = pd.read_csv("./data/test_data.csv").drop(columns=["ComorbidityIndex", "GeneticRisk", "TreatmentResponse"], axis=1)

    x_test[x_test_raw.columns] = x_test_raw.copy()

    return x_test


def generate_submission(model, name):
    print("Generating submission...")

    y_cols = ["0"]

    submission = pd.DataFrame(model.predict(_get_modified_test_csv()), columns=y_cols)

    submission_name = "./data/" + name + ".csv"

    submission.to_csv(submission_name, header=True, index_label="id")

    print("Submission generated.")
