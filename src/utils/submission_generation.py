import pandas as pd

from utils.data_preprocessing import create_x_y_c


def generate_submission(model, name, filter_missing=False, filter_censored=False):
    run_comparisons = input("Generate Submission? (y/n): ").strip().lower()
    if run_comparisons == "y" or run_comparisons == "yes":
        X_sub, y_sub, c_sub = create_x_y_c(
            "test_data.csv", filter_missing=filter_missing, filter_censored=filter_censored
        )
        test_data = pd.concat([X_sub, y_sub, c_sub], axis=1)

        print("Generating submission...")
        submission = pd.DataFrame(model.predict(test_data), columns=["0"])
        submission_name = "./data/" + name + ".csv"
        submission.to_csv(submission_name, header=True, index_label="id")
        print("Submission generated.")
