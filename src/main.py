import os
import sys
from matplotlib import pyplot as plt
import pandas as pd
import missingno as msno

from submission_generation import generate_submission

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_preprocessing import create_uncensored_x_y
from models.baseline import get_baseline_model


def general_main():
    print("main")

def predict_with_baseline():
    baseline = get_baseline_model()
    generate_submission(baseline, "baseline-submission-00")


if __name__ == "__main__":
    # general_main()
    predict_with_baseline()

