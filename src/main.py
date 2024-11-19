import os
import sys
from matplotlib import pyplot as plt
import pandas as pd
import missingno as msno

from submission_generation import generate_submission

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_preprocessing import create_uncensored_x_y
from baseline import baseline_model, get_baseline_model


def general_main():
    print("main")

if __name__ == "__main__":
    baseline_model()

