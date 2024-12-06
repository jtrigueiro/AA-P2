import os
import sys
from matplotlib import pyplot as plt
import pandas as pd
import missingno as msno

from poli_non_poli import get_best_polynomial_non_polynomial_model
from utils.submission_generation import generate_submission

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.data_preprocessing import create_uncensored_x_y
from baseline import baseline_model, get_baseline_model


def general_main():
    print("main")


def non_polynomial_main():
    get_best_polynomial_non_polynomial_model()


if __name__ == "__main__":
    baseline_model()
