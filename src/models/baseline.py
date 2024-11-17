import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

from utils.model_stats import rmse, yyhat_plot

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_preprocessing import create_uncensored_x_y, split_data

X, y = create_uncensored_x_y()

def baseline_model():
    X_train, X_test, y_train, y_test = split_data(X, y, 0.2)
    
    baseline = make_pipeline(StandardScaler(), LinearRegression())
    
    baseline.fit(X_train, y_train)
    
    y_train_pred = baseline.predict(X_train)
    y_test_pred = baseline.predict(X_test)
    
    # RMSE
    rmse(y_train, y_train_pred, "Training")
    rmse(y_test, y_test_pred, "Test")

    # y vs y_hat 
    yyhat_plot(y_test, y_test_pred)

# TODO: Code repetition, remove this
def get_baseline_model():
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    baseline = make_pipeline(StandardScaler(), LinearRegression())

    baseline.fit(X_train, y_train)

    return baseline


baseline_model()