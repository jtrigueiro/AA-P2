import os
import sys
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_visualization import yyhat_plot
from submission_generation import generate_submission
from utils.model_stats import rmse
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_preprocessing import create_uncensored_x_y, split_data
from submission_generation import generate_submission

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

    # Generate submission
    generate_submission(baseline, "baseline-submission-00")



baseline_model()