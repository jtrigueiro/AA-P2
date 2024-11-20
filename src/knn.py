import os
import sys
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from data_visualization import yyhat_plot
from submission_generation import generate_submission
from utils.model_stats import cross_val_rmse, rmse
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_preprocessing import create_uncensored_x_y, split_data


X, y = create_uncensored_x_y()

def baseline_model():
    X_train, X_test, y_train, y_test = split_data(X, y, 0.2)
    
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsRegressor(n_neighbors=10, weights='uniform', algorithm='auto', leaf_size=30, p=2, metric='minkowski'))
    ])
    
    # Cross-validation
    cross_val_rmse(model, X, y, 5)

    model.fit(X_train, y_train)
    
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # RMSE
    rmse(y_train, y_train_pred, "Training")
    rmse(y_test, y_test_pred, "Test")

    # y vs y_hat 
    yyhat_plot(y_test, y_test_pred)

    # Generate submission
    generate_submission(model, "baseline-submission-00")

baseline_model()