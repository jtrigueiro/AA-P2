import os
import sys
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_preprocessing import create_x_y
from utils.error_metric import error_metric

X, y, c = create_x_y()

def train_test_val():
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42)
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Predictions
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)
    
    # RMSE
    val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    crmse = error_metric(y, y_test_pred, c)
    
    print(f"Validation RMSE: {val_rmse:.4f}")
    # print(f"Test RMSE: {test_rmse:.4f}")
    print(f"cMSE: {crmse:.4f}")


def cross_val():
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Cross-validation
    model = LinearRegression()
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="neg_mean_squared_error")
    cv_rmse = np.sqrt(np.mean(-cv_scores))
    print(f"Cross-validation RMSE: {cv_rmse:.4f}")




if __name__ == "__main__":
    train_test_val()
    cross_val()
