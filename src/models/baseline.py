import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_preprocessing import create_uncensored_x_y

X, y = create_uncensored_x_y()

def baseline_model():
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    baseline = make_pipeline(StandardScaler(), LinearRegression())
    
    baseline.fit(X_train, y_train)
    
    y_train_pred = baseline.predict(X_train)
    y_test_pred = baseline.predict(X_test)
    
    # MSE
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    
    # y vs y_hat 
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_test_pred, label='Test Data')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red')
    plt.xlabel('True Survival Time (y)')
    plt.ylabel('Predicted Survival Time (y_hat)')
    plt.title('True vs Predicted Survival Time (Test Data)')
    plt.show()
    
    # (R)MSEs
    #print(f"Training MSE: {train_mse:.4f}")
    print(f"Training RMSE: {np.sqrt(train_mse):.4f}")
    #print(f"Test MSE: {test_mse:.4f}")
    print(f"Test RMSE: {np.sqrt(test_mse):.4f}")


def get_baseline_model():
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    baseline = make_pipeline(StandardScaler(), LinearRegression())

    baseline.fit(X_train, y_train)

    return baseline


baseline_model()