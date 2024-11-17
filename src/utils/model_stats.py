from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score

# censored Mean Squared Error (cMSE)
def cmse(y, y_hat, c):
    err = y-y_hat
    err = (1-c)*err**2 + c*np.maximum(0,err)**2
    cmse = np.sum(err)/err.shape[0]
    print(f"cMSE: {cmse:.4f}")

def rmse(y_true, y_pred, message="Test"):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"{message} RMSE: {rmse:.4f}")

def cross_val_rmse(model, X, y, cv=5):
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring="neg_mean_squared_error")
    cv_rmse = np.sqrt(np.mean(-cv_scores))
    print(f"Cross-validation RMSE: {cv_rmse:.4f}")

def yyhat_plot(y_test, y_test_pred):
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_test_pred, label='Test Data')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red')
    plt.xlabel('True Survival Time (y)')
    plt.ylabel('Predicted Survival Time (y_hat)')
    plt.title('True vs Predicted Survival Time (Test Data)')
    plt.show()
    