from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.model_selection import KFold, cross_val_score


# censored Mean Squared Error (cMSE)
def cmse(y, y_hat, c, verbose=True):
    err = y - y_hat
    err = (1 - c) * err**2 + c * np.maximum(0, err) ** 2
    cmse = np.sum(err, axis=0) / err.shape[0]
    if verbose:
        print(f"cMSE: {cmse}")
    return cmse


def rmse(y_true, y_pred, message="Test", verbose=True):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    if verbose:
        print(f"{message} RMSE: {rmse:.4f}")
    return rmse


def cross_val_rmse(model, X, y, cv=5, verbose=True):
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring="neg_mean_squared_error")
    cv_rmse = np.sqrt(np.mean(-cv_scores))
    if verbose:
        print(f"Cross-validation RMSE: {cv_rmse:.4f}")
    return cv_rmse


def cross_val_cmse(model, X, y, c, splits=5, verbose=True):
    kf = KFold(n_splits=5, shuffle=True)
    losses = []

    for train_index, test_index in kf.split(X):
        # Split data
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        c_test = c[test_index]

        # Train model
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)

        # Calculate custom loss
        loss = cmse(y_test, y_pred, c_test, verbose=False)
        losses.append(loss)

    loss = np.mean(losses)
    if verbose:
        print(f"Cross-validation cMSE: {loss}")
    return loss


def modded_cmse(y, y_hat, c):
    err = y - y_hat
    censored_err = (1 - c) * (err**2) + c * (np.maximum(0, err) ** 2)
    return np.mean(censored_err)
