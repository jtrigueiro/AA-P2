import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from utils.data_preprocessing import create_x_y_c
from utils.model_stats import cmse

n_iter = 20
lmbd = 100


def gradient_cmse_lasso(omega, X, y, c):
    def residual(Xi, yi, o):
        return (yi - o[0] - np.sum([Xi.iloc[j] * o[j + 1] for j in range(len(Xi))])).item()

    def gradient_max(res, o_idx, x_row):
        if o_idx == 0:
            return -1 if res > 0 else 0
        return -1 * x_row.iloc[o_idx - 1] if res > 0 else 0

    g = np.array([0 for _ in range(len(omega))])
    for o_idx in range(len(omega)):
        for row_idx, x_row in enumerate(X.iloc):
            res = residual(x_row, y.iloc[row_idx], omega)
            if c.iloc[row_idx].item() == 0:
                g[o_idx] += -2 * (1 if o_idx == 0 else x_row.iloc[o_idx - 1]) * res
            elif c.iloc[row_idx].item() == 1:
                g[o_idx] += 2 * np.max([0.0, res]) * gradient_max(res, o_idx, x_row)

        g[o_idx] /= len(X)
        g[o_idx] += lmbd * (-1 if omega[o_idx] < 0 else 1)

    return g


def gradient_cmse_ridge(omega, X, y, c):
    def residual(Xi, yi, o):
        return (yi - o[0] - np.sum([Xi.iloc[j] * o[j + 1] for j in range(len(Xi))])).item()

    def gradient_max(res, o_idx, x_row):
        if o_idx == 0:
            return -1 if res > 0 else 0
        return -1 * x_row.iloc[o_idx - 1] if res > 0 else 0

    g = np.array([0 for _ in range(len(omega))])
    for o_idx in range(len(omega)):
        for row_idx, x_row in enumerate(X.iloc):
            res = residual(x_row, y.iloc[row_idx], omega)
            if c.iloc[row_idx].item() == 0:
                g[o_idx] += -2 * (1 if o_idx == 0 else x_row.iloc[o_idx - 1]) * res
            elif c.iloc[row_idx].item() == 1:
                g[o_idx] += 2 * np.max([0.0, res]) * gradient_max(res, o_idx, x_row)

        g[o_idx] /= len(X)
        g[o_idx] += 2 * lmbd * omega[o_idx]

    return g


def cross_val_cmse_with_omegas(X, y, c, splits=5, verbose=True):
    def predict(omegas, X_test):
        Y_pred = pd.DataFrame(columns=["SurvivalTime"])
        for _, x_row in enumerate(X_test.iloc):
            Y_pred.loc[len(Y_pred)] = (omegas[0] + np.sum([x_row.iloc[j] * omegas[j + 1] for j in range(len(x_row))]),)
        return Y_pred.to_numpy().flatten()

    kf = KFold(n_splits=splits, shuffle=True)
    losses = []

    for train_index, test_index in kf.split(X):
        # Split data
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]
        c_train, c_test = c.iloc[train_index], c.iloc[test_index]

        # Fit
        omegas = fit(X_train, y_train, c_train)

        # Predict
        y_pred = predict(omegas, X_test)

        # Calculate custom loss
        loss = cmse(y_test.to_numpy().flatten(), y_pred, c_test, verbose=False)
        losses.append(loss)

    loss = np.mean(losses)
    return loss


def fit(X, y, c):
    def grad_weight(i):
        return 0.001 / (i + 1)

    omega = np.array([1 for _ in range(len(X.iloc[0]) + 1)])

    for i in range(n_iter):
        omega = omega - grad_weight(i) * gradient_cmse_ridge(omega, X, y, c)  # * gradient_cmse_ridge(omega)

    return omega


def generate_submission(omega):
    X_sub = pd.read_csv("./data/test_data.csv").drop(
        columns=["id", "GeneticRisk", "ComorbidityIndex", "TreatmentResponse"]
    )
    Y_pred = pd.DataFrame(columns=["0"])
    for _, x_row in enumerate(X_sub.iloc):
        Y_pred.loc[len(Y_pred)] = (omega[0] + np.sum([x_row.iloc[j] * omega[j + 1] for j in range(len(x_row))]),)

    submission_name = "./data/cMSE-baseline-submission-11.csv"
    Y_pred.to_csv(submission_name, header=True, index_label="id")


X, y, c = create_x_y_c("train_split.csv", filter_missing=True)
omega = fit(X, y, c)
print(f"Final Omega: {omega}")
print(f"Test cMSE: {cross_val_cmse_with_omegas(X, y, c, splits=10)}")
generate_submission(omega)
