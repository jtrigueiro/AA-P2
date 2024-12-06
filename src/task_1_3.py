import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from utils.data_preprocessing import create_uncensored_x_y

n_iter = 20
lmbd = 0.1


def task_1_3_create_x_y():
    df = (
        pd.read_csv("./data/train_data.csv")
        .drop(columns=["GeneticRisk", "ComorbidityIndex", "TreatmentResponse"])
        .dropna()
    )

    X = df[["Age", "Gender", "Stage", "TreatmentType"]]
    y = df[["SurvivalTime", "Censored"]]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    c_train = y_train[["Censored"]]
    c_test = y_test[["Censored"]]

    return X_train, X_test, y_train[["SurvivalTime"]], y_test[["SurvivalTime"]], c_train, c_test


X, X_test, y, y_test, c, c_test = task_1_3_create_x_y()


def gradient_cmse_lasso(omega):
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


def gradient_cmse_ridge(omega):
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


def grad_descent():
    def error_metric(y, y_hat, c):
        err = y - y_hat
        err = (1 - c) * err**2 + c * np.maximum(0, err) ** 2
        return np.mean(err)

    def grad_weight(i):
        return 0.001 / (i + 1)

    omega = np.array([1 for _ in range(len(X.iloc[0]) + 1)])

    for i in range(n_iter):
        omega = omega - grad_weight(i) * gradient_cmse_lasso(omega)  # * gradient_cmse_ridge(omega)

    print(f"Final Omega: {omega}")

    # Final test Results
    Y_pred = pd.DataFrame(columns=["SurvivalTime"])
    for _, x_row in enumerate(X_test.iloc):
        Y_pred.loc[len(Y_pred)] = (omega[0] + np.sum([x_row.iloc[j] * omega[j + 1] for j in range(len(x_row))]),)

    print(
        f"Test cMSE: {error_metric(y_test['SurvivalTime'].to_numpy(), Y_pred['SurvivalTime'].to_numpy(), c_test['Censored'].to_numpy())}"
    )

    return omega


def generate_submission(omega):
    X_sub = pd.read_csv("./data/test_data.csv").drop(
        columns=["id", "GeneticRisk", "ComorbidityIndex", "TreatmentResponse"]
    )
    Y_pred = pd.DataFrame(columns=["0"])
    for _, x_row in enumerate(X_sub.iloc):
        Y_pred.loc[len(Y_pred)] = (omega[0] + np.sum([x_row.iloc[j] * omega[j + 1] for j in range(len(x_row))]),)

    submission_name = "./data/cMSE-baseline-submission-02.csv"
    Y_pred.to_csv(submission_name, header=True, index_label="id")


omega = grad_descent()
generate_submission(omega)
