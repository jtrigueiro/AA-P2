from catboost import CatBoostRegressor
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from utils.data_visualization import yyhat_plot
from utils.model_stats import cmse, cross_val_cmse, cross_val_rmse, metrics_table, rmse
from utils.data_preprocessing import create_base_x_y, create_x_y_c
from sklearn.model_selection import GridSearchCV


# ===== Models =====
def decision_tree(max_depth, min_samples_split, min_samples_leaf, should_plot=False):
    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing_label=True)
    X_test, y_test, _ = create_x_y_c("val_split.csv", filter_missing_label=True)

    scaler = StandardScaler()
    regressor = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
    )
    model = make_pipeline(scaler, regressor)

    # Stats
    score = cross_val_cmse(model, X_train.to_numpy(), y_train.to_numpy(), c_train.to_numpy(), splits=10, verbose=False)

    # Generate yy_hat plot (true values vs predicted values)
    if should_plot:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        yyhat_plot(y_test, y_pred)

    return score


def hist_gradient_boosting(learning_rate, iterations, depth, should_plot=False):
    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing_label=True)
    X_test, y_test, _ = create_x_y_c("val_split.csv", filter_missing_label=True)

    scaler = StandardScaler()
    regressor = HistGradientBoostingRegressor(
        learning_rate=learning_rate,
        max_iter=iterations,
        max_depth=depth,
    )
    model = make_pipeline(scaler, regressor)

    # Stats
    score = cross_val_cmse(model, X_train.to_numpy(), y_train.to_numpy(), c_train.to_numpy(), splits=10, verbose=False)

    # Generate yy_hat plot (true values vs predicted values)
    if should_plot:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        yyhat_plot(y_test, y_pred)

    return score


def cat_boost(learning_rate, iterations, depth, should_plot=False):
    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing_label=True)
    X_test, y_test, _ = create_x_y_c("val_split.csv", filter_missing_label=True)

    scaler = StandardScaler()
    regressor = CatBoostRegressor(
        learning_rate=learning_rate,
        iterations=iterations,
        depth=depth,
        verbose=0,
    )
    model = make_pipeline(scaler, regressor)

    # Stats
    score = cross_val_cmse(model, X_train.to_numpy(), y_train.to_numpy(), c_train.to_numpy(), splits=10, verbose=False)

    # Generate yy_hat plot (true values vs predicted values)
    if should_plot:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        yyhat_plot(y_test, y_pred)

    return score


# ===== Searchers =====
def find_best_params_cat_hist(model_func):
    learning_rates = [0.01, 0.02, 0.03, 0.04]
    iterations = range(180, 220)
    depths = range(1, 5)

    best_cmse = 1000
    best_model = None
    print("Finding best parameters...")
    for l in learning_rates:
        for i in iterations:
            for d in depths:
                score = model_func(l, i, d)
                print(f"l: {l}, i: {i}, d: {d} -> score: {score}")
                if score < best_cmse:
                    best_cmse = score
                    best_model = (
                        "model_learning_rate: " + str(l) + " model_iterations: " + str(i) + " model_depth: " + str(d)
                    )

    print("Best parameters found: ", best_model)
    print("Best cmse score: ", best_cmse)


def find_best_params_tree():
    depths = range(25, 60)
    samples_splits = range(20, 60)
    samples_leaf = range(1, 6)

    best_cmse = 1000
    best_model = None
    print("Finding best parameters...")
    for d in depths:
        for s in samples_splits:
            for l in samples_leaf:
                score = decision_tree(d, s, l)
                print(f"d: {d}, s: {s}, l: {l} -> score: {score}")
                if score < best_cmse:
                    best_cmse = score
                    best_model = (
                        "max_depth: " + str(d) + " min_samples_split: " + str(s) + " min_samples_leaf: " + str(l)
                    )

    print("Best parameters found: ", best_model)
    print("Best cmse score: ", best_cmse)


# ===== Stats Generation =====
def generate_metrics():
    regressors = {
        "decision_tree": DecisionTreeRegressor(
            max_depth=43,
            min_samples_split=32,
            min_samples_leaf=2,
        ),
        "hist_grad": HistGradientBoostingRegressor(
            learning_rate=0.02,
            max_iter=200,
            max_depth=2,
        ),
        "cat_boost": CatBoostRegressor(
            learning_rate=0.03,
            iterations=201,
            depth=1,
            verbose=0,
        ),
    }

    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing_label=True)
    ov_results = pd.DataFrame()
    for name, r in regressors.items():
        model = make_pipeline(StandardScaler(), r)
        results = metrics_table(name, model, X_train.to_numpy(), y_train.to_numpy(), c_train.to_numpy())
        ov_results = pd.concat([ov_results, results], axis=0)

    print(ov_results)


# find_best_params_cat_hist(cat_boost)
# find_best_params_cat_hist(hist_gradient_boosting)
# find_best_params_tree()

# decision_tree(43, 32, 2, should_plot=True)
# hist_gradient_boosting(0.02, 200, 2, should_plot=True)
# cat_boost(0.03, 201, 1, should_plot=True)

# generate_metrics()
