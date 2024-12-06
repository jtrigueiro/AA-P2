import os
import sys
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from data_visualization import yyhat_plot
from utils.model_stats import cmse, cross_val_rmse, rmse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.data_preprocessing import create_base_x_y
from sklearn.model_selection import GridSearchCV

X, y, c = create_base_x_y()

valid_indices = ~y.isna()
X = X[valid_indices]
y = y[valid_indices]
c = c[valid_indices]


def decision_trees():

    X_train, X_test, y_train, y_test, c_train, c_test = train_test_split(X, y, c, test_size=0.2)

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", DecisionTreeRegressor(max_depth=31, min_samples_split=20, min_samples_leaf=2)),
        ]
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # Stats
    rmse(y_test, y_pred, "Test")
    cross_val_rmse(model, X_train, y_train)
    cmse(y_test, y_pred, c_test)

    # Generate yy_hat plot (true values vs predicted values)
    yyhat_plot(y_test, y_pred)


def find_best_params(X, y):
    param_grid = {
        "model__max_depth": [None, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "model__min_samples_split": [2, 5, 10, 12, 14, 16, 17, 18, 19, 20],
        "model__min_samples_leaf": [1, 2, 3, 4],
    }

    model = Pipeline([("scaler", StandardScaler()), ("model", DecisionTreeRegressor())])

    grid_search = GridSearchCV(model, param_grid, cv=5, scoring="neg_mean_squared_error", n_jobs=-1)
    grid_search.fit(X, y)

    print("Best parameters found: ", grid_search.best_params_)
    print("Best cross-validation score: ", -grid_search.best_score_)

    # return grid_search.best_params_


def find_best_params_v2(X, y):
    X_train, X_test, y_train, y_test, c_train, c_test = train_test_split(
        X, y, c, test_size=0.2, shuffle=False, random_state=0, stratify=None
    )
    best_cmse = 1000
    best_model = None
    print("Finding best parameters...")
    # max_depth
    for i in range(25, 60):
        # min_samples_split
        for j in range(20, 60):
            # min_samples_leaf
            for k in range(1, 6):
                model = Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("model", DecisionTreeRegressor(max_depth=i, min_samples_split=j, min_samples_leaf=k)),
                    ]
                )
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                cmse_value = cmse(y_test, y_pred, c_test, False)
                if cmse_value < best_cmse:
                    best_cmse = cmse_value
                    best_model = (
                        "max_depth: " + str(i) + " min_samples_split: " + str(j) + " min_samples_leaf: " + str(k)
                    )

    print("Best parameters found: ", best_model)
    print("Best cmse score: ", best_cmse)


# find_best_params(X, y)
# find_best_params_v2(X, y)
decision_trees()
