import os
import sys
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from data_visualization import yyhat_plot
from utils.model_stats import cmse, cross_val_rmse, rmse

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from data_preprocessing import create_base_x_y
from sklearn.model_selection import GridSearchCV

X, y, c = create_base_x_y()

valid_indices = ~y.isna()
X = X[valid_indices]
y = y[valid_indices]
c = c[valid_indices]

def cat_boost():

    X_train, X_test, y_train, y_test, c_train, c_test = train_test_split(X, y, c, test_size=0.2)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", CatBoostRegressor(learning_rate=0.03, iterations=200, depth=1, min_data_in_leaf=1, verbose=0))
    ])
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
        'model__learning_rate': [0.01, 0.02, 0.03, 0.04],
        'model__iterations': [190, 1996, 1997, 1998, 1999, 200, 201, 202, 203, 204, 205, 210],
        'model__depth': [1, 2, 3],
        'model__min_data_in_leaf': [1, 2, 3, 4, 5]
    }

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", CatBoostRegressor(verbose=0))
    ])

    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
    grid_search.fit(X, y)

    print("Best parameters found: ", grid_search.best_params_)
    print("Best cross-validation score: ", -grid_search.best_score_)

    #return grid_search.best_params_

#find_best_params(X, y)

cat_boost()