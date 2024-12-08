from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
import xgboost as xgb
from xgboost import XGBClassifier, XGBRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error

from utils.data_preprocessing import create_x_y_c
from utils.model_stats import metrics_table


def xgboost():
    X_train, y_train, c_train = create_x_y_c("train_split.csv", filter_missing_label=True)

    imp = SimpleImputer(strategy="mean")
    scaler = StandardScaler()
    regressor = XGBRegressor()

    model = make_pipeline(imp, scaler, regressor)

    result = metrics_table("xgboost", model, X_train.to_numpy(), y_train.to_numpy(), c_train.to_numpy())
    print(result)


xgboost()
