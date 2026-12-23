"""Defines, evaluates, saves and uses the price models."""

from pathlib import Path

import joblib
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from schema import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, validate

MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'price_model.joblib'
RANDOM_STATE = 42
FOLDS = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def build_models():
    regressors = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
    }
    return {name: make_pipeline(_encoder(), regressor) for name, regressor in regressors.items()}


def _encoder():
    # 'ignore' lets cross-validation cope with a ZIP code that only appears in the
    # test fold. predict_price() rejects unknown ZIP codes itself.
    return ColumnTransformer([
        ('numeric', 'passthrough', NUMERIC_FEATURES),
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_FEATURES),
    ])


def cross_validate_model(model, X, y):
    """Return per-fold RMSE and R² arrays."""
    scores = cross_validate(model, X, y, cv=FOLDS, scoring=('neg_root_mean_squared_error', 'r2'))
    return -scores['test_neg_root_mean_squared_error'], scores['test_r2']


def save_model(name, model, X, path=MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    known_zip_codes = sorted(X['zip_code'].unique().to_list())
    joblib.dump({'name': name, 'model': model, 'zip_codes': known_zip_codes}, path)


def load_model(path=MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(f'No saved model at {path}. Run src/main.py first.')
    return joblib.load(path)


def predict_price(area, rooms, age, zip_code, saved=None):
    """Predict the price in US dollars of one house.

    Pass the result of load_model() as `saved` to avoid reloading it every call.
    """
    house = validate(
        pl.DataFrame({'area': [area], 'rooms': [rooms], 'age': [age], 'zip_code': [zip_code]}),
        FEATURES,
    )
    saved = saved or load_model()
    if zip_code not in saved['zip_codes']:
        raise ValueError(
            f"The model has no data for ZIP code {zip_code}. Known: {', '.join(saved['zip_codes'])}"
        )
    return float(saved['model'].predict(house)[0])
