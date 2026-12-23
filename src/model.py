"""Defines, evaluates, saves and uses the price models."""

from pathlib import Path

import joblib
import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, TargetEncoder

from schema import FEATURES, validate

MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'price_model.joblib'
RANDOM_STATE = 42
FOLDS = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

LINEAR = 'Linear Regression'
FOREST = 'Random Forest'


def build_models():
    # Both learn the logarithm of price, so being 10% out counts the same on a
    # cheap house as on an expensive one.
    linear = make_pipeline(
        ColumnTransformer([
            ('log', FunctionTransformer(np.log), ['area', 'lot_area']),
            ('age', 'passthrough', ['age']),
            # 'ignore' covers a ZIP code that only appears in a test fold.
            # predict_price() rejects unknown ZIP codes itself.
            ('category', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['homes', 'zip_code']),
        ]),
        # Ridge keeps ZIP codes with only a few sales from taking extreme values.
        Ridge(alpha=1),
    )
    forest = make_pipeline(
        ColumnTransformer([
            ('number', 'passthrough', [name for name in FEATURES if name != 'zip_code']),
            ('zip_code', TargetEncoder(target_type='continuous', cv=FOLDS), ['zip_code']),
        ]),
        RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=4),
    )
    return {
        name: TransformedTargetRegressor(pipeline, func=np.log, inverse_func=np.exp)
        for name, pipeline in {LINEAR: linear, FOREST: forest}.items()
    }


def predict_unseen(model, X, y):
    """Predict every house using a model that was not trained on it."""
    return cross_val_predict(model, X, y, cv=FOLDS)


def score(y, predictions):
    error = np.abs(predictions / y - 1)
    return {
        'typical_error': float(np.median(error)),
        'within_20_percent': float((error <= 0.2).mean()),
        'r2': float(r2_score(y, predictions)),
    }


def save_model(name, model, X, path=MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    known_zip_codes = sorted(X['zip_code'].unique().to_list())
    joblib.dump({'name': name, 'model': model, 'zip_codes': known_zip_codes}, path)


def load_model(path=MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(f'No saved model at {path}. Run src/main.py first.')
    return joblib.load(path)


def predict_price(area, lot_area, homes, age, zip_code, saved=None):
    """Predict the price in US dollars of one building.

    Pass the result of load_model() as `saved` to avoid reloading it every call.
    """
    house = validate(
        pl.DataFrame({'area': [area], 'lot_area': [lot_area], 'homes': [homes], 'age': [age], 'zip_code': [zip_code]}),
        FEATURES,
    )
    saved = saved or load_model()
    if zip_code not in saved['zip_codes']:
        raise ValueError(f'The model has no sales in ZIP code {zip_code}')
    return float(saved['model'].predict(house)[0])
