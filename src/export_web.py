"""Copies the linear model's numbers into the phone page, web/index.html.

The page does the prediction itself, so it needs no Python and no server. It
always uses linear regression, even if main.py saved a different model.
"""

import json
import re
from pathlib import Path

import numpy as np
import polars as pl

from dataset import SALES_PATH, load_csv
from model import LINEAR, build_models, predict_unseen, score
from schema import FEATURES, TARGET

PAGE_PATH = Path(__file__).resolve().parent.parent / 'web' / 'index.html'
MODEL_BLOCK = re.compile(r'(<script type="application/json" id="model">).*?(</script>)', re.DOTALL)


def export_model(data):
    X, y = data.select(FEATURES), data[TARGET].to_numpy()
    model = build_models()[LINEAR]
    predictions = predict_unseen(model, X, y)
    # Eight in ten homes sold for between these multiples of the estimate.
    low, high = np.quantile(y / predictions, [0.1, 0.9])

    model.fit(X, y)
    encoder, regressor = model.regressor_[0], model.regressor_[-1]
    homes, zip_codes = encoder.named_transformers_['category'].categories_
    weights = iter(regressor.coef_.tolist())
    sales = dict(data.group_by('zip_code').agg(pl.len()).iter_rows())
    exported = {
        'rows': len(data),
        'typical_error': round(score(y, predictions)['typical_error'], 4),
        'range': [round(float(low), 4), round(float(high), 4)],
        'intercept': float(regressor.intercept_),
        'log_area': next(weights),
        'log_lot_area': next(weights),
        'age': next(weights),
        'homes': {str(count): next(weights) for count in homes},
        # ZIP code: [weight, number of sales]
        'zip_codes': {str(code): [round(next(weights), 6), sales[code]] for code in zip_codes},
    }
    assert next(weights, None) is None, 'The model has inputs the page does not know about'
    return exported


if __name__ == '__main__':
    exported = export_model(load_csv())
    dates = pl.read_csv(SALES_PATH)['sale_date']
    exported['dates'] = [dates.min(), dates.max()]
    page, replaced = MODEL_BLOCK.subn(
        lambda match: f'{match[1]}\n{json.dumps(exported)}\n{match[2]}', PAGE_PATH.read_text(encoding='utf-8')
    )
    if replaced != 1:
        raise SystemExit(f'Expected one model block in {PAGE_PATH}, found {replaced}')
    PAGE_PATH.write_text(page, encoding='utf-8', newline='\n')
    print(f'Updated {PAGE_PATH}')
