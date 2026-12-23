"""Copies the linear model's numbers into the phone page, web/index.html.

The page does the prediction itself, so it needs no Python and no server. It
always uses linear regression, even if main.py saved a different model.
"""

import json
import re
from pathlib import Path

from dataset import load_csv
from model import build_models, cross_validate_model
from schema import FEATURES, NUMERIC_FEATURES, TARGET

PAGE_PATH = Path(__file__).resolve().parent.parent / 'web' / 'index.html'
MODEL_BLOCK = re.compile(r'(<script type="application/json" id="model">).*?(</script>)', re.DOTALL)


def export_model(data):
    X, y = data.select(FEATURES), data[TARGET].to_numpy()
    pipeline = build_models()['Linear Regression']
    rmse, _ = cross_validate_model(pipeline, X, y)
    pipeline.fit(X, y)

    encoder, regressor = pipeline[0], pipeline[-1]
    weights = regressor.coef_.tolist()
    split = len(NUMERIC_FEATURES)
    zip_codes = encoder.named_transformers_['categorical'].categories_[0]
    return {
        'rows': len(data),
        'rmse': float(rmse.mean()),
        'intercept': float(regressor.intercept_),
        'coefficients': dict(zip(NUMERIC_FEATURES, weights[:split], strict=True)),
        'zip_codes': dict(zip(map(str, zip_codes), weights[split:], strict=True)),
        'ranges': {name: [int(data[name].min()), int(data[name].max())] for name in NUMERIC_FEATURES},
    }


if __name__ == '__main__':
    model_json = json.dumps(export_model(load_csv()), indent=2)
    page, replaced = MODEL_BLOCK.subn(
        lambda match: f'{match[1]}\n{model_json}\n{match[2]}', PAGE_PATH.read_text(encoding='utf-8')
    )
    if replaced != 1:
        raise SystemExit(f'Expected one model block in {PAGE_PATH}, found {replaced}')
    PAGE_PATH.write_text(page, encoding='utf-8', newline='\n')
    print(f'Updated {PAGE_PATH}')
