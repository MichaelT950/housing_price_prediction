"""Writes the made-up dataset used until real data is available.

Prices come from a simple formula plus random noise, so model scores on this
data say nothing about real houses.
"""

import numpy as np
import polars as pl

from dataset import DUMMY_DATA_PATH
from schema import validate

ROWS = 500
SEED = 42

# Unassigned ZIP codes, so nobody mistakes these for real places.
PRICE_BY_ZIP = {
    '00001': -60_000,
    '00002': -20_000,
    '00003': 0,
    '00004': 45_000,
    '00005': 120_000,
}


def generate(rows=ROWS, seed=SEED):
    rng = np.random.default_rng(seed)
    area = rng.normal(1700, 500, rows).clip(600, 4000).round()
    rooms = (area / 400 + rng.normal(0, 0.8, rows)).round().clip(1, 10).astype(int)
    age = rng.integers(0, 81, rows)
    zip_code = rng.choice(list(PRICE_BY_ZIP), rows)

    price = (
        80_000
        + 150 * area
        + 8_000 * rooms
        - 900 * age
        + np.array([PRICE_BY_ZIP[z] for z in zip_code])
        + rng.normal(0, 25_000, rows)
    ).clip(50_000).round(-2)

    return validate(pl.DataFrame({
        'area': area,
        'rooms': rooms,
        'age': age,
        'zip_code': zip_code.tolist(),
        'price': price,
    }))


if __name__ == '__main__':
    DUMMY_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    generate().write_csv(DUMMY_DATA_PATH, float_precision=0)
    print(f'Wrote {ROWS} rows to {DUMMY_DATA_PATH}')
