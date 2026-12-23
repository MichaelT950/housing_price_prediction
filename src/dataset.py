"""Loads housing data.

To add another source, write a function that fetches the rows, renames the
fields to match `schema.SCHEMA`, and returns `validate(data)`.
"""

from pathlib import Path

import polars as pl

from schema import SCHEMA, validate

SALES_PATH = Path(__file__).resolve().parent / 'data' / 'nyc_sales.csv'


def load_csv(path=SALES_PATH):
    # Read as text so ZIP codes keep leading zeros; validate() sets the real types.
    return validate(pl.read_csv(path, infer_schema=False), tuple(SCHEMA))
