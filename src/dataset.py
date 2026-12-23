"""Loads housing data.

To add an API later, write a function that fetches the listings, renames the
fields to match `schema.SCHEMA`, and returns `validate(data)`.
"""

from pathlib import Path

import polars as pl

from schema import SCHEMA, validate

DUMMY_DATA_PATH = Path(__file__).resolve().parent / 'data' / 'dummy_houses.csv'


def load_csv(path=DUMMY_DATA_PATH):
    # Read as text so ZIP codes keep leading zeros; validate() sets the real types.
    return validate(pl.read_csv(path, infer_schema=False), tuple(SCHEMA))
