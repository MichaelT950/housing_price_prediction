"""The shape of the housing data.

Every data source (NYC's sales records today, listings later) must produce a table that
passes `validate`. Nothing else in the project depends on where rows come from.
"""

from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class Column:
    dtype: type[pl.DataType]
    description: str
    minimum: float | None = None
    maximum: float | None = None
    pattern: str | None = None


SCHEMA = {
    'area': Column(pl.Float64, 'Size of the whole building in square feet', minimum=1),
    'lot_area': Column(pl.Float64, 'Size of the land in square feet', minimum=1),
    'homes': Column(pl.Int64, 'Number of homes in the building', minimum=1, maximum=4),
    'age': Column(pl.Int64, 'Years since the house was built', minimum=0),
    # Text, not a number: "02139" must keep its leading zero.
    'zip_code': Column(pl.String, 'Five-digit ZIP code', pattern=r'^[0-9]{5}$'),
    'price': Column(pl.Float64, 'Price in US dollars', minimum=1),
}

TARGET = 'price'
FEATURES = ['area', 'lot_area', 'homes', 'age', 'zip_code']


def validate(data, columns=tuple(SCHEMA)):
    """Return `data` with exactly `columns`, correctly typed, or raise ValueError.

    Extra columns are dropped. Pass `columns=FEATURES` for rows without a price.
    """
    missing = [name for name in columns if name not in data.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if data.is_empty():
        raise ValueError('The data has no rows')

    checked = []
    for name in columns:
        rule = SCHEMA[name]
        original = data[name]
        try:
            values = original.cast(rule.dtype)
        except pl.exceptions.PolarsError as error:
            raise ValueError(f"Column '{name}' must be {rule.dtype.__name__}: {error}") from error

        # Casting a float to an integer silently drops the fraction.
        if rule.dtype == pl.Int64 and original.dtype.is_float() and (original != values).any():
            raise ValueError(f"Column '{name}' must contain whole numbers")
        if values.has_nulls():
            raise ValueError(f"Column '{name}' has {values.null_count()} missing value(s)")
        if rule.dtype == pl.Float64 and not values.is_finite().all():
            raise ValueError(f"Column '{name}' has values that are not finite numbers")
        if rule.minimum is not None and values.min() < rule.minimum:
            raise ValueError(f"Column '{name}' must be at least {rule.minimum}, found {values.min()}")
        if rule.maximum is not None and values.max() > rule.maximum:
            raise ValueError(f"Column '{name}' must be at most {rule.maximum}, found {values.max()}")
        if rule.pattern is not None and not values.str.contains(rule.pattern).all():
            raise ValueError(f"Column '{name}' has invalid values; expected: {rule.description}")
        checked.append(values)

    return pl.DataFrame(checked)
