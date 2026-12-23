"""Downloads the last 12 months of NYC property sales and keeps usable 1-4 family sales.

Source: NYC Department of Finance, "NYC Citywide Rolling Calendar Sales".
https://data.cityofnewyork.us/d/usep-8jbt
"""

import io
import urllib.parse
import urllib.request

import polars as pl

from dataset import SALES_PATH
from schema import SCHEMA, validate

URL = 'https://data.cityofnewyork.us/resource/usep-8jbt.csv'
ROW_LIMIT = 500_000
COLUMNS = [
    'borough', 'block', 'zip_code', 'residential_units', 'commercial_units', 'land_square_feet',
    'gross_square_feet', 'year_built', 'building_class_at_time_of', 'sale_price', 'sale_date',
]

# Family transfers, token prices and data errors are recorded as sales. These limits
# remove them, at the cost of dropping a few genuine very cheap or very dear sales.
MIN_PRICE = 100_000
PRICE_PER_SQFT = (150, 3000)


def download():
    query = urllib.parse.urlencode({'$select': ','.join(COLUMNS), '$order': ':id', '$limit': ROW_LIMIT})
    with urllib.request.urlopen(f'{URL}?{query}', timeout=120) as response:
        raw = pl.read_csv(io.BytesIO(response.read()), infer_schema=False)
    if len(raw) >= ROW_LIMIT:
        raise RuntimeError(f'Got {len(raw)} rows, the most requested, so some may be missing')
    return raw


def number(column):
    return pl.col(column).str.replace_all(',', '').cast(pl.Float64, strict=False)


def clean(raw):
    """Return usable sales matching the schema, plus `sale_date`."""
    sales = raw.select(
        'borough', 'block', 'zip_code',
        area=number('gross_square_feet'),
        lot_area=number('land_square_feet'),
        homes=number('residential_units'),
        shops=number('commercial_units').fill_null(0),
        year_built=number('year_built'),
        building_class=pl.col('building_class_at_time_of'),
        price=number('sale_price'),
        sale_date=pl.col('sale_date').str.slice(0, 10),
    )
    steps = {
        # A: one-family, B: two-family, C0: three-family, C3: four-family.
        '1-4 family homes without shops': pl.col('homes').is_between(1, 4)
            & pl.col('building_class').str.contains('^(A|B|C0|C3)') & (pl.col('shops') == 0),
        'sold for money': pl.col('price') > 0,
        'size, lot and year known': (pl.col('area') > 0) & (pl.col('lot_area') > 0) & (pl.col('year_built') > 1700),
        # One price covering several lots appears once per lot.
        'sold on their own': pl.len().over('borough', 'block', 'sale_date', 'price') == 1,
        'plausible price': (pl.col('price') >= MIN_PRICE)
            & (pl.col('price') / pl.col('area')).is_between(*PRICE_PER_SQFT),
    }
    print(f'{len(sales):>7,} sales downloaded')
    for name, keep in steps.items():
        sales = sales.filter(keep)
        print(f'{len(sales):>7,} {name}')

    sale_year = pl.col('sale_date').str.slice(0, 4).cast(pl.Int64)
    sales = sales.with_columns(age=(sale_year - pl.col('year_built')).clip(lower_bound=0))
    return validate(sales).with_columns(sales['sale_date']).sort('sale_date', *SCHEMA)


if __name__ == '__main__':
    sales = clean(download())
    SALES_PATH.parent.mkdir(parents=True, exist_ok=True)
    sales.write_csv(SALES_PATH, float_precision=0)
    print(f"Saved sales from {sales['sale_date'].min()} to {sales['sale_date'].max()} to {SALES_PATH}")
