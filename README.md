# housing_price_prediction
Predict house prices from area, number of rooms, age and location.

Techniques: Linear Regression, Random Forest Regression.

> The included data is **made up**. Until it is replaced with real data, the
> scores and predictions say nothing about real houses.

## Setup
```
pip install -r requirements.txt
```

## Usage
Compare the models, save the best one, and save plots to `src/output/`:
```
python src/main.py
```
Add `--show` to open the plots in windows, or `--data path/to/file.csv` to use other data.

Predict one price (run `main.py` first):
```
python src/predict.py --area 1500 --rooms 4 --age 10 --zip-code 00003
```

Or from Python:
```python
from model import predict_price
predict_price(area=1500, rooms=4, age=10, zip_code='00003')
```

## Phone demo
`web/index.html` predicts prices in the browser, with no Python or server.
After changing the data, refresh its numbers with:
```
python src/export_web.py
```

## House hack calculator
`web/deal.html` is for buying a one- to four-family home in New York City or on Long
Island, living in part of it and renting out the rest. It shows the net monthly cost,
cash to close, highest workable offer and a stress test. It doesn't use the price model.

The loan limits, tax rates and insurance rates are constants at the top of its script.
Loan limits change every January.

## Data schema
Defined and enforced in `src/schema.py`. Every column is required, with no missing values.
Extra columns are ignored.

| Column | Type | Rule | Meaning |
|---|---|---|---|
| `area` | decimal | at least 1 | Living area in square feet |
| `rooms` | whole number | at least 1 | Number of rooms |
| `age` | whole number | at least 0 | Years since the house was built |
| `zip_code` | text | exactly five digits | Location; text so leading zeros are kept |
| `price` | decimal | at least 1 | Price in US dollars (what the model predicts) |

### Adding an API later
Add a function to `src/dataset.py` that fetches listings, renames the fields to the
columns above, and returns `validate(data)`. The models don't need to change.

### Dummy data
`src/data/dummy_houses.csv` is written by `python src/generate_dummy_data.py`.
Its ZIP codes (`00001` to `00005`) are deliberately not real ones.
