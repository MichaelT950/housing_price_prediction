# housing_price_prediction
Estimate the price of one- to four-family buildings in New York City, and work out what
a home would cost to live in while renting out part of it.

Techniques: Linear Regression, Random Forest Regression.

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
python src/predict.py --area 1800 --lot-area 2500 --homes 2 --age 95 --zip-code 10314
```

## Data
`src/data/nyc_sales.csv` holds a year of real sales from the
[NYC Department of Finance](https://data.cityofnewyork.us/d/usep-8jbt). Get the latest with:
```
python src/fetch_nyc_sales.py
```
It keeps one- to four-family buildings without shops. It drops $0 transfers, sales covering
several lots, and prices under $100,000 or outside $150 to $3,000 per square foot, because
many of those are not ordinary sales. That also removes a few genuine sales, so the scores
don't cover unusually cheap or expensive buildings.

It has no room counts, condition, rents or current listings, and doesn't cover Long Island.

## Accuracy
Measured by 5-fold cross-validation on 18,180 sales from December 2025 to November 2026:

| Model | Typical error | Within 20% | R² |
|---|---|---|---|
| Linear regression | 14.7% | 63% | 0.715 |
| Random forest | 14.9% | 62% | 0.756 |

Both models learn the logarithm of price. "Typical error" is the median.

## Phone price check
`web/index.html` estimates prices in the browser, with no Python or server.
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

## Current listings and rents (trial)
Uses [RentCast](https://www.rentcast.io/api), which allows 50 free requests a month and then
charges for each one. `src/rentcast.py` stops at 45 in any 31 days, counting only requests
made from this folder. Answers are saved for a week, so repeating a search is free.

Put your key in a file called `.env` in the main folder. Git ignores it.
```
RENTCAST_API_KEY=your-key
```
Each of the first two commands uses one request:
```
python src/check_rentcast.py listings --zip-code 10314
python src/check_rentcast.py rents --zip-code 10314
python src/check_rentcast.py usage
```
Test the spending limit, without using any requests:
```
python -m unittest discover tests
```

## Data schema
Defined and enforced in `src/schema.py`. Every column is required, with no missing values.
Extra columns are ignored.

| Column | Type | Rule | Meaning |
|---|---|---|---|
| `area` | decimal | at least 1 | Size of the whole building in square feet |
| `lot_area` | decimal | at least 1 | Size of the land in square feet |
| `homes` | whole number | 1 to 4 | Number of homes in the building |
| `age` | whole number | at least 0 | Years since it was built |
| `zip_code` | text | exactly five digits | Location; text so leading zeros are kept |
| `price` | decimal | at least 1 | Price in US dollars (what the model predicts) |

To add another source, write a function in `src/dataset.py` that fetches the rows, renames
the fields to the columns above, and returns `validate(data)`.
