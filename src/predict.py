"""Predicts the price of one building from the command line."""

import argparse
import sys

from model import predict_price

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--area', type=float, required=True, help='size of the whole building in square feet')
    parser.add_argument('--lot-area', type=float, required=True, help='size of the land in square feet')
    parser.add_argument('--homes', type=int, required=True, help='number of homes in the building, 1 to 4')
    parser.add_argument('--age', type=int, required=True, help='years since it was built')
    parser.add_argument('--zip-code', required=True, help='five-digit ZIP code')
    args = parser.parse_args()

    try:
        price = predict_price(args.area, args.lot_area, args.homes, args.age, args.zip_code)
    except (ValueError, FileNotFoundError) as error:
        sys.exit(f'Error: {error}')
    print(f'Predicted price: ${price:,.0f}')
