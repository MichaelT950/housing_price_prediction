"""Shows what RentCast knows about an area, to compare with other listing sites."""

import argparse
import csv
import sys
from pathlib import Path

from rentcast import RentCastError, get, requests_left

OUTPUT_PATH = Path(__file__).resolve().parent / 'output' / 'rentcast_listings.csv'
MOST_RESULTS = 500
FIELDS = ['formattedAddress', 'price', 'bedrooms', 'bathrooms', 'squareFootage', 'lotSize', 'yearBuilt', 'daysOnMarket', 'mlsName']


def show_listings(args):
    if args.near:
        latitude, longitude = args.near
        where = {'latitude': latitude, 'longitude': longitude, 'radius': args.radius}
    else:
        where = {'zipCode': args.zip_code}
    listings = get('/listings/sale', propertyType='Multi-Family', status='Active', limit=MOST_RESULTS, **where)
    print(f'{len(listings)} buildings with 2 to 4 homes for sale')
    if len(listings) == MOST_RESULTS:
        print('That is the most one request returns, so there are probably more. Try a smaller area.')
    if not listings:
        return

    listings.sort(key=lambda home: home.get('price') or 0)
    print(f"\n{'Price':>12} {'Beds':>5} {'Sq ft':>7} {'Built':>6} {'Days':>5}  Address")
    for home in listings:
        price = f"${home['price']:,.0f}" if home.get('price') else '-'
        beds, size, built, days = (home.get(f) or '-' for f in ('bedrooms', 'squareFootage', 'yearBuilt', 'daysOnMarket'))
        print(f"{price:>12} {beds:>5} {size:>7} {built:>6} {days:>5}  {home.get('formattedAddress', '-')}")

    print('\nHow often each detail is filled in:')
    for field in FIELDS[1:-1]:
        print(f'  {field:<14} {sum(home.get(field) is not None for home in listings) / len(listings):.0%}')

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(listings)
    print(f'\nSaved to {OUTPUT_PATH}')


def show_rents(args):
    rental = get('/markets', zipCode=args.zip_code, dataType='Rental').get('rentalData') or {}
    sizes = rental.get('dataByBedrooms') or []
    if not sizes:
        print(f'No rents by number of bedrooms for {args.zip_code}')
        return
    print(f"Rents in {args.zip_code}, updated {str(rental.get('lastUpdatedDate', 'unknown'))[:10]}\n")
    print(f"{'Beds':>5} {'Median':>9} {'Average':>9} {'Listings':>9}")
    for size in sorted(sizes, key=lambda s: s.get('bedrooms') or 0):
        median, average = (f'${size[f]:,.0f}' if size.get(f) else '-' for f in ('medianRent', 'averageRent'))
        print(f"{size.get('bedrooms', '-'):>5} {median:>9} {average:>9} {size.get('totalListings', '-'):>9}")


def location(text):
    try:
        latitude, longitude = (float(part) for part in text.split(','))
    except ValueError:
        raise argparse.ArgumentTypeError('use LATITUDE,LONGITUDE') from None
    return latitude, longitude


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    listings = commands.add_parser('listings', help='2 to 4 family buildings for sale (1 request)')
    area = listings.add_mutually_exclusive_group(required=True)
    area.add_argument('--zip-code')
    area.add_argument('--near', type=location, metavar='LAT,LON', help='write as --near=LAT,LON')
    listings.add_argument('--radius', type=float, default=2, help='miles around --near (default 2)')
    listings.set_defaults(run=show_listings)
    rents = commands.add_parser('rents', help='typical rents in a ZIP code (1 request)')
    rents.add_argument('--zip-code', required=True)
    rents.set_defaults(run=show_rents)
    commands.add_parser('usage', help='show requests left (free)').set_defaults(run=lambda args: None)
    args = parser.parse_args()

    try:
        args.run(args)
        print(f'\n{requests_left()} requests left before our own limit')
    except RentCastError as error:
        sys.exit(f'Error: {error}')


if __name__ == '__main__':
    main()
