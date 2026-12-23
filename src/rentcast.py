"""Talks to the RentCast API without going over its free allowance.

RentCast charges for requests over 50 a month and never blocks them, so this
module does the blocking. Send every request through `get`.
"""

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY_FILE = ROOT / '.env'
KEY_NAME = 'RENTCAST_API_KEY'
CACHE_DIR = ROOT / 'src' / 'cache'
BASE_URL = 'https://api.rentcast.io/v1'

DAY = 24 * 60 * 60
REQUEST_LIMIT = 45
# RentCast's month starts on the sign-up date, which we don't know. Counting any
# 31 days in a row stays under the limit whenever it starts.
LIMIT_PERIOD = 31 * DAY
CACHE_LIFETIME = 7 * DAY


class RentCastError(Exception):
    pass


def read_key():
    key = os.environ.get(KEY_NAME, '')
    if not key and KEY_FILE.exists():
        for line in KEY_FILE.read_text(encoding='utf-8-sig').splitlines():
            name, _, value = line.partition('=')
            if name.strip() == KEY_NAME:
                key = value
    key = key.strip().strip('"\'')
    if not key:
        raise RentCastError(f'No API key. Add it after {KEY_NAME}= in {KEY_FILE}')
    return key


def recent_requests():
    """Return the times of requests made in the last 31 days."""
    path = CACHE_DIR / 'requests.json'
    if not path.exists():
        return []
    try:
        times = [float(when) for when in json.loads(path.read_text(encoding='utf-8'))]
    except (ValueError, TypeError) as error:
        # Starting again from zero could lead to charges.
        raise RentCastError(f'Cannot read the request count in {path}. Check your usage on RentCast first.') from error
    return [when for when in times if when > time.time() - LIMIT_PERIOD]


def requests_left():
    return max(0, REQUEST_LIMIT - len(recent_requests()))


def _count_request():
    times = recent_requests()
    if len(times) >= REQUEST_LIMIT:
        raise RentCastError(f'Stopped: {REQUEST_LIMIT} requests used in the last 31 days. More could cost money.')
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    temporary = CACHE_DIR / 'requests.tmp'
    temporary.write_text(json.dumps([*times, time.time()]), encoding='utf-8')
    temporary.replace(CACHE_DIR / 'requests.json')


def get(path, **parameters):
    """Return RentCast's answer, using a saved one if it is under a week old."""
    query = urllib.parse.urlencode(sorted(parameters.items()))
    saved = CACHE_DIR / f'{hashlib.sha256(f"{path}?{query}".encode()).hexdigest()[:24]}.json'
    if saved.exists() and time.time() - saved.stat().st_mtime < CACHE_LIFETIME:
        return json.loads(saved.read_text(encoding='utf-8'))

    request = urllib.request.Request(
        f'{BASE_URL}{path}?{query}', headers={'X-Api-Key': read_key(), 'Accept': 'application/json'}
    )
    # Counted before sending, so a crash or timeout can never hide a request.
    _count_request()
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            answer = json.loads(response.read())
    except urllib.error.HTTPError as error:
        reasons = {401: 'the API key was rejected', 404: 'nothing was found', 429: 'too many requests at once'}
        raise RentCastError(f'RentCast error {error.code}: {reasons.get(error.code, error.reason)}') from error
    except (OSError, ValueError) as error:
        raise RentCastError(f'Could not get an answer from RentCast: {error}') from error
    saved.write_text(json.dumps(answer), encoding='utf-8')
    return answer
