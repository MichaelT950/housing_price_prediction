"""Checks the RentCast spending limit. Uses a fake server, so it costs nothing."""

import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import rentcast


class FakeRentCast(BaseHTTPRequestHandler):
    hits = 0
    status = 200

    def do_GET(self):
        FakeRentCast.hits += 1
        self.send_response(FakeRentCast.status)
        self.end_headers()
        self.wfile.write(json.dumps({'key': self.headers['X-Api-Key']}).encode())

    def log_message(self, *args):
        pass


class RentCastTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.server = HTTPServer(('127.0.0.1', 0), FakeRentCast)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        FakeRentCast.hits, FakeRentCast.status = 0, 200
        (self.folder / '.env').write_text('RENTCAST_API_KEY="test-key"\n')
        for patch in (
            mock.patch.object(rentcast, 'CACHE_DIR', self.folder / 'cache'),
            mock.patch.object(rentcast, 'KEY_FILE', self.folder / '.env'),
            mock.patch.object(rentcast, 'BASE_URL', f'http://127.0.0.1:{self.server.server_port}'),
            mock.patch.dict('os.environ', {rentcast.KEY_NAME: ''}),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def set_requests(self, times):
        (self.folder / 'cache').mkdir(exist_ok=True)
        (self.folder / 'cache' / 'requests.json').write_text(json.dumps(times))

    def test_sends_key_and_reuses_saved_answer(self):
        self.assertEqual(rentcast.get('/x', a=1), {'key': 'test-key'})
        rentcast.get('/x', a=1)
        self.assertEqual(FakeRentCast.hits, 1)
        self.assertEqual(rentcast.requests_left(), rentcast.REQUEST_LIMIT - 1)

    def test_stops_at_the_limit(self):
        self.set_requests([time.time()] * (rentcast.REQUEST_LIMIT - 1))
        rentcast.get('/x', a=1)
        with self.assertRaisesRegex(rentcast.RentCastError, 'Stopped'):
            rentcast.get('/x', a=2)
        self.assertEqual(FakeRentCast.hits, 1)

    def test_only_old_requests_stop_counting(self):
        now = time.time()
        self.set_requests([now - 32 * rentcast.DAY] * 40 + [now - 30 * rentcast.DAY] * 5)
        self.assertEqual(rentcast.requests_left(), rentcast.REQUEST_LIMIT - 5)

    def test_failed_requests_count_and_are_not_saved(self):
        FakeRentCast.status = 401
        for _ in range(2):
            with self.assertRaisesRegex(rentcast.RentCastError, 'key was rejected'):
                rentcast.get('/x', a=1)
        self.assertEqual(rentcast.requests_left(), rentcast.REQUEST_LIMIT - 2)

    def test_damaged_count_blocks_requests(self):
        (self.folder / 'cache').mkdir()
        (self.folder / 'cache' / 'requests.json').write_text('broken')
        with self.assertRaises(rentcast.RentCastError):
            rentcast.get('/x', a=1)
        self.assertEqual(FakeRentCast.hits, 0)

    def test_missing_key_uses_no_request(self):
        (self.folder / '.env').write_text('RENTCAST_API_KEY=\n')
        with self.assertRaisesRegex(rentcast.RentCastError, 'No API key'):
            rentcast.get('/x', a=1)
        self.assertEqual(rentcast.requests_left(), rentcast.REQUEST_LIMIT)


if __name__ == '__main__':
    unittest.main()
