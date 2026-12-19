import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

import extract_tweets
from x_search import search_page


class SearchTests(unittest.TestCase):
    @patch.dict(os.environ, {"BLIPBIRD_API_KEY": "new", "TWITTER_API_IO_KEY": "old"}, clear=True)
    @patch("extract_tweets.time.sleep")
    @patch("x_search.requests.get")
    def test_incremental_csv_stops_on_repeated_cursor(self, get, sleep):
        get.return_value.is_redirect = False
        get.return_value.json.side_effect = [
            {"tweets": [{"id": value, "text": "post"}], "has_next_page": True, "next_cursor": "a+b="}
            for value in ("11", "12")
        ]
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "test.csv"
            with patch.object(extract_tweets, "OUTPUT_FILENAME", str(output)):
                extract_tweets.main()
            self.assertEqual(len(output.read_text().splitlines()), 3)
        self.assertEqual(get.call_count, 2)
        self.assertEqual(get.call_args.args[0], "https://api.blipbird.com/twitter/tweet/advanced_search")
        self.assertEqual(get.call_args.kwargs["headers"]["X-API-Key"], "new")
        self.assertFalse(get.call_args.kwargs["allow_redirects"])
        self.assertEqual(get.call_args.kwargs["params"]["cursor"], "a+b=")

    @patch.dict(os.environ, {"TWITTER_API_IO_KEY": "old"}, clear=True)
    @patch("x_search.requests.get")
    def test_legacy_410_does_not_forward_credentials(self, get):
        get.return_value.status_code = 410
        with self.assertRaisesRegex(requests.RequestException, "410"):
            search_page({})
        get.assert_called_once()
        self.assertTrue(get.call_args.args[0].startswith("https://api.twitterapi.io/"))
        self.assertEqual(get.call_args.kwargs["headers"]["X-API-Key"], "old")

    @patch.dict(os.environ, {}, clear=True)
    @patch("x_search.requests.get")
    def test_no_key_makes_no_request(self, get):
        with self.assertRaisesRegex(requests.RequestException, "BLIPBIRD_API_KEY"):
            search_page({})
        get.assert_not_called()
