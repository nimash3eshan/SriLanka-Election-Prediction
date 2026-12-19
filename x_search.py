"""Shared X search transport for the downloader and Streamlit."""
import os

import requests


def search_page(params):
    key = os.getenv("BLIPBIRD_API_KEY", "").strip()
    origin = "https://api.blipbird.com" if key else "https://api.twitterapi.io"
    key = key or os.getenv("TWITTER_API_IO_KEY", "").strip()
    if not key:
        raise requests.RequestException("Set BLIPBIRD_API_KEY or TWITTER_API_IO_KEY in .env")

    response = requests.get(
        origin + "/twitter/tweet/advanced_search",
        headers={"X-API-Key": key},
        params=params,
        timeout=30,
        allow_redirects=False,
    )
    if response.status_code == 410:
        raise requests.RequestException("X search service discontinued (HTTP 410). Check your provider configuration.")
    response.raise_for_status()
    if response.is_redirect:
        raise requests.RequestException("Unexpected redirect from X search")
    data = response.json()
    if (not isinstance(data, dict) or data.get("status") == "error"
            or data.get("error") or not isinstance(data.get("tweets"), list)):
        raise requests.RequestException("Invalid X search response")

    cursor = data.get("next_cursor") if data.get("has_next_page") else None
    if cursor == params.get("cursor"):
        cursor = None
    return data["tweets"], cursor
