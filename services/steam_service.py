"""Small, validated client for Steam Storefront search and app details."""

import json
from typing import Any

import requests

from config import (
    STEAM_COUNTRY_CODE,
    STEAM_LANGUAGE,
    STEAM_REQUEST_TIMEOUT_SECONDS,
)

STORE_SEARCH_URL = "https://store.steampowered.com/api/storesearch/"
APP_DETAILS_URL = "https://store.steampowered.com/api/appdetails"
APP_REVIEWS_URL = (
    "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
)


class SteamServiceError(RuntimeError):
    """Raised when a Steam request fails or returns malformed data."""


def _request_json(
    endpoint: str,
    params: dict[str, Any],
    operation: str,
) -> Any:
    """Request and decode one Steam JSON response with a finite timeout."""
    try:
        response = requests.get(
            endpoint,
            params=params,
            timeout=STEAM_REQUEST_TIMEOUT_SECONDS,
        )
    except requests.Timeout as error:
        raise SteamServiceError(f"Steam {operation} request timed out.") from error
    except requests.ConnectionError as error:
        raise SteamServiceError(
            f"Could not connect to Steam for {operation}."
        ) from error
    except requests.RequestException as error:
        raise SteamServiceError(f"Steam {operation} request failed.") from error

    try:
        response.raise_for_status()
    except requests.HTTPError as error:
        status_code = getattr(response, "status_code", "unknown")
        raise SteamServiceError(
            f"Steam {operation} request failed with HTTP {status_code}."
        ) from error

    try:
        return response.json()
    except ValueError as error:
        raise SteamServiceError(
            f"Steam {operation} returned invalid JSON."
        ) from error


def _positive_app_id(value: Any) -> int | None:
    """Return a positive integer App ID when the value is valid."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and value.isdigit() and int(value) > 0:
        return int(value)
    return None


def _string_or_none(value: Any) -> str | None:
    """Return a trimmed non-empty string, or None for missing values."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _integer_or_none(value: Any) -> int | None:
    """Return an integer value without treating booleans as prices or scores."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _nonnegative_integer_or_none(value: Any) -> int | None:
    """Return a non-negative integer value."""
    integer = _integer_or_none(value)
    if integer is not None and integer >= 0:
        return integer
    return None


def _nonnegative_count(value: Any) -> int | None:
    """Return a valid non-negative Steam review count."""
    count = _integer_or_none(value)
    if count is not None and count >= 0:
        return count
    return None


def _normalise_names(value: Any) -> list[str]:
    """Extract names from Steam genre or category entries."""
    if not isinstance(value, list):
        return []

    names = []
    for item in value:
        name = _string_or_none(item.get("description")) if isinstance(item, dict) else None
        if name is None and isinstance(item, dict):
            name = _string_or_none(item.get("name"))
        elif isinstance(item, str):
            name = _string_or_none(item)
        if name is not None:
            names.append(name)
    return names


def _normalise_price_overview(value: Any) -> dict[str, Any] | None:
    """Keep Steam's currency, minor-unit prices, formatted prices, and discount."""
    if not isinstance(value, dict):
        return None

    return {
        "currency": _string_or_none(value.get("currency")),
        "initial": _nonnegative_integer_or_none(value.get("initial")),
        "final": _nonnegative_integer_or_none(value.get("final")),
        "initial_formatted": _string_or_none(value.get("initial_formatted")),
        "final_formatted": _string_or_none(value.get("final_formatted")),
        "discount_percent": _integer_or_none(value.get("discount_percent")),
    }


def _normalise_metacritic(value: Any) -> dict[str, Any] | None:
    """Keep the available Metacritic score and URL."""
    if not isinstance(value, dict):
        return None

    score = _integer_or_none(value.get("score"))
    url = _string_or_none(value.get("url"))
    if score is None and url is None:
        return None
    return {"score": score, "url": url}


def _normalise_game(data: dict[str, Any], requested_app_id: int) -> dict[str, Any]:
    """Convert Steam app details into a consistent structure."""
    price = _normalise_price_overview(data.get("price_overview"))
    is_free_value = data.get("is_free")
    is_free = is_free_value if isinstance(is_free_value, bool) else None
    price_verified_sgd = bool(
        price
        and price["currency"]
        and price["currency"].upper() == "SGD"
        and price["final"] is not None
    )

    if is_free is True and price is None:
        price_status = "free"
    elif price is None or price["final"] is None:
        price_status = "unavailable"
    elif price_verified_sgd:
        price_status = "verified_sgd"
    else:
        price_status = "unverified_currency"

    return {
        "name": _string_or_none(data.get("name")),
        "steam_appid": _positive_app_id(data.get("steam_appid")) or requested_app_id,
        "short_description": _string_or_none(data.get("short_description")),
        "genres": _normalise_names(data.get("genres")),
        "categories": _normalise_names(data.get("categories")),
        "header_image": _string_or_none(data.get("header_image")),
        "price_overview": price,
        "price_verified_sgd": price_verified_sgd,
        "price_status": price_status,
        "is_free": is_free,
        "metacritic": _normalise_metacritic(data.get("metacritic")),
    }


def search_games(search_term: str) -> list[dict[str, int | str]]:
    """Search Steam and return valid results containing App IDs and titles."""
    if not isinstance(search_term, str) or not search_term.strip():
        raise ValueError("Search term must be a non-empty string.")

    payload = _request_json(
        STORE_SEARCH_URL,
        {
            "term": search_term.strip(),
            "cc": STEAM_COUNTRY_CODE,
            "l": STEAM_LANGUAGE,
        },
        "search",
    )
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise SteamServiceError("Steam search returned malformed data.")

    results = []
    for item in payload["items"]:
        if not isinstance(item, dict):
            continue
        app_id = _positive_app_id(item.get("id", item.get("steam_appid")))
        title = _string_or_none(item.get("name"))
        if app_id is not None and title is not None:
            results.append({"steam_appid": app_id, "name": title})
    return results


def get_game_details(app_id: int) -> dict[str, Any] | None:
    """Return normalized details, or None when Steam marks the app unavailable."""
    normalized_app_id = _positive_app_id(app_id)
    if normalized_app_id is None:
        raise ValueError("App ID must be a positive integer.")

    payload = _request_json(
        APP_DETAILS_URL,
        {
            "appids": normalized_app_id,
            "cc": STEAM_COUNTRY_CODE,
            "l": STEAM_LANGUAGE,
        },
        "app details",
    )
    if not isinstance(payload, dict):
        raise SteamServiceError("Steam app details returned malformed data.")

    entry = payload.get(str(normalized_app_id))
    if entry is None:
        return None
    if not isinstance(entry, dict):
        raise SteamServiceError("Steam app details returned malformed data.")

    success = entry.get("success")
    if success is False:
        return None
    if success is not True:
        raise SteamServiceError("Steam app details omitted a valid success status.")

    data = entry.get("data")
    if not isinstance(data, dict):
        raise SteamServiceError("Steam app details returned malformed game data.")
    return _normalise_game(data, normalized_app_id)


def get_review_summary(app_id: int) -> dict[str, Any] | None:
    """Retrieve Steam user-review totals and quality for one App ID."""
    normalized_app_id = _positive_app_id(app_id)
    if normalized_app_id is None:
        raise ValueError("App ID must be a positive integer.")

    payload = _request_json(
        APP_REVIEWS_URL,
        {
            "input_json": json.dumps(
                {
                    "appid": normalized_app_id,
                    "filter": 0,
                    "languages": ["all"],
                    "review_type": 0,
                    "purchase_type": 1,
                    "num_per_page": 1,
                    "day_range": 0,
                },
                separators=(",", ":"),
            )
        },
        "review summary",
    )
    if not isinstance(payload, dict):
        raise SteamServiceError("Steam review summary returned malformed data.")

    response_data = payload.get("response")
    if not isinstance(response_data, dict):
        raise SteamServiceError("Steam review summary returned malformed data.")
    summary = response_data.get("query_summary")
    if not isinstance(summary, dict):
        return None

    review_score_desc = _string_or_none(summary.get("review_score_desc"))
    normalized = {
        "review_score_desc": review_score_desc,
        "total_positive": _nonnegative_count(summary.get("total_positive")),
        "total_negative": _nonnegative_count(summary.get("total_negative")),
        "total_reviews": _nonnegative_count(summary.get("total_reviews")),
    }
    if all(value is None for value in normalized.values()):
        return None
    return normalized
