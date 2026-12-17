"""Small, validated client for Steam Storefront search and app details."""

import json
import logging
from typing import Any

import requests

from config import (
    STEAM_COUNTRY_CODE,
    STEAM_LANGUAGE,
    STEAM_REQUEST_TIMEOUT_SECONDS,
)

logger = logging.getLogger(__name__)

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


def _diagnostic_text(value: Any, limit: int = 80) -> str | None:
    """Keep remote text bounded and single-line when used in debug logs."""
    if not isinstance(value, str):
        return None
    return " ".join(value.split())[:limit] or None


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
        "currency": (
            currency.upper()
            if (currency := _string_or_none(value.get("currency"))) is not None
            else None
        ),
        "initial": _nonnegative_integer_or_none(value.get("initial")),
        "final": _nonnegative_integer_or_none(value.get("final")),
        "initial_formatted": _string_or_none(value.get("initial_formatted")),
        "final_formatted": _string_or_none(value.get("final_formatted")),
        "discount_percent": _integer_or_none(value.get("discount_percent")),
    }


def _price_diagnostic(
    raw_price: Any,
    price: dict[str, Any] | None,
    is_free: bool | None,
) -> str:
    """Classify price metadata for safe filtering diagnostics."""
    if raw_price is None:
        return "explicit_free" if is_free is True else "missing_price"
    if not isinstance(raw_price, dict):
        return "malformed_price_overview"
    if "final" not in raw_price or raw_price.get("final") is None:
        return "missing_final"
    if price is None or price["final"] is None:
        return "malformed_final"
    raw_currency = raw_price.get("currency")
    if price["currency"] is None:
        return (
            "malformed_currency"
            if raw_currency is not None
            else "missing_currency"
        )
    if price["currency"] != "SGD":
        return "unexpected_currency"
    return "verified_sgd"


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
    raw_price = data.get("price_overview")
    price = _normalise_price_overview(raw_price)
    is_free_value = data.get("is_free")
    is_free = is_free_value if isinstance(is_free_value, bool) else None
    price_diagnostic = _price_diagnostic(
        raw_price,
        price,
        is_free,
    )
    price_verified_sgd = price_diagnostic == "verified_sgd"

    if price_diagnostic == "explicit_free":
        price_status = "free"
    elif price_diagnostic in {"missing_price", "missing_final"}:
        price_status = "unavailable"
    elif price_verified_sgd:
        price_status = "verified_sgd"
    elif price_diagnostic in {
        "malformed_price_overview",
        "malformed_final",
        "malformed_currency",
    }:
        price_status = "unavailable"
    else:
        price_status = "unverified_currency"

    game = {
        "name": _string_or_none(data.get("name")),
        "steam_appid": _positive_app_id(data.get("steam_appid")) or requested_app_id,
        "short_description": _string_or_none(data.get("short_description")),
        "genres": _normalise_names(data.get("genres")),
        "categories": _normalise_names(data.get("categories")),
        "header_image": _string_or_none(data.get("header_image")),
        "price_overview": price,
        "price_overview_present": raw_price is not None,
        "price_verified_sgd": price_verified_sgd,
        "price_status": price_status,
        "price_diagnostic": price_diagnostic,
        "is_free": is_free,
        "metacritic": _normalise_metacritic(data.get("metacritic")),
    }
    raw_final = raw_price.get("final") if isinstance(raw_price, dict) else None
    if isinstance(raw_final, bool):
        diagnostic_final = "<bool>"
    elif isinstance(raw_final, (int, float)):
        diagnostic_final = raw_final
    elif isinstance(raw_final, str):
        diagnostic_final = _diagnostic_text(raw_final, 32)
    elif raw_final is None:
        diagnostic_final = None
    else:
        diagnostic_final = f"<{type(raw_final).__name__}>"
    product_type = data.get("type")
    diagnostic_product_type = _diagnostic_text(product_type, 32)
    logger.debug(
        "Steam candidate price app_id=%s product_type=%s "
        "price_overview_present=%s currency=%s final_minor=%s "
        "formatted_final=%s verification=%s",
        game["steam_appid"],
        diagnostic_product_type,
        game["price_overview_present"],
        _diagnostic_text(price.get("currency"), 16) if price else None,
        diagnostic_final,
        _diagnostic_text(price.get("final_formatted")) if price else None,
        price_diagnostic,
    )
    return game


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


def get_game_details_with_outcome(app_id: int) -> tuple[dict[str, Any] | None, str]:
    """Return normalized details and a bounded status for pipeline diagnostics."""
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
        logger.debug(
            "Steam app details app_id=%s outcome=missing_entry",
            normalized_app_id,
        )
        return None, "missing_entry"
    if not isinstance(entry, dict):
        raise SteamServiceError("Steam app details returned malformed data.")

    success = entry.get("success")
    if success is False:
        logger.debug(
            "Steam app details app_id=%s outcome=unsuccessful",
            normalized_app_id,
        )
        return None, "unsuccessful"
    if success is not True:
        raise SteamServiceError("Steam app details omitted a valid success status.")

    data = entry.get("data")
    if not isinstance(data, dict):
        raise SteamServiceError("Steam app details returned malformed game data.")
    if data.get("type") != "game":
        product_type = data.get("type")
        logger.debug(
            "Steam app details app_id=%s product_type=%s outcome=non_game",
            normalized_app_id,
            _diagnostic_text(product_type, 32),
        )
        return None, "non_game"
    logger.debug(
        "Steam app details app_id=%s product_type=game "
        "response_success=true outcome=game",
        normalized_app_id,
    )
    return _normalise_game(data, normalized_app_id), "game"


def get_game_details(app_id: int) -> dict[str, Any] | None:
    """Return normalized game details, or None for unavailable non-games."""
    game, _ = get_game_details_with_outcome(app_id)
    return game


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
