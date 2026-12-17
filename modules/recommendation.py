"""Deterministic Steam game eligibility checks and explainable ranking."""

import logging
import re
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from math import sqrt
from typing import Any

logger = logging.getLogger(__name__)

MINIMUM_REVIEW_COUNT_FOR_RATING = 20
NORMAL_REVIEW_COUNT_FOR_RATING = 100
DIVERSITY_SCORE_GAP = 0.15
RECENT_RECOMMENDATION_PENALTY = 0.03
RANKING_WEIGHTS = {
    "gameplay_preferences": 0.35,
    "genre_reference_similarity": 0.30,
    "steam_review_quality": 0.20,
    "target_price_suitability": 0.15,
}
REVIEW_QUALITY_RANK_WEIGHT = 0.75
REVIEW_CONFIDENCE_WEIGHT = 0.25
_DIVERSITY_CATEGORY_EXCLUSIONS = {
    "full controller support",
    "multi player",
    "remote play together",
    "remote play on phone",
    "remote play on tablet",
    "remote play on tv",
    "single player",
    "steam achievements",
    "steam trading cards",
}

STEAM_REVIEW_QUALITY_RANKS = {
    "overwhelmingly negative": 0,
    "very negative": 1,
    "negative": 2,
    "mostly negative": 3,
    "mixed": 4,
    "mostly positive": 5,
    "positive": 6,
    "very positive": 7,
    "overwhelmingly positive": 8,
}


def _preferences_as_mapping(preferences: Any) -> Mapping[str, Any]:
    """Return preference fields from a mapping or Pydantic-style model."""
    if isinstance(preferences, Mapping):
        return preferences
    model_dump = getattr(preferences, "model_dump", None)
    if callable(model_dump):
        values = model_dump()
        if isinstance(values, Mapping):
            return values
    raise ValueError("Preferences must be a mapping or validated preference model.")


def _string_list(value: Any, field_name: str) -> list[str]:
    """Validate a preference field containing strings."""
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{field_name} must be a list of strings.")
    return [item.strip() for item in value if item.strip()]


def _price_decimal(value: Any, field_name: str) -> Decimal | None:
    """Validate an optional non-negative finite price value."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a non-negative number.")
    try:
        price = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field_name} must be a non-negative number.") from None
    if not price.is_finite() or price < 0:
        raise ValueError(f"{field_name} must be a non-negative number.")
    return price


def _read_preferences(preferences: Any) -> dict[str, Any]:
    """Validate the preference values used by eligibility and ranking."""
    values = _preferences_as_mapping(preferences)
    minimum_price = _price_decimal(values.get("minimum_price"), "Minimum price")
    maximum_value = values.get("maximum_price")
    if maximum_value is None:
        maximum_value = values.get("maximum_budget", values.get("max_budget"))
    maximum_price = _price_decimal(maximum_value, "Maximum price")
    target_price = _price_decimal(values.get("target_price"), "Target price")
    currency = values.get("currency")
    if any(
        price is not None
        for price in (minimum_price, maximum_price, target_price)
    ) and currency != "SGD":
        raise ValueError("Price constraints must use SGD.")
    if (
        minimum_price is not None
        and maximum_price is not None
        and minimum_price > maximum_price
    ):
        raise ValueError("Minimum price cannot exceed maximum price.")
    if (
        target_price is not None
        and (
            (minimum_price is not None and target_price < minimum_price)
            or (maximum_price is not None and target_price > maximum_price)
        )
    ):
        raise ValueError("Target price must be within the stated price range.")

    single_player = values.get("single_player_preference")
    if single_player is not None and not isinstance(single_player, bool):
        raise ValueError("Single-player preference must be true, false, or None.")
    supports_both_modes = values.get("supports_both_player_modes", False)
    if not isinstance(supports_both_modes, bool):
        raise ValueError("supports_both_player_modes must be true or false.")

    review_quality = values.get("minimum_review_quality")
    if review_quality is not None:
        if not isinstance(review_quality, str):
            raise ValueError("Minimum review quality must be a Steam review label.")
        review_quality = " ".join(review_quality.casefold().split())
        if review_quality in {"high", "high ratings", "highly rated"}:
            review_quality = "very positive"
        if review_quality not in STEAM_REVIEW_QUALITY_RANKS:
            raise ValueError("Minimum review quality must be a Steam review label.")
        review_quality = review_quality.title()

    minimum_review_count = values.get("minimum_review_count")
    if minimum_review_count is not None and (
        isinstance(minimum_review_count, bool)
        or not isinstance(minimum_review_count, int)
        or minimum_review_count < 0
    ):
        raise ValueError("Minimum review count must be a non-negative integer.")

    return {
        "reference_games": _string_list(
            values.get("reference_games", []),
            "reference_games",
        ),
        "genres": _string_list(values.get("genres", []), "genres"),
        "gameplay_preferences": _string_list(
            values.get("gameplay_preferences", []),
            "gameplay_preferences",
        ),
        "excluded_features": _string_list(
            values.get("excluded_features", []),
            "excluded_features",
        ),
        "multiplayer_preferences": _string_list(
            values.get("multiplayer_preferences", []),
            "multiplayer_preferences",
        ),
        "supports_both_player_modes": supports_both_modes,
        "minimum_price": minimum_price,
        "maximum_price": maximum_price,
        "max_budget": maximum_price,
        "target_price": target_price,
        "minimum_review_quality": review_quality,
        "minimum_review_count": minimum_review_count,
        "single_player_preference": single_player,
    }


def _normalise_text(value: str) -> str:
    """Normalize punctuation and spacing for predictable text comparisons."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.casefold()).split())


def _contains_phrase(text: str, phrase: str) -> bool:
    """Match a normalized phrase, including common hyphen/spacing variants."""
    normalized_text = _normalise_text(text)
    normalized_phrase = _normalise_text(phrase)
    if not normalized_text or not normalized_phrase:
        return False
    if f" {normalized_phrase} " in f" {normalized_text} ":
        return True

    compact_text = normalized_text.replace(" ", "")
    compact_phrase = normalized_phrase.replace(" ", "")
    return len(compact_phrase) >= 5 and compact_phrase in compact_text


def find_preference_conflicts(preferences: Any) -> list[str]:
    """Report direct contradictions without rejecting or mutating preferences."""
    values = _preferences_as_mapping(preferences)
    minimum_price = _price_decimal(values.get("minimum_price"), "Minimum price")
    maximum_value = values.get("maximum_price")
    if maximum_value is None:
        maximum_value = values.get("maximum_budget", values.get("max_budget"))
    maximum_price = _price_decimal(maximum_value, "Maximum price")
    target_price = _price_decimal(values.get("target_price"), "Target price")
    conflicts = []

    if any(
        price is not None
        for price in (minimum_price, maximum_price, target_price)
    ):
        currency = values.get("currency")
        if currency != "SGD":
            conflicts.append(
                "Price constraints need an explicit SGD currency before Steam "
                "prices can be checked."
            )
    if (
        minimum_price is not None
        and maximum_price is not None
        and minimum_price > maximum_price
    ):
        conflicts.append(
            f"Minimum price S${minimum_price:.2f} exceeds maximum price "
            f"S${maximum_price:.2f}."
        )
    if target_price is not None:
        if minimum_price is not None and target_price < minimum_price:
            conflicts.append(
                f"Target price S${target_price:.2f} is below the stated "
                f"minimum S${minimum_price:.2f}."
            )
        if maximum_price is not None and target_price > maximum_price:
            conflicts.append(
                f"Target price S${target_price:.2f} exceeds the stated "
                f"maximum S${maximum_price:.2f}."
            )

    single_player = values.get("single_player_preference")
    multiplayer_preferences = _string_list(
        values.get("multiplayer_preferences", []),
        "multiplayer_preferences",
    )
    if (
        single_player is True
        and multiplayer_preferences
        and values.get("supports_both_player_modes") is not True
    ):
        conflicts.append(
            "Single-player and multiplayer are both requested. Clarify whether "
            "you want a game supporting both modes or only one mode."
        )

    positive_preferences = (
        _string_list(values.get("genres", []), "genres")
        + _string_list(
            values.get("gameplay_preferences", []),
            "gameplay_preferences",
        )
        + multiplayer_preferences
    )
    excluded = _string_list(
        values.get("excluded_features", []),
        "excluded_features",
    )
    positive_normalized = {_normalise_text(value) for value in positive_preferences}
    for feature in excluded:
        if _normalise_text(feature) in positive_normalized:
            conflicts.append(
                f"'{feature}' is both requested and excluded."
            )
    return conflicts


def _metadata_strings(game: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Collect trusted searchable metadata and Steam's genre/category labels."""
    genres = game.get("genres")
    categories = game.get("categories")
    genre_names = genres if isinstance(genres, list) else []
    category_names = categories if isinstance(categories, list) else []
    genre_names = [value for value in genre_names if isinstance(value, str)]
    category_names = [value for value in category_names if isinstance(value, str)]

    searchable = genre_names + category_names
    for field in ("name", "short_description"):
        value = game.get(field)
        if isinstance(value, str) and value.strip():
            searchable.append(value)
    return searchable, category_names


def _explicit_sgd_price(game: Mapping[str, Any]) -> int | None:
    """Return a verified non-negative SGD final price in minor units."""
    if game.get("price_verified_sgd") is not True:
        return None
    price = game.get("price_overview")
    if not isinstance(price, Mapping) or price.get("currency") != "SGD":
        return None
    final_price = price.get("final")
    if isinstance(final_price, bool) or not isinstance(final_price, int):
        return None
    if final_price < 0:
        return None
    return final_price


def _has_explicit_free_price(game: Mapping[str, Any]) -> bool:
    """Recognize only Steam's explicit free flag when no price overview exists."""
    return (
        game.get("is_free") is True
        and game.get("price_overview") is None
        and game.get("price_diagnostic") in {None, "explicit_free"}
    )


def _price_diagnostic_for_candidate(game: Mapping[str, Any]) -> str:
    """Classify normalized price data without treating unknown values as free."""
    if _explicit_sgd_price(game) is not None:
        return "verified_sgd"
    if _has_explicit_free_price(game):
        return "explicit_free"

    diagnostic = game.get("price_diagnostic")
    if isinstance(diagnostic, str) and diagnostic in {
        "missing_price",
        "missing_final",
        "missing_currency",
        "unexpected_currency",
        "malformed_price_overview",
        "malformed_final",
        "malformed_currency",
    }:
        return diagnostic

    price = game.get("price_overview")
    if price is None:
        return "missing_price"
    if not isinstance(price, Mapping):
        return "malformed_price_overview"
    if "final" not in price or price.get("final") is None:
        return "missing_final"
    final_price = price.get("final")
    if (
        isinstance(final_price, bool)
        or not isinstance(final_price, int)
        or final_price < 0
    ):
        return "malformed_final"
    currency = price.get("currency")
    if not isinstance(currency, str) or not currency.strip():
        return "missing_currency"
    if currency.upper() != "SGD":
        return "unexpected_currency"
    return "verification_flag_mismatch"


def _log_candidate_outcome(
    game: Mapping[str, Any],
    outcome: str,
    reasons: list[str] | None = None,
) -> None:
    """Write bounded, sanitized price diagnostics without titles or user text."""
    price = game.get("price_overview")
    has_price = (
        game.get("price_overview_present") is True
        or isinstance(price, Mapping)
    )
    final_price = price.get("final") if isinstance(price, Mapping) else None
    if isinstance(final_price, bool):
        final_price = "<bool>"
    elif final_price is not None and not isinstance(final_price, int):
        final_price = f"<{type(final_price).__name__}>"
    formatted = price.get("final_formatted") if isinstance(price, Mapping) else None
    if isinstance(formatted, str):
        formatted = " ".join(formatted.split())[:80]
    else:
        formatted = None
    currency = price.get("currency") if isinstance(price, Mapping) else None
    if isinstance(currency, str):
        currency = " ".join(currency.split())[:16]
    else:
        currency = None

    reason_codes = []
    for reason in reasons or []:
        normalized = reason.casefold()
        if "exceeds maximum price" in normalized:
            reason_codes.append("over_budget")
        elif "below minimum price" in normalized:
            reason_codes.append("below_minimum")
        elif "review" in normalized:
            reason_codes.append("review_filter")
        elif "excluded" in normalized:
            reason_codes.append("excluded_feature")
        elif "player" in normalized:
            reason_codes.append("player_mode_filter")
        else:
            reason_codes.append("other_hard_filter")

    logger.debug(
        "Recommendation candidate app_id=%s product_type=game "
        "price_overview_present=%s currency=%s final_minor=%s "
        "formatted_final=%s verification=%s outcome=%s rejection_reason=%s",
        game.get("steam_appid"),
        has_price,
        currency,
        final_price,
        formatted,
        _price_diagnostic_for_candidate(game),
        outcome,
        ",".join(reason_codes) or "none",
    )


def _is_within_price_constraints(
    game: Mapping[str, Any],
    minimum_price: Decimal | None,
    maximum_price: Decimal | None,
) -> bool:
    """Check inclusive SGD price bounds using only verified Steam prices."""
    if minimum_price is None and maximum_price is None:
        return True
    price = _explicit_sgd_price(game)
    if price is None:
        if not _has_explicit_free_price(game):
            return False
        price = 0
    amount = Decimal(price) / 100
    return (
        (minimum_price is None or amount >= minimum_price)
        and (maximum_price is None or amount <= maximum_price)
    )


def _exclusion_matches(
    excluded_features: list[str],
    searchable_metadata: list[str],
) -> list[str]:
    """Find explicit excluded features stated in the retrieved game metadata."""
    matched = []
    for feature in excluded_features:
        if any(_contains_phrase(metadata, feature) for metadata in searchable_metadata):
            matched.append(feature)
    return matched


def _rank_game(
    game: Mapping[str, Any],
    preferences: Mapping[str, Any],
) -> dict[str, Any]:
    """Score evidence using normalized, documented recommendation dimensions.

    Gameplay, Steam genre/reference, and Steam review quality use 35%, 30%,
    and 20% of the available non-price weight. Review quality combines Steam's
    descriptor rank with its positive-vote Wilson confidence. Verified
    target-price proximity uses at most 15% when present. Unavailable
    dimensions are omitted.
    """
    searchable, categories = _metadata_strings(game)
    genre_names = game.get("genres")
    genre_names = (
        [value for value in genre_names if isinstance(value, str)]
        if isinstance(genre_names, list)
        else []
    )
    requested_genres = preferences["genres"]
    genre_scores = []
    reasons = []

    if requested_genres and genre_names:
        matched_genres = [
            requested_genre
            for requested_genre in requested_genres
            if any(
                _contains_phrase(genre, requested_genre)
                or _contains_phrase(requested_genre, genre)
                for genre in genre_names
            )
        ]
        genre_scores.append(len(matched_genres) / len(requested_genres))
        for requested_genre in matched_genres:
            reasons.append(f"Genre match: {requested_genre}")

    game_name = game.get("name")
    reference_titles = preferences.get("reference_games", [])
    exact_reference_match = (
        isinstance(game_name, str)
        and any(
            _normalise_text(game_name) == _normalise_text(reference_title)
            for reference_title in reference_titles
        )
    )
    if exact_reference_match:
        genre_scores.append(1.0)
        reasons.append("Steam title matches a named reference game")

    gameplay_preferences = preferences["gameplay_preferences"]
    gameplay_matches = []
    for gameplay_preference in gameplay_preferences:
        if any(_contains_phrase(metadata, gameplay_preference) for metadata in searchable):
            gameplay_matches.append(gameplay_preference)
            reasons.append(f"Metadata mentions: {gameplay_preference}")

    gameplay_score = (
        len(gameplay_matches) / len(gameplay_preferences)
        if gameplay_preferences and searchable
        else None
    )
    genre_reference_score = max(genre_scores) if genre_scores else None

    single_player_preference = preferences["single_player_preference"]
    single_player_categories = any(
        _contains_phrase(category, "single-player") for category in categories
    )
    multiplayer_categories = any(
        _contains_phrase(category, "multi-player") for category in categories
    )
    multiplayer_preferences = preferences["multiplayer_preferences"]
    matched_multiplayer_preferences = [
        requested_mode
        for requested_mode in multiplayer_preferences
        if any(
            _contains_phrase(category, requested_mode)
            for category in categories
        )
    ]
    for requested_mode in matched_multiplayer_preferences:
        reasons.append(f"Steam categories confirm: {requested_mode}")

    if single_player_preference is not None:
        if single_player_preference and single_player_categories:
            reasons.append("Steam categories list single-player")
        elif not single_player_preference and multiplayer_categories:
            reasons.append("Steam categories list multi-player")

    result = dict(game)
    result["match_reasons"] = reasons
    result["multiplayer_match"] = (
        "confirmed"
        if matched_multiplayer_preferences
        else "unknown" if multiplayer_preferences else "not_requested"
    )
    if single_player_preference and not single_player_categories:
        result["single_player_match"] = "unknown"
    elif single_player_preference:
        result["single_player_match"] = "confirmed"
    elif single_player_preference is False and multiplayer_categories:
        result["single_player_match"] = "confirmed_multiplayer"
    elif single_player_preference is False:
        result["single_player_match"] = "unknown"
    else:
        result["single_player_match"] = "not_requested"

    review_evidence = _review_evidence(game)
    review_score = None
    if (
        review_evidence["quality_rank"] is not None
        and review_evidence["positive_percentage"] is not None
    ):
        review_score = (
            REVIEW_QUALITY_RANK_WEIGHT * review_evidence["quality_rank"] / 8
            + REVIEW_CONFIDENCE_WEIGHT * review_evidence["wilson_lower_bound"]
        )

    target_price_score = None
    target_price = preferences["target_price"]
    if target_price is not None:
        verified_price = _explicit_sgd_price(game)
        if verified_price is not None:
            price_sgd = Decimal(verified_price) / 100
        elif _has_explicit_free_price(game):
            price_sgd = Decimal(0)
        else:
            price_sgd = None
        if price_sgd is not None:
            scale = max(
                preferences["minimum_price"] or Decimal(0),
                preferences["maximum_price"] or Decimal(0),
                target_price,
                Decimal(1),
            )
            target_price_score = max(
                0.0,
                1.0 - float(abs(price_sgd - target_price) / scale),
            )

    components = {
        "gameplay_preferences": gameplay_score,
        "genre_reference_similarity": genre_reference_score,
        "steam_review_quality": review_score,
        "target_price_suitability": target_price_score,
    }
    non_price_dimensions = [
        (name, value)
        for name, value in components.items()
        if name != "target_price_suitability" and value is not None
    ]
    available_weight = sum(RANKING_WEIGHTS[name] for name, _ in non_price_dimensions)
    if available_weight:
        relevance_score = sum(
            RANKING_WEIGHTS[name] * value
            for name, value in non_price_dimensions
        ) / available_weight
        if target_price_score is None:
            score = relevance_score
        else:
            price_weight = RANKING_WEIGHTS["target_price_suitability"]
            score = (1 - price_weight) * relevance_score + price_weight * target_price_score
    elif target_price_score is not None:
        relevance_score = None
        score = target_price_score
    else:
        relevance_score = None
        score = 0.0

    result["recommendation_score"] = round(score, 6)
    result["relevance_score"] = (
        round(relevance_score, 6)
        if relevance_score is not None
        else None
    )
    result["ranking_components"] = components
    result["ranking_weights"] = dict(RANKING_WEIGHTS)
    result["steam_positive_percentage"] = review_evidence["positive_percentage"]
    result["steam_review_confidence"] = review_evidence["wilson_lower_bound"]
    result["steam_review_quality_rank"] = review_evidence["quality_rank"]
    review_count = review_evidence["total_reviews"]
    if (
        preferences["minimum_review_quality"] is not None
        and isinstance(review_count, int)
        and MINIMUM_REVIEW_COUNT_FOR_RATING <= review_count
        < NORMAL_REVIEW_COUNT_FOR_RATING
    ):
        result["review_sample_warning"] = (
            "Limited review sample: fewer than 100 Steam reviews."
        )
    return result


def _review_evidence(game: Mapping[str, Any]) -> dict[str, Any]:
    """Derive rating and confidence metrics only from complete Steam review data."""
    summary = game.get("steam_reviews")
    if not isinstance(summary, Mapping):
        return {
            "quality_rank": None,
            "total_reviews": None,
            "positive_percentage": None,
            "wilson_lower_bound": None,
        }

    description = summary.get("review_score_desc")
    quality_rank = (
        STEAM_REVIEW_QUALITY_RANKS.get(description.casefold())
        if isinstance(description, str)
        else None
    )
    positive = summary.get("total_positive")
    negative = summary.get("total_negative")
    total = summary.get("total_reviews")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in (positive, negative, total)
    ):
        return {
            "quality_rank": quality_rank,
            "total_reviews": (
                total
                if isinstance(total, int)
                and not isinstance(total, bool)
                and total >= 0
                else None
            ),
            "positive_percentage": None,
            "wilson_lower_bound": None,
        }

    votes = positive + negative
    if votes == 0 or votes != total:
        positive_percentage = None
        confidence = None
    else:
        positive_percentage = positive / votes * 100
        proportion = positive / votes
        z_score = 1.96
        denominator = 1 + z_score**2 / votes
        center = proportion + z_score**2 / (2 * votes)
        margin = z_score * sqrt(
            (proportion * (1 - proportion) + z_score**2 / (4 * votes)) / votes
        )
        confidence = (center - margin) / denominator

    return {
        "quality_rank": quality_rank,
        "total_reviews": total,
        "positive_percentage": positive_percentage,
        "wilson_lower_bound": confidence,
    }


def _sort_ranked(
    games: list[dict[str, Any]],
    *,
    previously_recommended_app_ids: set[int],
) -> list[dict[str, Any]]:
    """Sort by relevance, lightly deprioritizing recently shown games."""
    def sort_key(game: Mapping[str, Any]) -> tuple[Any, ...]:
        """Return a deterministic relevance-first sort key."""
        app_id = game.get("steam_appid")
        quality_rank = game.get("steam_review_quality_rank")
        confidence = game.get("steam_review_confidence")
        positive_percentage = game.get("steam_positive_percentage")
        review_count = game.get("steam_reviews")
        review_count = (
            review_count.get("total_reviews")
            if isinstance(review_count, Mapping)
            else None
        )
        previously_recommended = (
            isinstance(app_id, int)
            and not isinstance(app_id, bool)
            and app_id in previously_recommended_app_ids
        )
        adjusted_score = game["recommendation_score"] - (
            RECENT_RECOMMENDATION_PENALTY if previously_recommended else 0
        )
        return (
            -adjusted_score,
            -game["recommendation_score"],
            previously_recommended,
            -(quality_rank if isinstance(quality_rank, int) else -1),
            -(confidence if isinstance(confidence, (int, float)) else -1),
            -(
                positive_percentage
                if isinstance(positive_percentage, (int, float))
                else -1
            ),
            -(review_count if isinstance(review_count, int) else -1),
            str(game.get("name") or "").casefold(),
            str(app_id or ""),
        )

    return sorted(games, key=sort_key)


def _diversity_signature(game: Mapping[str, Any]) -> frozenset[str]:
    """Build a Steam metadata signature without generic platform features."""
    signature = set()
    for field in ("genres", "categories"):
        values = game.get(field)
        if not isinstance(values, list):
            continue
        signature.update(
            normalized
            for value in values
            if isinstance(value, str)
            and (normalized := _normalise_text(value))
            and normalized not in _DIVERSITY_CATEGORY_EXCLUSIONS
        )
    return frozenset(signature)


def _is_redundant_by_metadata(
    candidate: Mapping[str, Any],
    selected: list[Mapping[str, Any]],
) -> bool:
    """Avoid near-identical genre/category profiles when metadata is available."""
    candidate_signature = _diversity_signature(candidate)
    for selected_game in selected:
        selected_signature = _diversity_signature(selected_game)
        if not candidate_signature and not selected_signature:
            return True
        if candidate_signature and selected_signature:
            similarity = len(candidate_signature & selected_signature) / len(
                candidate_signature | selected_signature
            )
            if similarity >= 0.8:
                return True
    return False


def _select_diverse_games(
    ranked_games: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Greedily select distinct metadata profiles without large relevance loss."""
    selected = []
    if not ranked_games:
        return selected
    best_relevance = ranked_games[0].get("relevance_score")
    for game in ranked_games:
        relevance_score = game.get("relevance_score")
        if (
            isinstance(best_relevance, (int, float))
            and isinstance(relevance_score, (int, float))
            and best_relevance - relevance_score > DIVERSITY_SCORE_GAP
        ):
            break
        if _is_redundant_by_metadata(game, selected):
            continue
        selected.append(game)
        if len(selected) == limit:
            break
    return selected


def _candidate_counts(
    preferences: Mapping[str, Any],
    games: list[dict[str, Any]],
) -> dict[str, int]:
    """Count price-constraint and review stages independently of ranking."""
    minimum_price = preferences["minimum_price"]
    maximum_price = preferences["maximum_price"]
    candidate_games = [
        game
        for game in games
        if isinstance(game, Mapping)
    ]
    price_diagnostics = [
        _price_diagnostic_for_candidate(game)
        for game in candidate_games
    ]
    within_price_constraints = [
        game
        for game in candidate_games
        if _is_within_price_constraints(
            game,
            minimum_price,
            maximum_price,
        )
    ]
    verified_prices = [
        _explicit_sgd_price(game)
        for game in candidate_games
    ]
    review_summaries = [
        game
        for game in within_price_constraints
        if isinstance(game.get("steam_reviews"), Mapping)
    ]
    evidence = [(game, _review_evidence(game)) for game in review_summaries]
    review_data_available = [
        (game, item)
        for game, item in evidence
        if item["quality_rank"] is not None
        and item["positive_percentage"] is not None
    ]
    required_count = preferences["minimum_review_count"] or 0
    if preferences["minimum_review_quality"] is not None:
        required_count = max(required_count, MINIMUM_REVIEW_COUNT_FOR_RATING)
    review_count_eligible = [
        (game, item)
        for game, item in review_data_available
        if item["total_reviews"] is not None
        and item["total_reviews"] >= required_count
    ]
    quality_rank = (
        STEAM_REVIEW_QUALITY_RANKS[
            preferences["minimum_review_quality"].casefold()
        ]
        if preferences["minimum_review_quality"] is not None
        else None
    )
    meets_quality = [
        (game, item)
        for game, item in review_count_eligible
        if quality_rank is not None and item["quality_rank"] >= quality_rank
    ]
    over_budget = sum(
        1
        for price in verified_prices
        if price is not None
        and maximum_price is not None
        and Decimal(price) / Decimal(100) > maximum_price
    )
    below_minimum = sum(
        1
        for price in verified_prices
        if price is not None
        and minimum_price is not None
        and Decimal(price) / Decimal(100) < minimum_price
    )
    return {
        "discovered": len(games),
        "price_overviews": sum(
            1
            for game in candidate_games
            if game.get("price_overview_present") is True
            or isinstance(game.get("price_overview"), Mapping)
        ),
        "verified_sgd_prices": price_diagnostics.count("verified_sgd"),
        "missing_prices": sum(
            diagnostic in {"missing_price", "missing_final"}
            for diagnostic in price_diagnostics
        ),
        "missing_price_currencies": price_diagnostics.count("missing_currency"),
        "unexpected_currencies": price_diagnostics.count("unexpected_currency"),
        "malformed_price_data": sum(
            diagnostic.startswith("malformed_")
            for diagnostic in price_diagnostics
        ),
        "explicit_free_prices": price_diagnostics.count("explicit_free"),
        "verified_price_over_budget": over_budget,
        "verified_price_below_minimum": below_minimum,
        "within_budget": len(within_price_constraints),
        "within_price_constraints": len(within_price_constraints),
        "review_summaries": len(review_summaries),
        "review_data_available": len(review_data_available),
        "review_count_eligible": len(review_count_eligible),
        "meets_quality_threshold": len(meets_quality),
    }


def _deduplicate_app_ids(games: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first record for each valid App ID and preserve invalid records."""
    seen_app_ids = set()
    unique_games = []
    for game in games:
        if not isinstance(game, Mapping):
            unique_games.append(game)
            continue
        app_id = game.get("steam_appid")
        if isinstance(app_id, int) and not isinstance(app_id, bool) and app_id > 0:
            if app_id in seen_app_ids:
                continue
            seen_app_ids.add(app_id)
        unique_games.append(game)
    return unique_games


def recommend_games(
    preferences: Any,
    games: list[dict[str, Any]],
    limit: int = 5,
    *,
    previously_recommended_app_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Filter and rank games, separating prices that cannot prove eligibility.

    When minimum or maximum prices are stated, unknown/non-SGD prices are
    returned separately rather than presented as eligible. Explicit Steam
    free status is zero-cost; a merely missing price never is.
    """
    normalized_preferences = _read_preferences(preferences)
    if not isinstance(games, list):
        raise ValueError("Games must be provided as a list.")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 5:
        raise ValueError("Limit must be an integer from 1 to 5.")

    games = _deduplicate_app_ids(games)
    recommendations = []
    price_unverified = []
    excluded = []
    candidate_counts = _candidate_counts(normalized_preferences, games)
    previous_ids = {
        app_id
        for app_id in previously_recommended_app_ids or set()
        if isinstance(app_id, int) and not isinstance(app_id, bool) and app_id > 0
    }
    minimum_price = normalized_preferences["minimum_price"]
    maximum_price = normalized_preferences["maximum_price"]
    has_price_constraints = (
        minimum_price is not None or maximum_price is not None
    )
    minimum_review_quality = normalized_preferences["minimum_review_quality"]
    minimum_review_count = normalized_preferences["minimum_review_count"]
    requires_review_quality = minimum_review_quality is not None
    review_quality_rank = (
        STEAM_REVIEW_QUALITY_RANKS[minimum_review_quality.casefold()]
        if minimum_review_quality is not None
        else None
    )

    for game in games:
        reasons = []
        if not isinstance(game, Mapping):
            excluded.append({"game": game, "reasons": ["Invalid game record"]})
            continue

        if not isinstance(game.get("name"), str) or not game["name"].strip():
            reasons.append("Missing game title")
        app_id = game.get("steam_appid")
        if isinstance(app_id, bool) or not isinstance(app_id, int) or app_id <= 0:
            reasons.append("Missing or invalid Steam App ID")

        searchable, _ = _metadata_strings(game)
        matching_exclusions = _exclusion_matches(
            normalized_preferences["excluded_features"],
            searchable,
        )
        if matching_exclusions:
            reasons.append(
                "Explicitly excluded feature in Steam metadata: "
                + ", ".join(matching_exclusions)
            )

        _, categories = _metadata_strings(game)
        has_single_player = any(
            _contains_phrase(category, "single-player") for category in categories
        )
        has_multiplayer = any(
            _contains_phrase(category, "multi-player") for category in categories
        )
        if normalized_preferences["supports_both_player_modes"]:
            if has_single_player != has_multiplayer:
                reasons.append(
                    "Steam categories confirm this game lacks one requested "
                    "player mode"
                )
        else:
            if (
                normalized_preferences["single_player_preference"] is True
                and has_multiplayer
                and not has_single_player
            ):
                reasons.append(
                    "Steam categories confirm this game is multi-player only"
                )
            elif (
                normalized_preferences["single_player_preference"] is False
                and has_single_player
                and not has_multiplayer
            ):
                reasons.append(
                    "Steam categories confirm this game is single-player only"
                )
            if (
                normalized_preferences["multiplayer_preferences"]
                and has_single_player
                and not has_multiplayer
            ):
                reasons.append(
                    "Steam categories confirm this game is single-player only"
                )

        if has_price_constraints and not reasons:
            price = _explicit_sgd_price(game)
            is_free = _has_explicit_free_price(game)
            if price is None and not is_free:
                ranked_game = _rank_game(game, normalized_preferences)
                ranked_game["price_status"] = "unverified"
                ranked_game["budget_match"] = "unknown"
                price_unverified.append(ranked_game)
                _log_candidate_outcome(game, "price_unverified")
                continue
            final_minor_units = 0 if is_free else price
            final_price = Decimal(final_minor_units) / 100
            if minimum_price is not None and final_price < minimum_price:
                reasons.append("Verified SGD price is below minimum price")
            if maximum_price is not None and final_price > maximum_price:
                reasons.append("Verified SGD price exceeds maximum price")

        if not reasons and (
            requires_review_quality or minimum_review_count is not None
        ):
            review_evidence = _review_evidence(game)
            review_count = review_evidence["total_reviews"]
            required_count = minimum_review_count or 0
            if requires_review_quality:
                required_count = max(
                    required_count,
                    MINIMUM_REVIEW_COUNT_FOR_RATING,
                )
            if review_count is None:
                reasons.append("Steam review summary is unavailable or incomplete")
            elif review_count < required_count:
                reasons.append(
                    f"Insufficient Steam reviews (requires at least {required_count})"
                )

            if requires_review_quality and not reasons:
                actual_quality_rank = review_evidence["quality_rank"]
                if (
                    actual_quality_rank is None
                    or review_evidence["positive_percentage"] is None
                ):
                    reasons.append("Steam review quality data is incomplete")
                elif actual_quality_rank < review_quality_rank:
                    reasons.append(
                        f"Steam review quality is below {minimum_review_quality}"
                    )

        if reasons:
            excluded.append({"game": dict(game), "reasons": reasons})
            _log_candidate_outcome(game, "excluded", reasons)
            continue

        ranked_game = _rank_game(game, normalized_preferences)
        ranked_game["budget_match"] = (
            "verified"
            if has_price_constraints
            else "not_requested"
        )
        recommendations.append(ranked_game)
        _log_candidate_outcome(game, "eligible")

    candidate_counts["eligible_after_filters"] = len(recommendations)
    logger.debug(
        "Recommendation pipeline counts: %s",
        candidate_counts,
    )
    ranked_recommendations = _sort_ranked(
        recommendations,
        previously_recommended_app_ids=previous_ids,
    )
    ranked_unverified = _sort_ranked(
        price_unverified,
        previously_recommended_app_ids=previous_ids,
    )
    return {
        "recommendations": _select_diverse_games(ranked_recommendations, limit),
        "price_unverified": ranked_unverified[:limit],
        "excluded": excluded,
        "pipeline_counts": candidate_counts,
    }
