"""Deterministic Steam game eligibility checks and explainable ranking."""

import re
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from math import log, sqrt
from typing import Any

MINIMUM_REVIEW_COUNT_FOR_RATING = 20
NORMAL_REVIEW_COUNT_FOR_RATING = 100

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


def _read_preferences(preferences: Any) -> dict[str, Any]:
    """Validate the preference values used by eligibility and ranking."""
    values = _preferences_as_mapping(preferences)
    budget_value = values.get("maximum_budget", values.get("max_budget"))
    budget = None
    if budget_value is not None:
        if isinstance(budget_value, bool):
            raise ValueError("Maximum budget must be a non-negative number.")
        try:
            budget = Decimal(str(budget_value))
        except (InvalidOperation, ValueError):
            raise ValueError("Maximum budget must be a non-negative number.") from None
        if not budget.is_finite() or budget < 0:
            raise ValueError("Maximum budget must be a non-negative number.")
        if values.get("currency") != "SGD":
            raise ValueError("A maximum budget must use SGD.")

    single_player = values.get("single_player_preference")
    if single_player is not None and not isinstance(single_player, bool):
        raise ValueError("Single-player preference must be true, false, or None.")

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
        "genres": _string_list(values.get("genres", []), "genres"),
        "gameplay_preferences": _string_list(
            values.get("gameplay_preferences", []),
            "gameplay_preferences",
        ),
        "excluded_features": _string_list(
            values.get("excluded_features", []),
            "excluded_features",
        ),
        "max_budget": budget,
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
    return game.get("is_free") is True and game.get("price_overview") is None


def _is_within_budget(game: Mapping[str, Any], budget: Decimal | None) -> bool:
    """Check only explicit free status or a verified SGD final price."""
    if budget is None:
        return True
    price = _explicit_sgd_price(game)
    if price is None:
        return _has_explicit_free_price(game)
    return Decimal(price) <= budget * 100


def _price_is_unverified(game: Mapping[str, Any]) -> bool:
    """Identify prices that cannot establish an SGD budget comparison."""
    return _explicit_sgd_price(game) is None and not _has_explicit_free_price(game)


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
    """Score only metadata that directly matches a stated preference."""
    searchable, categories = _metadata_strings(game)
    score = 0
    reasons = []

    genres = game.get("genres")
    genre_names = genres if isinstance(genres, list) else []
    for requested_genre in preferences["genres"]:
        if any(
            _contains_phrase(genre, requested_genre)
            or _contains_phrase(requested_genre, genre)
            for genre in genre_names
            if isinstance(genre, str)
        ):
            score += 2
            reasons.append(f"Genre match: {requested_genre}")

    for gameplay_preference in preferences["gameplay_preferences"]:
        if any(_contains_phrase(metadata, gameplay_preference) for metadata in searchable):
            score += 1
            reasons.append(f"Metadata mentions: {gameplay_preference}")

    single_player_preference = preferences["single_player_preference"]
    if single_player_preference is not None:
        single_player_categories = any(
            _contains_phrase(category, "single-player") for category in categories
        )
        multiplayer_categories = any(
            _contains_phrase(category, "multi-player") for category in categories
        )
        if single_player_preference and single_player_categories:
            score += 2
            reasons.append("Steam categories list single-player")
        elif not single_player_preference and multiplayer_categories:
            score += 2
            reasons.append("Steam categories list multi-player")

    result = dict(game)
    result["recommendation_score"] = score
    result["match_reasons"] = reasons
    if single_player_preference and not any(
        _contains_phrase(category, "single-player") for category in categories
    ):
        result["single_player_match"] = "unknown"
    elif single_player_preference:
        result["single_player_match"] = "confirmed"
    else:
        result["single_player_match"] = "not_requested"

    review_evidence = _review_evidence(game)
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
    quality_requested: bool,
) -> list[dict[str, Any]]:
    """Sort by requested Steam review quality or by relevance, with stable ties."""
    def sort_key(game: Mapping[str, Any]) -> tuple[Any, ...]:
        """Return a deterministic sort key for relevance and review evidence."""
        quality_rank = game.get("steam_review_quality_rank")
        confidence = game.get("steam_review_confidence")
        positive_percentage = game.get("steam_positive_percentage")
        review_count = game.get("steam_reviews")
        review_count = (
            review_count.get("total_reviews")
            if isinstance(review_count, Mapping)
            else None
        )
        review_key = (
            -(quality_rank if isinstance(quality_rank, int) else -1),
            -(confidence if isinstance(confidence, (int, float)) else -1),
            -(
                positive_percentage
                if isinstance(positive_percentage, (int, float))
                else -1
            ),
            -(review_count if isinstance(review_count, int) else -1),
        )
        relevance_key = (
            -game["recommendation_score"],
            str(game.get("name") or "").casefold(),
            str(game.get("steam_appid") or ""),
        )
        if quality_requested:
            return (*review_key, relevance_key[0], relevance_key[1], relevance_key[2])
        return (relevance_key[0], *review_key, relevance_key[1], relevance_key[2])

    return sorted(
        games, key=sort_key
    )


def _candidate_counts(
    preferences: Mapping[str, Any],
    games: list[dict[str, Any]],
) -> dict[str, int]:
    """Count budget and review stages independently of recommendation ranking."""
    budget = preferences["max_budget"]
    within_budget = [
        game
        for game in games
        if isinstance(game, Mapping) and _is_within_budget(game, budget)
    ]
    review_summaries = [
        game
        for game in within_budget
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
    return {
        "discovered": len(games),
        "within_budget": len(within_budget),
        "review_summaries": len(review_summaries),
        "review_data_available": len(review_data_available),
        "review_count_eligible": len(review_count_eligible),
        "meets_quality_threshold": len(meets_quality),
    }


def recommend_games(
    preferences: Any,
    games: list[dict[str, Any]],
    limit: int = 5,
) -> dict[str, Any]:
    """Filter and rank games, separating unknown-price candidates when budgeted.

    With a budget, unknown/non-SGD prices are returned separately rather than
    being presented as verified-under-budget recommendations. Explicit Steam
    free status qualifies as zero-cost; a merely missing price never does.
    """
    normalized_preferences = _read_preferences(preferences)
    if not isinstance(games, list):
        raise ValueError("Games must be provided as a list.")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 5:
        raise ValueError("Limit must be an integer from 1 to 5.")

    recommendations = []
    price_unverified = []
    excluded = []
    candidate_counts = _candidate_counts(normalized_preferences, games)
    budget = normalized_preferences["max_budget"]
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

        if budget is not None and not reasons:
            price = _explicit_sgd_price(game)
            is_free = _has_explicit_free_price(game)
            if price is None and not is_free:
                ranked_game = _rank_game(game, normalized_preferences)
                ranked_game["price_status"] = "unverified"
                ranked_game["budget_match"] = "unknown"
                price_unverified.append(ranked_game)
                continue
            final_minor_units = 0 if is_free else price
            if Decimal(final_minor_units) > budget * 100:
                reasons.append("Verified SGD price exceeds maximum budget")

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
            continue

        ranked_game = _rank_game(game, normalized_preferences)
        ranked_game["budget_match"] = (
            "verified"
            if budget is not None
            else "not_requested"
        )
        recommendations.append(ranked_game)

    quality_requested = minimum_review_quality is not None
    return {
        "recommendations": _sort_ranked(
            recommendations,
            quality_requested=quality_requested,
        )[:limit],
        "price_unverified": _sort_ranked(
            price_unverified,
            quality_requested=quality_requested,
        )[:limit],
        "excluded": excluded,
        "pipeline_counts": candidate_counts,
    }
