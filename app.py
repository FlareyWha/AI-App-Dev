"""Streamlit interface for Steam game discovery."""

import logging
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

import streamlit as st

from modules.recommendation import (
    MINIMUM_REVIEW_COUNT_FOR_RATING,
    NORMAL_REVIEW_COUNT_FOR_RATING,
    find_preference_conflicts,
    recommend_games,
)
from services.gemini_service import (
    GamePreferences,
    GeminiServiceError,
    PRICE_CONSTRAINT_FIELDS,
    classify_request_intent,
    explain_recommendations,
    extract_preferences,
)
from services.steam_service import (
    SteamServiceError,
    get_game_details_with_outcome,
    get_review_summary,
    search_games,
)

logger = logging.getLogger(__name__)

MAX_SEARCH_TERMS = 3
MAX_CANDIDATE_GAMES = 12
MAX_CANDIDATES_PER_SEARCH_TERM = 4
MAX_RECOMMENDATIONS = 5
MAX_PREVIOUS_APP_IDS = 50
STEAM_STORE_URL = "https://store.steampowered.com/app/"
DEFAULT_DISCOVERY_TERMS = ("action", "adventure", "strategy")


class SteamSearchUnavailable(RuntimeError):
    """Raised when every Steam search request fails."""


def _build_search_terms(preferences: GamePreferences) -> list[str]:
    """Build bounded, varied queries from distinct preference dimensions."""
    groups = [
        preferences.reference_games,
        preferences.genres,
        preferences.gameplay_preferences,
    ]
    if not preferences.reference_games and not preferences.genres:
        groups = [
            preferences.gameplay_preferences,
            list(DEFAULT_DISCOVERY_TERMS),
        ]

    terms = []
    for index in range(max((len(group) for group in groups), default=0)):
        for group in groups:
            if index >= len(group):
                continue
            term = group[index].strip()
            if term and term.casefold() not in {item.casefold() for item in terms}:
                terms.append(term)
            if len(terms) == MAX_SEARCH_TERMS:
                return terms

    if not terms:
        terms.extend(DEFAULT_DISCOVERY_TERMS)
    return terms[:MAX_SEARCH_TERMS]


def _fetch_candidate_games(
    search_terms: list[str],
) -> tuple[list[dict[str, Any]], list[str], list[str], dict[str, int]]:
    """Search bounded terms and take a few distinct candidates from each."""
    search_results: dict[int, dict[str, int | str]] = {}
    unique_search_app_ids = set()
    search_errors = []
    successful_searches = 0
    search_results_returned = 0

    for term in search_terms[:MAX_SEARCH_TERMS]:
        try:
            results = search_games(term)
            successful_searches += 1
        except SteamServiceError as error:
            search_errors.append(str(error))
            continue

        search_results_returned += len(results)
        for result in results:
            app_id = result.get("steam_appid")
            if (
                isinstance(app_id, int)
                and not isinstance(app_id, bool)
                and app_id > 0
            ):
                unique_search_app_ids.add(app_id)

        term_candidate_count = 0
        for result in results:
            app_id = result.get("steam_appid")
            if (
                isinstance(app_id, int)
                and not isinstance(app_id, bool)
                and app_id > 0
                and app_id not in search_results
            ):
                search_results[app_id] = result
                term_candidate_count += 1
            if len(search_results) >= MAX_CANDIDATE_GAMES:
                break
            if term_candidate_count >= MAX_CANDIDATES_PER_SEARCH_TERM:
                break

    if successful_searches == 0:
        raise SteamSearchUnavailable(
            search_errors[0] if search_errors else "Steam search did not complete."
        )

    games = []
    detail_errors = []
    successful_detail_responses = 0
    non_game_products = 0
    for app_id in list(search_results)[:MAX_CANDIDATE_GAMES]:
        try:
            game, outcome = get_game_details_with_outcome(app_id)
        except SteamServiceError:
            detail_errors.append(str(app_id))
            continue
        if outcome in {"game", "non_game"}:
            successful_detail_responses += 1
        if outcome == "non_game":
            non_game_products += 1
        if game is None:
            if outcome != "non_game":
                detail_errors.append(str(app_id))
            continue

        verified_app_id = game.get("steam_appid")
        if (
            isinstance(verified_app_id, int)
            and not isinstance(verified_app_id, bool)
            and verified_app_id == app_id
        ):
            try:
                game["steam_reviews"] = get_review_summary(app_id)
            except SteamServiceError:
                game["steam_reviews"] = None
            games.append(game)
        else:
            detail_errors.append(str(app_id))

    price_diagnostics = [game.get("price_diagnostic") for game in games]
    diagnostic_counts = {
        "search_results_returned": search_results_returned,
        "unique_app_ids": len(unique_search_app_ids),
        "candidate_app_ids_selected": len(search_results),
        "successful_app_detail_responses": successful_detail_responses,
        "actual_games_after_product_validation": len(games),
        "non_game_products": non_game_products,
        "price_overviews": sum(
            game.get("price_overview_present") is True
            or isinstance(game.get("price_overview"), Mapping)
            for game in games
        ),
        "verified_sgd_prices": price_diagnostics.count("verified_sgd"),
        "missing_prices": sum(
            diagnostic in {"missing_price", "missing_final"}
            for diagnostic in price_diagnostics
        ),
        "missing_price_currencies": price_diagnostics.count("missing_currency"),
        "unexpected_currencies": price_diagnostics.count("unexpected_currency"),
        "malformed_price_data": sum(
            isinstance(diagnostic, str) and diagnostic.startswith("malformed_")
            for diagnostic in price_diagnostics
        ),
    }
    logger.debug("Steam retrieval diagnostic counts: %s", diagnostic_counts)
    return games, search_errors, detail_errors, diagnostic_counts


def _valid_header_image_url(value: Any) -> str | None:
    """Accept only HTTPS images hosted on known Steam image domains."""
    if not isinstance(value, str):
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return None
    hostname = (parsed.hostname or "").casefold()
    trusted_host = (
        hostname == "steamstatic.com"
        or hostname.endswith(".steamstatic.com")
        or hostname == "steamcdn-a.akamaihd.net"
    )
    if parsed.scheme != "https" or not trusted_host:
        return None
    return value


def _price_label(game: Mapping[str, Any]) -> str:
    """Display only Steam-confirmed free status or verified SGD pricing."""
    price = game.get("price_overview")
    if (
        game.get("is_free") is True
        and price is None
        and game.get("price_diagnostic") in {None, "explicit_free"}
    ):
        return "Free (Steam reports this game as free)"

    if (
        game.get("price_verified_sgd") is True
        and isinstance(price, Mapping)
        and isinstance(price.get("currency"), str)
        and price["currency"].upper() == "SGD"
    ):
        final_price = price.get("final")
        if (
            isinstance(final_price, int)
            and not isinstance(final_price, bool)
            and final_price >= 0
        ):
            formatted = price.get("final_formatted")
            if isinstance(formatted, str) and formatted.strip():
                return f"{formatted} (verified SGD)"
            return f"S${final_price // 100}.{final_price % 100:02d} (verified SGD)"
    return "SGD price unavailable or could not be verified"


def _discount_label(game: Mapping[str, Any]) -> str | None:
    """Return a discount only when Steam supplied a valid percentage."""
    price = game.get("price_overview")
    if not isinstance(price, Mapping):
        return None
    discount = price.get("discount_percent")
    if isinstance(discount, int) and not isinstance(discount, bool):
        if 0 < discount <= 100:
            return f"{discount}% off"
    return None


def _steam_review_label(game: Mapping[str, Any]) -> str:
    """Display Steam's user-review descriptor and verified vote totals."""
    summary = game.get("steam_reviews")
    if not isinstance(summary, Mapping):
        return "Steam user-review summary unavailable"

    description = summary.get("review_score_desc")
    positive = summary.get("total_positive")
    negative = summary.get("total_negative")
    total = summary.get("total_reviews")
    complete_counts = (
        isinstance(positive, int)
        and not isinstance(positive, bool)
        and isinstance(negative, int)
        and not isinstance(negative, bool)
        and isinstance(total, int)
        and not isinstance(total, bool)
        and positive >= 0
        and negative >= 0
        and total > 0
        and positive + negative == total
    )
    if complete_counts:
        percentage = positive / total * 100
        descriptor = (
            f"{description}; "
            if isinstance(description, str) and description.strip()
            else ""
        )
        return f"{descriptor}{percentage:.1f}% positive from {total:,} Steam reviews"
    if isinstance(description, str) and description.strip():
        return f"{description}; Steam review counts unavailable"
    return "Steam user-review summary unavailable"


def _run_recommendation(
    user_input: str,
    *,
    previously_recommended_app_ids: set[int] | None = None,
    previous_request: str | None = None,
    previous_price_constraints: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify intent, then run discovery only for game-related requests."""
    intent, intent_model = classify_request_intent(
        user_input,
        previous_request=previous_request,
    )
    result: dict[str, Any] = {
        "query": user_input,
        "intent_classification": intent.classification,
        "intent_model": intent_model,
        "recommendations": [],
    }

    if intent.classification == "out_of_scope":
        result["intent_message"] = (
            "PlayFinder only helps discover video games. Try asking for games "
            "based on a genre, gameplay style, reference game, or constraint."
        )
        return result
    if intent.classification == "ambiguous":
        result["intent_message"] = (
            "Are you looking for video game recommendations based on this? "
            "If so, describe a game, genre, or gameplay experience you want."
        )
        return result

    preference_input = user_input
    if intent.uses_previous_request and previous_request:
        preference_input = (
            f"Previous game-discovery request: {previous_request.strip()}\n\n"
            f"Additional preferences or corrections: {user_input.strip()}"
        )

    if intent.uses_previous_request:
        preferences, preference_model = extract_preferences(
            preference_input,
            price_input=user_input,
            previous_price_constraints=previous_price_constraints,
        )
    else:
        preferences, preference_model = extract_preferences(preference_input)
    preferences = GamePreferences.model_validate(preferences)
    preference_conflicts = find_preference_conflicts(preferences)
    if preference_conflicts:
        return {
            **result,
            "source_request": preference_input,
            "preferences": preferences,
            "preference_model": preference_model,
            "preference_conflicts": preference_conflicts,
        }

    search_terms = _build_search_terms(preferences)
    games, search_errors, detail_errors, retrieval_counts = _fetch_candidate_games(
        search_terms
    )

    ranked = recommend_games(
        preferences,
        games,
        limit=MAX_RECOMMENDATIONS,
        previously_recommended_app_ids=previously_recommended_app_ids,
    )
    pipeline_counts = {
        **retrieval_counts,
        **ranked["pipeline_counts"],
    }
    recommendations = ranked["recommendations"]
    explanation = None
    explanation_error = None
    explanation_model = None
    if recommendations:
        try:
            explanation, explanation_model = explain_recommendations(
                preferences,
                recommendations,
            )
        except GeminiServiceError:
            explanation_error = (
                "AI explanations are temporarily unavailable. "
                "Steam results are shown without them."
            )

    return {
        "query": user_input,
        "source_request": preference_input,
        "intent_classification": intent.classification,
        "intent_model": intent_model,
        "preferences": preferences,
        "preference_conflicts": [],
        "preference_model": preference_model,
        "search_terms": search_terms,
        "recommendations": recommendations,
        "price_unverified": ranked["price_unverified"],
        "excluded": ranked["excluded"],
        "pipeline_counts": pipeline_counts,
        "search_errors": search_errors,
        "detail_error_count": len(detail_errors),
        "explanation": explanation,
        "explanation_model": explanation_model,
        "explanation_error": explanation_error,
    }


def _render_game(game: Mapping[str, Any]) -> None:
    """Render a Steam result using only its verified App ID and retrieved fields."""
    name = game.get("name")
    app_id = game.get("steam_appid")
    if not isinstance(name, str) or not name.strip():
        return
    if isinstance(app_id, bool) or not isinstance(app_id, int) or app_id <= 0:
        return

    with st.container(border=True):
        image_url = _valid_header_image_url(game.get("header_image"))
        if image_url:
            st.image(image_url, caption=name, use_container_width=True)
        st.subheader(name)
        st.link_button(
            "View on Steam",
            f"{STEAM_STORE_URL}{app_id}/",
            use_container_width=False,
        )
        st.write(f"**Price:** {_price_label(game)}")
        st.write(f"**Steam user reviews:** {_steam_review_label(game)}")
        review_warning = game.get("review_sample_warning")
        if isinstance(review_warning, str) and review_warning:
            st.caption(review_warning)

        discount = _discount_label(game)
        if discount:
            st.write(f"**Discount:** {discount}")

        genres = game.get("genres")
        categories = game.get("categories")
        has_metadata = False
        if isinstance(genres, list) and genres:
            st.write("**Genres:** " + ", ".join(str(item) for item in genres))
            has_metadata = True
        if isinstance(categories, list) and categories:
            st.write("**Categories:** " + ", ".join(str(item) for item in categories))
            has_metadata = True
        if not has_metadata:
            st.caption("Genres and categories are unavailable from Steam.")

        description = game.get("short_description")
        if isinstance(description, str) and description.strip():
            st.write(description)
        else:
            st.caption("Steam has no short description for this game.")


def _render_results(result: Mapping[str, Any]) -> None:
    """Display ranked games, metadata gaps, and graceful failure notices."""
    for error in result["search_errors"]:
        st.warning(f"One Steam search failed; showing any available results. {error}")
    if result["detail_error_count"]:
        st.info(
            f"Steam details were unavailable for "
            f"{result['detail_error_count']} candidate game(s); they were skipped."
        )

    if result["explanation_error"]:
        st.warning(result["explanation_error"])
    elif result["explanation"]:
        st.subheader("Why these games may fit")
        st.write(result["explanation"])

    recommendations = result["recommendations"]
    if recommendations:
        st.subheader("Recommendations")
        for game in recommendations:
            _render_game(game)
    else:
        st.info(_empty_results_message(result))

    price_unverified = result["price_unverified"]
    if price_unverified:
        st.subheader("Price could not be verified")
        counts = result.get("pipeline_counts", {})
        if counts.get("unexpected_currencies"):
            message = (
                "Steam returned prices in a currency other than SGD for some "
                "candidates; those prices are not used to verify your budget."
            )
        elif counts.get("malformed_price_data"):
            message = (
                "Steam returned price data that could not be validated; those "
                "candidates are not confirmed to satisfy your budget."
            )
        else:
            message = (
                "These candidates are not confirmed to satisfy your price "
                "constraints because Steam price data is unavailable or "
                "incomplete."
            )
        st.caption(message)
        for game in price_unverified:
            _render_game(game)


def _empty_results_message(result: Mapping[str, Any]) -> str:
    """Explain which candidate stage prevented recommendations."""
    preferences = result["preferences"]
    counts = result.get("pipeline_counts", {})
    if not counts.get("discovered"):
        if "search_results_returned" in counts:
            if not counts.get("search_results_returned"):
                return "Steam search returned no game candidates."
            if not counts.get("unique_app_ids"):
                return (
                    "Steam search returned results, but none contained a valid "
                    "App ID."
                )
            if (
                not counts.get("successful_app_detail_responses")
                and result.get("detail_error_count")
            ):
                return (
                    "Steam candidates were found, but their app details could "
                    "not be retrieved."
                )
            if counts.get("non_game_products"):
                return (
                    "Steam candidates were found, but none were game products "
                    "with usable details."
                )
        return "No games were discovered with usable Steam details."

    minimum_price = preferences.minimum_price
    maximum_price = preferences.maximum_price
    has_price_constraints = (
        minimum_price is not None or maximum_price is not None
    )
    within_price_constraints = counts.get(
        "within_price_constraints",
        counts.get("within_budget", 0),
    )
    if has_price_constraints and not within_price_constraints:
        if "verified_sgd_prices" in counts:
            if not counts.get("verified_sgd_prices"):
                if counts.get("unexpected_currencies"):
                    return (
                        "Steam returned prices, but none were verified in SGD. "
                        "Some candidates use a different currency."
                    )
                if counts.get("malformed_price_data"):
                    return (
                        "Steam returned price data that could not be validated "
                        "as SGD prices."
                    )
                if counts.get("missing_prices"):
                    return (
                        "Steam details were retrieved, but candidate prices "
                        "were unavailable or incomplete."
                    )
                if counts.get("missing_price_currencies"):
                    return (
                        "Steam returned price amounts without a currency that "
                        "could be verified as SGD."
                    )
                if result["price_unverified"]:
                    return (
                        "No games could be verified to satisfy your SGD price "
                        "constraints. Candidate prices were unavailable."
                    )
            if (
                counts.get("verified_price_over_budget")
                and maximum_price is not None
            ):
                message = (
                    "Steam returned verified SGD prices, but none were at or "
                    f"below your S${maximum_price:.2f} maximum."
                )
                if result["price_unverified"]:
                    message += " Other candidates' prices could not be verified."
                return message
        if result["price_unverified"]:
            return (
                "No games could be verified to satisfy your SGD price "
                "constraints. "
                "Some candidates have unavailable or unverified prices."
            )
        if (
            minimum_price is not None
            and maximum_price is not None
            and minimum_price == maximum_price
        ):
            return (
                "No discovered games have a verified SGD price of exactly "
                f"S${minimum_price:.2f}."
            )
        if minimum_price is not None and maximum_price is not None:
            return (
                "No discovered games have a verified SGD price between "
                f"S${minimum_price:.2f} and S${maximum_price:.2f}."
            )
        if minimum_price is not None:
            return (
                "No discovered games have a verified SGD price at or above "
                f"S${minimum_price:.2f}."
            )
        return (
            "No discovered games have a verified SGD price at or below "
            f"S${maximum_price:.2f}."
        )

    if preferences.minimum_review_quality:
        context = (
            "within your price constraints"
            if has_price_constraints
            else "among the discovered games"
        )
        if not counts.get("review_data_available"):
            return (
                f"Games {context} were found, but Steam review data is "
                "unavailable or incomplete."
            )
        if counts.get("meets_quality_threshold"):
            return (
                "Some games met the price and Steam review checks, but none "
                "met all of your other hard preferences."
            )
        return (
            f"Games {context} were found, but none meet the requested Steam "
            "review-quality threshold. At least "
            f"{MINIMUM_REVIEW_COUNT_FOR_RATING} reviews are required; "
            f"{MINIMUM_REVIEW_COUNT_FOR_RATING}-"
            f"{NORMAL_REVIEW_COUNT_FOR_RATING - 1} may qualify with a limited-"
            f"sample warning, while {NORMAL_REVIEW_COUNT_FOR_RATING}+ is the "
            "normal review sample."
        )

    if counts.get("within_price_constraints") and not counts.get(
        "eligible_after_filters"
    ):
        return (
            "Games with verified prices inside your constraints were found, "
            "but none passed your other preferences."
        )
    return "No discovered games could be verified as matching your preferences."


def _merge_recommendation_history(
    previous_app_ids: list[Any],
    recommendations: list[Mapping[str, Any]],
) -> list[int]:
    """Keep a bounded, session-only history of recently surfaced App IDs."""
    current_app_ids = []
    for game in recommendations:
        app_id = game.get("steam_appid")
        if isinstance(app_id, int) and not isinstance(app_id, bool) and app_id > 0:
            if app_id not in current_app_ids:
                current_app_ids.append(app_id)

    history = []
    for app_id in previous_app_ids:
        if (
            isinstance(app_id, int)
            and not isinstance(app_id, bool)
            and app_id > 0
            and app_id not in current_app_ids
            and app_id not in history
        ):
            history.append(app_id)
    history.extend(current_app_ids)
    return history[-MAX_PREVIOUS_APP_IDS:]


def main() -> None:
    """Render the PlayFinder interface and process explicit form submissions."""
    st.set_page_config(page_title="PlayFinder", page_icon="🎮", layout="centered")
    st.title("PlayFinder")
    st.write(
        "Discover Steam games based on the games you enjoy, the experience "
        "you want, and your budget."
    )

    with st.form("playfinder_recommendation_form"):
        user_input = st.text_area(
            "Describe your gaming preferences",
            placeholder=(
                "For example: I enjoy challenging single-player RPGs with "
                "exploration. My budget is SGD 30."
            ),
            height=180,
        )
        submitted = st.form_submit_button(
            "Recommend Games",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if not user_input.strip():
            st.session_state["playfinder_result"] = {
                "query": user_input,
                "intent_classification": "out_of_scope",
                "error": "Please describe the games or gameplay you are looking for.",
            }
        else:
            with st.spinner(
                "Checking request intent and discovering Steam games..."
            ):
                try:
                    previous_app_ids = st.session_state.get(
                        "playfinder_recommended_app_ids",
                        [],
                    )
                    if not isinstance(previous_app_ids, list):
                        previous_app_ids = []
                    previous_set = {
                        app_id
                        for app_id in previous_app_ids
                        if isinstance(app_id, int)
                        and not isinstance(app_id, bool)
                        and app_id > 0
                    }
                    previous_request = st.session_state.get(
                        "playfinder_last_discovery_request"
                    )
                    if not isinstance(previous_request, str):
                        previous_request = None
                    stored_price_constraints = st.session_state.get(
                        "playfinder_last_price_constraints"
                    )
                    if stored_price_constraints is not None and not isinstance(
                        stored_price_constraints,
                        Mapping,
                    ):
                        raise GeminiServiceError(
                            "Saved price preferences are invalid. Please start "
                            "a new discovery request."
                        )
                    previous_price_constraints = stored_price_constraints
                    result = _run_recommendation(
                        user_input.strip(),
                        previously_recommended_app_ids=previous_set,
                        previous_request=previous_request,
                        previous_price_constraints=previous_price_constraints,
                    )
                    st.session_state["playfinder_result"] = result
                    source_request = result.get("source_request")
                    if (
                        result.get("intent_classification") == "game_discovery"
                        and isinstance(source_request, str)
                    ):
                        st.session_state["playfinder_last_discovery_request"] = (
                            source_request
                        )
                        preferences = result.get("preferences")
                        if isinstance(preferences, GamePreferences):
                            st.session_state[
                                "playfinder_last_price_constraints"
                            ] = preferences.model_dump(
                                include=set(PRICE_CONSTRAINT_FIELDS)
                            )
                    st.session_state["playfinder_recommended_app_ids"] = (
                        _merge_recommendation_history(
                            previous_app_ids,
                            result["recommendations"],
                        )
                    )
                except GeminiServiceError as error:
                    st.session_state["playfinder_result"] = {
                        "query": user_input,
                        "error": (
                            "PlayFinder could not classify or process your "
                            f"request. Please try again. {error}"
                        ),
                    }
                except SteamSearchUnavailable as error:
                    st.session_state["playfinder_result"] = {
                        "query": user_input,
                        "error": f"Steam search is temporarily unavailable. {error}",
                    }

    result = st.session_state.get("playfinder_result")
    if not isinstance(result, Mapping) or result.get("query") != user_input.strip():
        return
    if result.get("error"):
        classification = result.get("intent_classification")
        if classification:
            st.caption(f"Intent classification: {classification}")
        st.error(result["error"])
        return
    classification = result.get("intent_classification")
    if classification in {"ambiguous", "out_of_scope"}:
        st.caption(f"Intent classification: {classification}")
        st.info(result["intent_message"])
        return
    if classification == "game_discovery":
        st.caption("Intent classification: game_discovery")
    preference_conflicts = result.get("preference_conflicts", [])
    if preference_conflicts:
        st.info("Please clarify these conflicting preferences before searching:")
        for conflict in preference_conflicts:
            st.write(f"- {conflict}")
        return
    _render_results(result)


if __name__ == "__main__":
    main()
