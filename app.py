"""Streamlit interface for Steam game discovery."""

from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

import streamlit as st

from modules.recommendation import recommend_games
from services.gemini_service import (
    GamePreferences,
    GeminiServiceError,
    explain_recommendations,
    extract_preferences,
)
from services.steam_service import SteamServiceError, get_game_details, search_games

MAX_SEARCH_TERMS = 2
MAX_CANDIDATE_GAMES = 8
MAX_RECOMMENDATIONS = 5
STEAM_STORE_URL = "https://store.steampowered.com/app/"


class SteamSearchUnavailable(RuntimeError):
    """Raised when every Steam search request fails."""


def _build_search_terms(preferences: GamePreferences, user_input: str) -> list[str]:
    """Prioritize named reference games, then search extracted preferences."""
    source = (
        preferences.reference_games
        + preferences.genres
        + preferences.gameplay_preferences
    )
    terms = []
    for value in source:
        term = value.strip()
        if term and term.casefold() not in {item.casefold() for item in terms}:
            terms.append(term)
        if len(terms) == MAX_SEARCH_TERMS:
            break
    if not terms:
        fallback = " ".join(user_input.split())[:80]
        if fallback:
            terms.append(fallback)
    return terms


def _fetch_candidate_games(
    search_terms: list[str],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Search a small number of terms and retrieve up to eight distinct games."""
    search_results: dict[int, dict[str, int | str]] = {}
    search_errors = []
    successful_searches = 0

    for term in search_terms[:MAX_SEARCH_TERMS]:
        try:
            results = search_games(term)
            successful_searches += 1
        except SteamServiceError as error:
            search_errors.append(str(error))
            continue

        for result in results:
            app_id = result.get("steam_appid")
            if (
                isinstance(app_id, int)
                and not isinstance(app_id, bool)
                and app_id > 0
            ):
                search_results.setdefault(app_id, result)
            if len(search_results) >= MAX_CANDIDATE_GAMES:
                break
        if len(search_results) >= MAX_CANDIDATE_GAMES:
            break

    if successful_searches == 0:
        raise SteamSearchUnavailable(
            search_errors[0] if search_errors else "Steam search did not complete."
        )

    games = []
    detail_errors = []
    for app_id in list(search_results)[:MAX_CANDIDATE_GAMES]:
        try:
            game = get_game_details(app_id)
        except SteamServiceError:
            detail_errors.append(str(app_id))
            continue
        if game is None:
            detail_errors.append(str(app_id))
            continue

        verified_app_id = game.get("steam_appid")
        if (
            isinstance(verified_app_id, int)
            and not isinstance(verified_app_id, bool)
            and verified_app_id == app_id
        ):
            games.append(game)
        else:
            detail_errors.append(str(app_id))

    return games, search_errors, detail_errors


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
    if game.get("is_free") is True and price is None:
        return "Free (Steam reports this game as free)"

    if (
        game.get("price_verified_sgd") is True
        and isinstance(price, Mapping)
        and price.get("currency") == "SGD"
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


def _run_recommendation(user_input: str) -> dict[str, Any]:
    """Run preference extraction, bounded Steam retrieval, and ranking."""
    preferences, preference_model = extract_preferences(user_input)
    preferences = GamePreferences.model_validate(preferences)
    search_terms = _build_search_terms(preferences, user_input)
    games, search_errors, detail_errors = _fetch_candidate_games(search_terms)

    ranked = recommend_games(
        preferences,
        games,
        limit=MAX_RECOMMENDATIONS,
    )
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
        "preferences": preferences,
        "preference_model": preference_model,
        "search_terms": search_terms,
        "recommendations": recommendations,
        "price_unverified": ranked["price_unverified"],
        "excluded": ranked["excluded"],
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
        st.info("No games could be verified as matching your budget and preferences.")

    price_unverified = result["price_unverified"]
    if price_unverified:
        st.subheader("Price could not be verified")
        st.caption(
            "These candidates are not confirmed to be within your budget. "
            "Steam returned no usable SGD price."
        )
        for game in price_unverified:
            _render_game(game)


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
                "error": "Please describe the games or gameplay you are looking for.",
            }
        else:
            with st.spinner("Finding games and checking Steam details..."):
                try:
                    st.session_state["playfinder_result"] = _run_recommendation(
                        user_input.strip()
                    )
                except GeminiServiceError as error:
                    st.session_state["playfinder_result"] = {
                        "query": user_input,
                        "error": (
                            "Gemini could not understand your preferences. "
                            f"Please try again. {error}"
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
        st.error(result["error"])
        return
    _render_results(result)


if __name__ == "__main__":
    main()
