"""Tests for bounded Steam orchestration and safe Steam result presentation."""

import pytest

import app
from services.gemini_service import GamePreferences, RequestIntent
from services.gemini_service import GeminiServiceError
from services.steam_service import SteamServiceError


@pytest.fixture(autouse=True)
def default_game_discovery_intent(monkeypatch):
    """Keep existing service tests focused on post-classification behavior."""
    monkeypatch.setattr(
        app,
        "classify_request_intent",
        lambda _input, **_kwargs: (
            RequestIntent(
                classification="game_discovery",
                uses_previous_request=False,
            ),
            "test-intent-model",
        ),
    )


def _preferences(**overrides):
    """Create extracted preference data for UI helper tests."""
    values = {
        "reference_games": [],
        "genres": ["RPG"],
        "gameplay_preferences": ["challenging combat"],
        "excluded_features": [],
        "max_budget": 30,
        "target_price": None,
        "currency": "SGD",
        "minimum_review_quality": None,
        "minimum_review_count": None,
        "single_player_preference": True,
    }
    values.update(overrides)
    return GamePreferences.model_validate(values)


def test_search_terms_are_limited_and_use_preference_data():
    """Search terms prefer a maximum of three distinct preference values."""
    preferences = _preferences(
        genres=["RPG", "Action", "RPG"],
        gameplay_preferences=["exploration"],
    )

    assert app._build_search_terms(preferences) == [
        "RPG",
        "exploration",
        "Action",
    ]


@pytest.mark.parametrize(
    ("preference_overrides", "expected"),
    [
        (
            {
                "genres": ["Action RPG"],
                "gameplay_preferences": ["challenging", "exploration"],
            },
            ["Action RPG", "challenging", "exploration"],
        ),
        (
            {
                "reference_games": ["Bloons TD 6"],
                "genres": ["Tower Defense"],
                "gameplay_preferences": ["strategy"],
            },
            ["Bloons TD 6", "Tower Defense", "strategy"],
        ),
        (
            {
                "reference_games": ["Bloons TD 6"],
                "genres": ["Tower Defense"],
                "gameplay_preferences": ["strategy"],
            },
            ["Bloons TD 6", "Tower Defense", "strategy"],
        ),
        (
            {
                "reference_games": ["Bloons TD 6"],
                "genres": ["Tower Defense"],
                "gameplay_preferences": [],
                "single_player_preference": True,
            },
            ["Bloons TD 6", "Tower Defense"],
        ),
        (
            {
                "reference_games": ["Elden Ring", "Dark Souls"],
                "genres": ["RPG"],
                "gameplay_preferences": ["challenging"],
            },
            ["Elden Ring", "RPG", "challenging"],
        ),
    ],
)
def test_search_terms_include_reference_games(preference_overrides, expected):
    """Named game references are useful Steam queries even without genres."""
    preferences = _preferences(**preference_overrides)

    assert app._build_search_terms(preferences) == expected


def test_reference_games_are_used_when_no_genre_is_extracted():
    """Reference titles remain the search term when genre inference is empty."""
    preferences = _preferences(
        reference_games=["Bloons TD 6"],
        genres=[],
        gameplay_preferences=[],
        single_player_preference=None,
    )

    assert app._build_search_terms(preferences) == [
        "Bloons TD 6"
    ]


def test_price_and_review_requests_without_genres_use_bounded_generic_search():
    """Price/rating-only requests use several bounded discovery searches."""
    preferences = _preferences(
        genres=[],
        gameplay_preferences=[],
        reference_games=[],
        minimum_review_quality="Very Positive",
    )

    assert app._build_search_terms(preferences) == [
        "action",
        "adventure",
        "strategy",
    ]


def test_gameplay_only_request_is_augmented_with_varied_search_terms():
    """One gameplay keyword does not become the only candidate search."""
    preferences = _preferences(
        genres=[],
        gameplay_preferences=["challenging"],
        reference_games=[],
    )

    assert app._build_search_terms(preferences) == [
        "challenging",
        "action",
        "adventure",
    ]


def test_candidate_retrieval_deduplicates_and_caps_detail_requests(monkeypatch):
    """Each search contributes a few candidates and retrieval stays bounded."""
    calls = []
    search_calls = []

    def fake_search(term):
        search_calls.append(term)
        offset = (len(search_calls) - 1) * 100
        return [
            {"steam_appid": offset + app_id, "name": f"Search title {offset + app_id}"}
            for app_id in range(1, 11)
        ]

    def fake_details(app_id):
        calls.append(app_id)
        return (
            {"steam_appid": app_id, "name": f"Steam title {app_id}"},
            "game",
        )

    monkeypatch.setattr(app, "search_games", fake_search)
    monkeypatch.setattr(app, "get_game_details_with_outcome", fake_details)
    monkeypatch.setattr(app, "get_review_summary", lambda _app_id: None)

    games, search_errors, detail_errors, diagnostic_counts = (
        app._fetch_candidate_games(
        ["RPG", "Action", "Puzzle"]
        )
    )

    assert len(games) == app.MAX_CANDIDATE_GAMES
    assert calls == [1, 2, 3, 4, 101, 102, 103, 104, 201, 202, 203, 204]
    assert search_calls == ["RPG", "Action", "Puzzle"]
    assert search_errors == []
    assert detail_errors == []
    assert diagnostic_counts["search_results_returned"] == 30
    assert diagnostic_counts["unique_app_ids"] == 30
    assert (
        diagnostic_counts["candidate_app_ids_selected"]
        == app.MAX_CANDIDATE_GAMES
    )
    assert diagnostic_counts["successful_app_detail_responses"] == len(games)
    assert diagnostic_counts["actual_games_after_product_validation"] == len(games)


def test_detail_failures_skip_only_the_failed_game(monkeypatch):
    """An individual Steam details error does not discard other fetched games."""
    def fake_search(_term):
        return [
            {"steam_appid": 1, "name": "First"},
            {"steam_appid": 2, "name": "Second"},
        ]

    def fake_details(app_id):
        if app_id == 1:
            raise SteamServiceError("Steam app details request timed out.")
        return {"steam_appid": 2, "name": "Second"}, "game"

    monkeypatch.setattr(app, "search_games", fake_search)
    monkeypatch.setattr(app, "get_game_details_with_outcome", fake_details)
    monkeypatch.setattr(app, "get_review_summary", lambda _app_id: None)

    games, _, detail_errors, diagnostic_counts = app._fetch_candidate_games(["RPG"])

    assert games == [
        {"steam_appid": 2, "name": "Second", "steam_reviews": None}
    ]
    assert detail_errors == ["1"]
    assert diagnostic_counts["successful_app_detail_responses"] == 1


def test_candidate_diagnostics_count_successful_non_game_details(monkeypatch):
    """A successful non-game detail response is separate from validated games."""
    monkeypatch.setattr(
        app,
        "search_games",
        lambda _term: [
            {"steam_appid": 1, "name": "Game"},
            {"steam_appid": 2, "name": "DLC"},
        ],
    )
    monkeypatch.setattr(
        app,
        "get_game_details_with_outcome",
        lambda app_id: (
            {"steam_appid": 1, "name": "Game", "price_diagnostic": "verified_sgd"}
            if app_id == 1
            else None,
            "game" if app_id == 1 else "non_game",
        ),
    )
    monkeypatch.setattr(app, "get_review_summary", lambda _app_id: None)

    games, _, detail_errors, counts = app._fetch_candidate_games(["RPG"])

    assert len(games) == 1
    assert detail_errors == []
    assert counts["successful_app_detail_responses"] == 2
    assert counts["actual_games_after_product_validation"] == 1
    assert counts["non_game_products"] == 1
    assert counts["verified_sgd_prices"] == 1


def test_non_game_detail_is_skipped_before_review_ranking_and_explanation(
    monkeypatch,
):
    """A rejected Steam detail result never enters recommendation processing."""
    preferences = _preferences()
    review_calls = []
    ranked_candidates = []
    explanation_calls = []
    recommend_games = app.recommend_games
    monkeypatch.setattr(
        app,
        "extract_preferences",
        lambda _input: (preferences, "test-preference-model"),
    )
    monkeypatch.setattr(
        app,
        "search_games",
        lambda _term: [{"steam_appid": 620, "name": "Non-game product"}],
    )
    monkeypatch.setattr(
        app,
        "get_game_details_with_outcome",
        lambda _app_id: (None, "non_game"),
    )
    monkeypatch.setattr(
        app,
        "get_review_summary",
        lambda app_id: review_calls.append(app_id),
    )

    def capture_ranked_candidates(received_preferences, games, **kwargs):
        ranked_candidates.append(games)
        return recommend_games(received_preferences, games, **kwargs)

    monkeypatch.setattr(app, "recommend_games", capture_ranked_candidates)
    monkeypatch.setattr(
        app,
        "explain_recommendations",
        lambda *args: explanation_calls.append(args),
    )

    result = app._run_recommendation("I want an RPG.")

    assert ranked_candidates == [[]]
    assert review_calls == []
    assert explanation_calls == []
    assert result["recommendations"] == []


def test_all_steam_search_failures_raise_user_safe_error(monkeypatch):
    """When no Steam query succeeds, the pipeline reports a search failure."""
    def fail_search(_term):
        raise SteamServiceError("Steam search request timed out.")

    monkeypatch.setattr(app, "search_games", fail_search)

    with pytest.raises(app.SteamSearchUnavailable, match="timed out"):
        app._fetch_candidate_games(["RPG", "Action"])


def test_only_https_steam_image_urls_are_accepted():
    """Image display rejects insecure and unrelated external URLs."""
    assert (
        app._valid_header_image_url(
            "https://shared.akamai.steamstatic.com/store_item_assets/header.jpg"
        )
        is not None
    )
    assert app._valid_header_image_url("http://shared.steamstatic.com/image.jpg") is None
    assert app._valid_header_image_url("https://example.com/image.jpg") is None


def test_price_display_requires_verified_sgd_data():
    """The UI never labels missing or non-SGD data as an SGD price."""
    verified = {
        "price_verified_sgd": True,
        "price_overview": {
            "currency": "SGD",
            "final": 1250,
            "final_formatted": "S$12.50",
        },
    }
    unverified = {
        "price_verified_sgd": False,
        "price_overview": {
            "currency": "USD",
            "final": 1250,
            "final_formatted": "$12.50",
        },
    }

    assert app._price_label(verified) == "S$12.50 (verified SGD)"
    assert "unavailable" in app._price_label(unverified)


def test_steam_review_display_uses_review_api_data_only():
    """Review presentation reads Steam totals, not the separate Metacritic score."""
    game = {
        "metacritic": {"score": 99},
        "steam_reviews": {
            "review_score_desc": "Very Positive",
            "total_positive": 900,
            "total_negative": 100,
            "total_reviews": 1000,
        },
    }

    assert app._steam_review_label(game) == (
        "Very Positive; 90.0% positive from 1,000 Steam reviews"
    )
    assert app._steam_review_label({"metacritic": {"score": 100}}) == (
        "Steam user-review summary unavailable"
    )


def test_gemini_preference_failure_stops_before_steam_search(monkeypatch):
    """The app does not search Steam when Gemini fails to extract preferences."""
    searches = []

    def fail_extraction(_user_input):
        raise GeminiServiceError("Gemini is unavailable.")

    monkeypatch.setattr(app, "extract_preferences", fail_extraction)
    monkeypatch.setattr(app, "search_games", lambda term: searches.append(term))

    with pytest.raises(GeminiServiceError, match="unavailable"):
        app._run_recommendation("I like RPGs.")

    assert searches == []


@pytest.mark.parametrize(
    ("user_input", "classification", "expected_message"),
    [
        (
            "How can I make a loop in Python?",
            "out_of_scope",
            "only helps discover video games",
        ),
        (
            "I like cooking.",
            "ambiguous",
            "Are you looking for video game recommendations",
        ),
    ],
)
def test_non_discovery_intents_stop_before_extraction_and_steam(
    monkeypatch,
    user_input,
    classification,
    expected_message,
):
    """Out-of-scope and unclear messages never enter the discovery pipeline."""
    calls = {"extraction": 0, "steam": 0, "ranking": 0}
    monkeypatch.setattr(
        app,
        "classify_request_intent",
        lambda _input, **_kwargs: (
            RequestIntent(
                classification=classification,
                uses_previous_request=False,
            ),
            "test-intent-model",
        ),
    )
    monkeypatch.setattr(
        app,
        "extract_preferences",
        lambda *_args, **_kwargs: calls.__setitem__(
            "extraction",
            calls["extraction"] + 1,
        ),
    )
    monkeypatch.setattr(
        app,
        "_fetch_candidate_games",
        lambda _terms: calls.__setitem__("steam", calls["steam"] + 1),
    )
    monkeypatch.setattr(
        app,
        "recommend_games",
        lambda *_args, **_kwargs: calls.__setitem__(
            "ranking",
            calls["ranking"] + 1,
        ),
    )

    result = app._run_recommendation(user_input)

    assert result["intent_classification"] == classification
    assert expected_message in result["intent_message"]
    assert calls == {"extraction": 0, "steam": 0, "ranking": 0}


def test_unusual_and_mixed_preferences_are_not_treated_as_out_of_scope(
    monkeypatch,
):
    """Unusual preferences reach validation; they are not rejected by intent."""
    preferences = _preferences(
        genres=["horror", "action-adventure"],
        gameplay_preferences=["relaxing", "farming", "fishing"],
        multiplayer_preferences=["multiplayer"],
        minimum_price=300,
        max_budget=None,
        single_player_preference=None,
    )
    fetched_terms = []
    monkeypatch.setattr(
        app,
        "classify_request_intent",
        lambda *_args, **_kwargs: (
            RequestIntent(
                classification="game_discovery",
                uses_previous_request=False,
            ),
            "test-intent-model",
        ),
    )
    monkeypatch.setattr(
        app,
        "extract_preferences",
        lambda _input: (preferences, "test-preference-model"),
    )
    monkeypatch.setattr(
        app,
        "_fetch_candidate_games",
        lambda terms: (fetched_terms.extend(terms) or [], [], [], {}),
    )

    result = app._run_recommendation(
        "I want a game that includes horror multiplayer action-adventure "
        "relaxing farming fishing that is above 300 SGD."
    )

    assert result["intent_classification"] == "game_discovery"
    assert result["preferences"] == preferences
    assert result["preferences"].minimum_price == 300
    assert result["preferences"].maximum_price is None
    assert result["preferences"].genres == ["horror", "action-adventure"]
    assert result["preferences"].gameplay_preferences == [
        "relaxing",
        "farming",
        "fishing",
    ]
    assert result["preferences"].multiplayer_preferences == ["multiplayer"]
    assert fetched_terms


def test_reference_game_request_is_discovery_without_recommendation_verb(
    monkeypatch,
):
    """A named game comparison reaches preference extraction and Steam search."""
    preferences = _preferences(
        reference_games=["Bloons TD 6"],
        genres=[],
        gameplay_preferences=[],
    )
    extracted_inputs = []
    searched_terms = []
    monkeypatch.setattr(
        app,
        "extract_preferences",
        lambda text: (extracted_inputs.append(text) or preferences, "test-model"),
    )
    monkeypatch.setattr(
        app,
        "_fetch_candidate_games",
        lambda terms: (searched_terms.extend(terms) or [], [], [], {}),
    )

    result = app._run_recommendation("I want a game similar to Bloons TD 6.")

    assert result["intent_classification"] == "game_discovery"
    assert extracted_inputs == ["I want a game similar to Bloons TD 6."]
    assert "Bloons TD 6" in searched_terms


def test_conflicting_modes_preserve_preferences_and_stop_before_steam(monkeypatch):
    """Contradictory player modes prompt clarification without losing values."""
    preferences = _preferences(
        single_player_preference=True,
        multiplayer_preferences=["multiplayer"],
    )
    steam_calls = []
    monkeypatch.setattr(
        app,
        "extract_preferences",
        lambda _input: (preferences, "test-preference-model"),
    )
    monkeypatch.setattr(
        app,
        "_fetch_candidate_games",
        lambda _terms: steam_calls.append(True),
    )

    result = app._run_recommendation(
        "I want a single-player multiplayer game."
    )

    assert result["preferences"] == preferences
    assert any("Single-player and multiplayer" in item
               for item in result["preference_conflicts"])
    assert steam_calls == []


def test_followup_intent_preserves_previous_discovery_request(monkeypatch):
    """A follow-up sends combined context, latest text, and saved price fields."""
    preferences = _preferences(max_budget=30)
    extraction_calls = []
    previous_request = "Find challenging single-player RPGs under SGD 30."
    followup = "Exclude games with turn-based combat."
    monkeypatch.setattr(
        app,
        "classify_request_intent",
        lambda _input, **kwargs: (
            RequestIntent(
                classification="game_discovery",
                uses_previous_request=kwargs["previous_request"] is not None,
            ),
            "test-intent-model",
        ),
    )

    def capture_extraction(text, **kwargs):
        extraction_calls.append((text, kwargs))
        return preferences, "test-preference-model"

    monkeypatch.setattr(app, "extract_preferences", capture_extraction)
    monkeypatch.setattr(
        app,
        "_fetch_candidate_games",
        lambda _terms: ([], [], [], {}),
    )

    result = app._run_recommendation(
        followup,
        previous_request=previous_request,
        previous_price_constraints={
            "minimum_price": preferences.minimum_price,
            "maximum_price": preferences.maximum_price,
            "target_price": preferences.target_price,
            "currency": preferences.currency,
        },
    )

    assert extraction_calls == [
        (
            "Previous game-discovery request: "
            "Find challenging single-player RPGs under SGD 30.\n\n"
            "Additional preferences or corrections: "
            "Exclude games with turn-based combat.",
            {
                "price_input": followup,
                "previous_price_constraints": {
                    "minimum_price": preferences.minimum_price,
                    "maximum_price": preferences.maximum_price,
                    "target_price": preferences.target_price,
                    "currency": preferences.currency,
                },
            },
        )
    ]
    assert result["source_request"] == extraction_calls[0][0]
    assert result["intent_classification"] == "game_discovery"


def test_main_persists_only_validated_price_fields_for_followups(monkeypatch):
    """Streamlit session state retains only prices and forwards them next turn."""
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from services import gemini_service, steam_service

    extraction_calls = []
    preferences = _preferences(
        minimum_price=10,
        max_budget=30,
        target_price=20,
        currency="SGD",
    )
    monkeypatch.setattr(
        gemini_service,
        "classify_request_intent",
        lambda _input, **kwargs: (
            RequestIntent(
                classification="game_discovery",
                uses_previous_request=bool(kwargs.get("previous_request")),
            ),
            "test-intent-model",
        ),
    )

    def fake_extract(text, **kwargs):
        extraction_calls.append((text, kwargs))
        return preferences, "test-preference-model"

    monkeypatch.setattr(gemini_service, "extract_preferences", fake_extract)
    monkeypatch.setattr(steam_service, "search_games", lambda _term: [])

    app_test = AppTest.from_file(
        Path(__file__).resolve().parents[1] / "app.py"
    ).run()
    app_test.text_area[0].set_value("Find RPGs under SGD 30.")
    app_test.button[0].click().run()

    saved_prices = app_test.session_state["playfinder_last_price_constraints"]
    assert saved_prices == {
        "minimum_price": 10,
        "maximum_price": 30,
        "target_price": 20,
        "currency": "SGD",
    }

    followup = "Actually, keep it under SGD 20."
    app_test.text_area[0].set_value(followup)
    app_test.button[0].click().run()

    assert extraction_calls[1][1]["price_input"] == followup
    assert extraction_calls[1][1]["previous_price_constraints"] == saved_prices


def test_explanation_failure_keeps_ranked_steam_results(monkeypatch):
    """An explanation outage does not remove already ranked Steam results."""
    preferences = _preferences()
    game = {
        "name": "Real Steam result",
        "steam_appid": 123,
        "price_verified_sgd": True,
        "price_overview": {
            "currency": "SGD",
            "final": 1000,
            "final_formatted": "S$10.00",
        },
        "genres": ["RPG"],
        "categories": ["Single-player"],
    }

    monkeypatch.setattr(
        app,
        "extract_preferences",
        lambda _input: (preferences, "test-model"),
    )
    monkeypatch.setattr(
        app,
        "_fetch_candidate_games",
        lambda _terms: ([game], [], [], {}),
    )

    def fail_explanation(*_args):
        raise GeminiServiceError("Gemini is unavailable.")

    monkeypatch.setattr(app, "explain_recommendations", fail_explanation)

    result = app._run_recommendation("I like RPGs.")

    assert result["recommendations"][0]["steam_appid"] == 123
    assert result["explanation"] is None
    assert "temporarily unavailable" in result["explanation_error"]


def test_previous_session_ids_are_passed_to_deterministic_ranking(monkeypatch):
    """The app threads session-local repeat history into recommendation ranking."""
    preferences = _preferences()
    observed = {}

    monkeypatch.setattr(
        app,
        "extract_preferences",
        lambda _input: (preferences, "test-model"),
    )
    monkeypatch.setattr(
        app,
        "_fetch_candidate_games",
        lambda _terms: ([{"name": "Game", "steam_appid": 123}], [], [], {}),
    )

    def fake_recommend(_preferences, _games, *, limit, previously_recommended_app_ids):
        observed["limit"] = limit
        observed["previous_ids"] = previously_recommended_app_ids
        return {
            "recommendations": [],
            "price_unverified": [],
            "excluded": [],
            "pipeline_counts": {},
        }

    monkeypatch.setattr(app, "recommend_games", fake_recommend)

    app._run_recommendation(
        "I like RPGs.",
        previously_recommended_app_ids={123, 456},
    )

    assert observed == {
        "limit": app.MAX_RECOMMENDATIONS,
        "previous_ids": {123, 456},
    }


@pytest.mark.parametrize(
    ("counts", "price_unverified", "price_overrides", "expected"),
    [
        (
            {"discovered": 0, "within_budget": 0, "review_data_available": 0},
            [],
            {},
            "No games were discovered",
        ),
        (
            {"discovered": 3, "within_budget": 0, "review_data_available": 0},
            [],
            {},
            "No discovered games have a verified SGD price",
        ),
        (
            {
                "discovered": 2,
                "within_price_constraints": 0,
                "review_data_available": 0,
            },
            [],
            {"minimum_price": 5, "max_budget": None},
            "No discovered games have a verified SGD price at or above",
        ),
        (
            {"discovered": 3, "within_budget": 1, "review_data_available": 0},
            [],
            {},
            "Steam review data is unavailable or incomplete",
        ),
        (
            {"discovered": 3, "within_budget": 1, "review_data_available": 1},
            [],
            {},
            "none meet the requested Steam review-quality threshold",
        ),
    ],
)
def test_empty_results_explain_the_filtering_stage(
    counts,
    price_unverified,
    price_overrides,
    expected,
):
    """Empty states distinguish discovery, price, review-data, and rating failures."""
    preference_values = {
        "genres": [],
        "gameplay_preferences": [],
        "max_budget": 5,
        "minimum_review_quality": "Very Positive",
    }
    preference_values.update(price_overrides)
    result = {
        "preferences": _preferences(**preference_values),
        "pipeline_counts": counts,
        "price_unverified": price_unverified,
    }

    assert expected in app._empty_results_message(result)


@pytest.mark.parametrize(
    ("counts", "detail_error_count", "price_unverified", "expected"),
    [
        (
            {
                "discovered": 0,
                "search_results_returned": 0,
                "unique_app_ids": 0,
                "successful_app_detail_responses": 0,
            },
            0,
            [],
            "Steam search returned no game candidates.",
        ),
        (
            {
                "discovered": 0,
                "search_results_returned": 3,
                "unique_app_ids": 3,
                "successful_app_detail_responses": 0,
            },
            3,
            [],
            "their app details could not be retrieved",
        ),
        (
            {
                "discovered": 1,
                "verified_sgd_prices": 0,
                "missing_prices": 1,
                "unexpected_currencies": 0,
                "malformed_price_data": 0,
                "within_price_constraints": 0,
            },
            0,
            [{"name": "Unknown"}],
            "candidate prices were unavailable or incomplete",
        ),
        (
            {
                "discovered": 1,
                "verified_sgd_prices": 0,
                "missing_prices": 0,
                "unexpected_currencies": 1,
                "malformed_price_data": 0,
                "within_price_constraints": 0,
            },
            0,
            [{"name": "USD"}],
            "different currency",
        ),
        (
            {
                "discovered": 2,
                "verified_sgd_prices": 2,
                "verified_price_over_budget": 2,
                "within_price_constraints": 0,
            },
            0,
            [],
            "none were at or below your S$5.00 maximum",
        ),
        (
            {
                "discovered": 1,
                "verified_sgd_prices": 1,
                "within_price_constraints": 1,
                "eligible_after_filters": 0,
            },
            0,
            [],
            "none passed your other preferences",
        ),
    ],
)
def test_empty_results_distinguish_steam_and_filtering_stages(
    counts,
    detail_error_count,
    price_unverified,
    expected,
):
    """Distinct retrieval and price outcomes receive accurate empty messages."""
    result = {
        "preferences": _preferences(max_budget=5),
        "pipeline_counts": counts,
        "price_unverified": price_unverified,
        "detail_error_count": detail_error_count,
    }

    assert expected in app._empty_results_message(result)


def test_recommendation_history_is_bounded_and_moves_recent_ids_to_end():
    """The session history preserves recent unique App IDs without persistence."""
    history = list(range(1, app.MAX_PREVIOUS_APP_IDS + 1))

    updated = app._merge_recommendation_history(
        history,
        [{"steam_appid": 3}, {"steam_appid": 60}, {"steam_appid": 60}],
    )

    assert len(updated) == app.MAX_PREVIOUS_APP_IDS
    assert updated[-2:] == [3, 60]
    assert len(set(updated)) == len(updated)

