"""Tests for deterministic recommendation eligibility and ranking."""

import pytest

from modules.recommendation import find_preference_conflicts, recommend_games


def _preferences(**overrides):
    """Create a valid recommendation preference dictionary."""
    preferences = {
        "reference_games": [],
        "genres": ["RPG"],
        "gameplay_preferences": [],
        "excluded_features": [],
        "multiplayer_preferences": [],
        "supports_both_player_modes": False,
        "max_budget": 20,
        "minimum_price": None,
        "target_price": None,
        "currency": "SGD",
        "minimum_review_quality": None,
        "minimum_review_count": None,
        "single_player_preference": True,
    }
    preferences.update(overrides)
    return preferences


def _game(
    name,
    app_id,
    final_price=1000,
    *,
    currency="SGD",
    verified=True,
    genres=None,
    categories=None,
    description="",
    **overrides,
):
    """Create a normalized Steam game record for tests."""
    return {
        "name": name,
        "steam_appid": app_id,
        "genres": genres if genres is not None else ["RPG"],
        "categories": categories if categories is not None else ["Single-player"],
        "short_description": description,
        "price_verified_sgd": verified,
        "price_status": "verified_sgd" if verified else "unverified_currency",
        "price_overview": {
            "currency": currency,
            "final": final_price,
            "initial": final_price,
            "final_formatted": "S$10.00",
            "initial_formatted": "S$10.00",
            "discount_percent": 0,
        },
        "is_free": False,
        **overrides,
    }


def _steam_reviews(quality, positive, negative):
    """Create review aggregates in the normalized Steam review data shape."""
    return {
        "review_score_desc": quality,
        "total_positive": positive,
        "total_negative": negative,
        "total_reviews": positive + negative,
    }


def test_budget_filters_below_equal_and_above_prices():
    """Verified SGD prices at or below the budget pass; greater prices do not."""
    games = [
        _game("Below", 1, 1999, genres=["RPG"]),
        _game("Equal", 2, 2000, genres=["Puzzle"]),
        _game("Above", 3, 2001, genres=["Action"]),
    ]

    result = recommend_games(_preferences(genres=[]), games)

    assert [game["name"] for game in result["recommendations"]] == ["Below", "Equal"]
    assert result["recommendations"][0]["budget_match"] == "verified"
    assert result["excluded"][0]["game"]["name"] == "Above"
    assert "exceeds maximum price" in result["excluded"][0]["reasons"][0]


def test_minimum_and_maximum_prices_are_independent_hard_filters():
    """Verified SGD prices must satisfy both explicitly supplied bounds."""
    games = [
        _game("Below minimum", 1, 29999, genres=["Action"]),
        _game("At minimum", 2, 30000, genres=["Puzzle"]),
        _game("Inside range", 3, 35000, genres=["Strategy"]),
        _game("At maximum", 4, 40000, genres=["Adventure"]),
        _game("Above maximum", 5, 40001, genres=["Simulation"]),
    ]

    result = recommend_games(
        _preferences(minimum_price=300, maximum_price=400),
        games,
    )

    assert {game["name"] for game in result["recommendations"]} == {
        "At minimum",
        "Inside range",
        "At maximum",
    }
    assert "below minimum price" in result["excluded"][0]["reasons"][0]
    assert "exceeds maximum price" in result["excluded"][1]["reasons"][0]


def test_unverified_price_cannot_satisfy_minimum_price_constraint():
    """Unknown prices are not eligible for minimum-price recommendations."""
    unknown = _game("Unknown", 1)
    unknown["price_overview"] = None
    unknown["price_verified_sgd"] = False

    result = recommend_games(
        _preferences(minimum_price=300, max_budget=None),
        [unknown],
    )

    assert result["recommendations"] == []
    assert result["price_unverified"][0]["name"] == "Unknown"


def test_direct_conflicting_price_bounds_fail_closed():
    """The recommendation layer cannot run with an impossible price interval."""
    with pytest.raises(ValueError, match="Minimum price cannot exceed"):
        recommend_games(
            _preferences(minimum_price=30, maximum_price=20),
            [_game("Any", 1)],
        )


def test_preference_conflicts_preserve_modes_without_rejecting_other_mixes():
    """Only direct mode contradictions are flagged, not genre/gameplay mixes."""
    conflicting = _preferences(
        single_player_preference=True,
        multiplayer_preferences=["multiplayer"],
    )
    mixed_preferences = _preferences(
        genres=["Horror", "Action-adventure"],
        gameplay_preferences=["relaxing", "farming", "fishing"],
    )
    both_modes = _preferences(
        single_player_preference=True,
        multiplayer_preferences=["multiplayer"],
        supports_both_player_modes=True,
    )

    assert any("Single-player and multiplayer" in item
               for item in find_preference_conflicts(conflicting))
    assert find_preference_conflicts(mixed_preferences) == []
    assert find_preference_conflicts(both_modes) == []


def test_missing_or_non_sgd_price_is_not_treated_as_zero_or_compared():
    """Unknown and other-currency prices are separated from budget matches."""
    missing = _game("Missing", 1)
    missing["price_overview"] = None
    missing["price_verified_sgd"] = False
    usd = _game("USD", 2, currency="USD", verified=False)

    result = recommend_games(_preferences(), [missing, usd])

    assert result["recommendations"] == []
    assert [game["name"] for game in result["price_unverified"]] == ["Missing", "USD"]
    assert all(game["budget_match"] == "unknown" for game in result["price_unverified"])


def test_invalid_price_fields_are_not_budget_verified():
    """Malformed final prices and inconsistent verification flags are unverified."""
    invalid_final = _game("Invalid", 1)
    invalid_final["price_overview"]["final"] = -1
    false_flag = _game("Flag mismatch", 2, verified=False)

    result = recommend_games(_preferences(), [invalid_final, false_flag])

    assert result["recommendations"] == []
    assert [game["name"] for game in result["price_unverified"]] == [
        "Flag mismatch",
        "Invalid",
    ]


def test_explicit_free_game_qualifies_but_missing_price_is_not_free():
    """Only Steam's explicit free flag makes missing pricing zero-cost."""
    free = _game("Free", 1)
    free["price_overview"] = None
    free["price_verified_sgd"] = False
    free["price_status"] = "free"
    free["is_free"] = True
    unknown = _game("Unknown", 2)
    unknown["price_overview"] = None
    unknown["price_verified_sgd"] = False
    unknown["is_free"] = None

    result = recommend_games(_preferences(), [free, unknown])

    assert [game["name"] for game in result["recommendations"]] == ["Free"]
    assert result["recommendations"][0]["budget_match"] == "verified"
    assert [game["name"] for game in result["price_unverified"]] == ["Unknown"]


def test_price_pipeline_counts_mixed_verified_unavailable_and_rejected_prices():
    """Price diagnostics separate accepted, unverified, and over-budget data."""
    affordable = _game("Affordable", 1, 500)
    over_budget = _game("Over budget", 2, 501)
    missing = _game("Missing", 3)
    missing["price_overview"] = None
    missing["price_verified_sgd"] = False
    unexpected_currency = _game("USD", 4, 400, currency="USD", verified=False)
    malformed = _game("Malformed", 5)
    malformed["price_overview"]["final"] = -1

    result = recommend_games(
        _preferences(max_budget=5),
        [affordable, over_budget, missing, unexpected_currency, malformed],
    )

    counts = result["pipeline_counts"]
    assert [game["name"] for game in result["recommendations"]] == ["Affordable"]
    assert {
        game["name"]
        for game in result["price_unverified"]
    } == {"Malformed", "Missing", "USD"}
    assert counts["verified_sgd_prices"] == 2
    assert counts["missing_prices"] == 1
    assert counts["unexpected_currencies"] == 1
    assert counts["malformed_price_data"] == 1
    assert counts["verified_price_over_budget"] == 1
    assert counts["eligible_after_filters"] == 1


def test_explicitly_excluded_metadata_removes_game():
    """A directly represented excluded feature makes the game ineligible."""
    game = _game(
        "Competitive title",
        1,
        description="Online competitive multiplayer game.",
    )

    result = recommend_games(
        _preferences(excluded_features=["competitive multiplayer"]),
        [game],
    )

    assert result["recommendations"] == []
    assert "competitive multiplayer" in result["excluded"][0]["reasons"][0]


def test_missing_genre_data_is_not_a_positive_match_and_player_mode_is_unknown():
    """Missing metadata earns no score and cannot confirm single-player mode."""
    game = _game("Unclear", 1, genres=[], categories=[])

    result = recommend_games(_preferences(), [game])

    assert result["recommendations"][0]["recommendation_score"] == 0
    assert result["recommendations"][0]["match_reasons"] == []
    assert result["recommendations"][0]["single_player_match"] == "unknown"


def test_missing_app_id_excludes_candidate():
    """A candidate without a valid Steam App ID cannot be recommended."""
    game = _game("No App ID", None)
    game.pop("steam_appid")

    result = recommend_games(_preferences(), [game])

    assert result["recommendations"] == []
    assert result["excluded"][0]["game"]["name"] == "No App ID"
    assert any("App ID" in reason for reason in result["excluded"][0]["reasons"])


def test_subjective_gameplay_is_only_matched_when_description_states_it():
    """A genre alone cannot imply subjective gameplay characteristics."""
    game = _game("RPG", 1, genres=["RPG"], categories=[], description="")
    preferences = _preferences(
        genres=[],
        gameplay_preferences=["relaxing exploration"],
    )

    without_evidence = recommend_games(preferences, [game])
    game["short_description"] = "A relaxing exploration adventure."
    with_evidence = recommend_games(preferences, [game])

    assert without_evidence["recommendations"][0]["recommendation_score"] == 0
    assert with_evidence["recommendations"][0]["recommendation_score"] == 1
    assert with_evidence["recommendations"][0]["match_reasons"]


def test_ranking_order_and_limit_are_deterministic():
    """Genre, metadata, and explicit player-mode matches rank consistently."""
    broad = _game("Alpha", 1, genres=["RPG"], categories=[])
    matched = _game(
        "Beta",
        2,
        genres=["RPG"],
        categories=["Single-player"],
        description="Challenging combat.",
    )
    games = [
        broad,
        matched,
        *[
            _game(
                f"Extra {index}",
                index + 10,
                genres=["RPG", f"Other {index}"],
                description="Challenging combat.",
            )
            for index in range(6)
        ],
    ]

    result = recommend_games(
        _preferences(gameplay_preferences=["challenging combat"]),
        games,
    )

    assert result["recommendations"][0]["name"] == "Beta"
    assert len(result["recommendations"]) == 5


def test_budget_currency_and_limit_inputs_are_validated():
    """Invalid preferences or result limits fail clearly."""
    with pytest.raises(ValueError, match="must use SGD"):
        recommend_games(_preferences(currency="USD"), [])
    with pytest.raises(ValueError, match="from 1 to 5"):
        recommend_games(_preferences(), [], limit=6)


def test_target_price_ranks_nearby_prices_but_null_target_does_not_rank_by_price():
    """Only an explicit target affects price suitability; maximum remains a hard cap."""
    far = _game("Far", 1, 500, genres=["RPG", "Action"])
    middle = _game("Middle", 2, 2000, genres=["RPG", "Puzzle"])
    near = _game("Near", 3, 2800, genres=["RPG", "Adventure"])

    without_target = recommend_games(
        _preferences(genres=[], max_budget=30),
        [far, middle, near],
    )
    with_target = recommend_games(
        _preferences(genres=[], max_budget=30, target_price=28),
        [far, middle, near],
    )

    assert {
        game["ranking_components"]["target_price_suitability"]
        for game in without_target["recommendations"]
    } == {None}
    assert [game["name"] for game in with_target["recommendations"]] == [
        "Near",
        "Middle",
        "Far",
    ]

    target_without_hard_bound = recommend_games(
        _preferences(genres=[], max_budget=None, target_price=20),
        [
            _game("Below target", 5, 500, genres=["Action"]),
            _game("At target", 6, 2000, genres=["Puzzle"]),
            _game("Above target", 7, 4000, genres=["Adventure"]),
        ],
    )
    assert {
        game["name"] for game in target_without_hard_bound["recommendations"]
    } == {"Below target", "At target", "Above target"}
    assert target_without_hard_bound["excluded"] == []

    over_budget = _game("Over budget", 4, 3001, genres=["RPG", "Strategy"])
    strict_budget_result = recommend_games(
        _preferences(genres=[], max_budget=30, target_price=28),
        [over_budget],
    )
    assert strict_budget_result["recommendations"] == []
    assert "exceeds maximum price" in strict_budget_result["excluded"][0]["reasons"][0]


def test_gameplay_match_outweighs_target_price_proximity():
    """A strong metadata-backed gameplay match beats an exact-price mismatch."""
    gameplay_match = _game(
        "Gameplay match",
        1,
        500,
        genres=["RPG", "Action"],
        description="Challenging combat.",
    )
    price_match = _game(
        "Price match",
        2,
        3000,
        genres=["RPG", "Puzzle"],
        description="Relaxing puzzle gameplay.",
    )
    for game in (gameplay_match, price_match):
        game["steam_reviews"] = _steam_reviews("Very Positive", 900, 100)

    result = recommend_games(
        _preferences(
            gameplay_preferences=["challenging combat"],
            max_budget=30,
            target_price=30,
        ),
        [gameplay_match, price_match],
    )

    assert [game["name"] for game in result["recommendations"]] == [
        "Gameplay match"
    ]


def test_before_after_fixture_shows_gameplay_relevance_improvement():
    """Compare the previous additive score with the new normalized ranking."""
    genre_only = _game(
        "Genre-only RPG",
        1,
        genres=["RPG"],
        description="A fantasy adventure.",
    )
    gameplay_match = _game(
        "Gameplay match",
        2,
        genres=[],
        description="Challenging combat.",
    )
    games = [genre_only, gameplay_match]

    def previous_score(game):
        genre_points = 2 if "RPG" in game["genres"] else 0
        gameplay_points = 1 if "challenging combat" in game["short_description"].lower() else 0
        single_player_points = 2 if "Single-player" in game["categories"] else 0
        return genre_points + gameplay_points + single_player_points

    before = sorted(games, key=previous_score, reverse=True)
    after = recommend_games(
        _preferences(gameplay_preferences=["challenging combat"]),
        games,
    )["recommendations"]

    assert [game["name"] for game in before] == [
        "Genre-only RPG",
        "Gameplay match",
    ]
    assert [game["name"] for game in after] == ["Gameplay match"]


def test_missing_ranking_dimensions_are_not_positive_matches():
    """Absent genre and review evidence are omitted from normalized scoring."""
    game = _game("Unknown metadata", 1, genres=[], categories=[])

    result = recommend_games(
        _preferences(
            genres=["RPG"],
            gameplay_preferences=[],
            max_budget=20,
        ),
        [game],
    )

    components = result["recommendations"][0]["ranking_components"]
    assert components["genre_reference_similarity"] is None
    assert components["steam_review_quality"] is None
    assert components["target_price_suitability"] is None
    assert result["recommendations"][0]["recommendation_score"] == 0


def test_reference_title_only_scores_when_candidate_title_matches():
    """Reference names do not fabricate genre metadata for unrelated candidates."""
    exact = _game("Known Game", 1, genres=[])
    other = _game("Other Game", 2, genres=[])

    result = recommend_games(
        _preferences(
            reference_games=["Known Game"],
            genres=[],
            gameplay_preferences=[],
        ),
        [other, exact],
    )

    assert result["recommendations"][0]["name"] == "Known Game"
    assert result["recommendations"][0]["ranking_components"][
        "genre_reference_similarity"
    ] == 1


def test_duplicate_app_ids_are_removed_before_ranking():
    """Only one recommendation can be returned for a Steam App ID."""
    first = _game("First title", 1, genres=["RPG"])
    duplicate = _game("Duplicate title", 1, genres=["Puzzle"])
    distinct = _game("Distinct title", 2, genres=["Action"])

    result = recommend_games(
        _preferences(genres=[]),
        [first, duplicate, distinct],
    )

    app_ids = [game["steam_appid"] for game in result["recommendations"]]
    assert len(app_ids) == len(set(app_ids))
    assert result["pipeline_counts"]["discovered"] == 2
    assert "Duplicate title" not in [game["name"] for game in result["recommendations"]]


def test_diversity_selection_skips_redundant_profiles_and_returns_fewer_if_needed():
    """Genre/category profiles encourage variety without inventing candidates."""
    first_rpg = _game("First RPG", 1, genres=["RPG"])
    second_rpg = _game("Second RPG", 2, genres=["RPG"])
    puzzle = _game("Puzzle", 3, genres=["Puzzle"])

    result = recommend_games(
        _preferences(genres=[]),
        [first_rpg, second_rpg, puzzle],
    )

    assert [game["name"] for game in result["recommendations"]] == [
        "First RPG",
        "Puzzle",
    ]


def test_previous_recommendations_are_deprioritized_but_not_excluded():
    """A small history penalty avoids a repeat without overriding relevance."""
    previous = _game("Previously shown", 1, 1000, genres=["RPG"])
    new = _game("New game", 2, 980, genres=["Puzzle"])

    result = recommend_games(
        _preferences(genres=[], target_price=10),
        [previous, new],
        previously_recommended_app_ids={1},
    )

    assert [game["steam_appid"] for game in result["recommendations"]] == [2, 1]
    assert (
        result["recommendations"][1]["recommendation_score"]
        > result["recommendations"][0]["recommendation_score"]
    )


def test_explicit_single_player_mode_excludes_confirmed_opposite_mode():
    """Steam categories filter a confirmed incompatible mode, not unknown modes."""
    multiplayer_only = _game(
        "Multiplayer only",
        1,
        genres=["RPG"],
        categories=["Multi-player"],
    )
    unknown_mode = _game("Unknown mode", 2, genres=["RPG"], categories=[])

    result = recommend_games(
        _preferences(single_player_preference=True),
        [multiplayer_only, unknown_mode],
    )

    assert [game["name"] for game in result["recommendations"]] == ["Unknown mode"]
    assert "multi-player only" in result["excluded"][0]["reasons"][0]


def test_request_for_a_game_with_both_modes_requires_both_when_metadata_proves_one():
    """Explicit dual-mode requests exclude records Steam marks as one-mode only."""
    single_only = _game(
        "Single only",
        1,
        genres=["Action"],
        categories=["Single-player"],
    )
    multiplayer_only = _game(
        "Multiplayer only",
        2,
        genres=["Puzzle"],
        categories=["Multi-player"],
    )
    both_modes = _game(
        "Both modes",
        3,
        genres=["RPG"],
        categories=["Single-player", "Multi-player"],
    )
    unknown_modes = _game(
        "Unknown modes",
        4,
        genres=["Adventure"],
        categories=[],
    )

    result = recommend_games(
        _preferences(
            genres=[],
            single_player_preference=True,
            multiplayer_preferences=["multiplayer"],
            supports_both_player_modes=True,
        ),
        [single_only, multiplayer_only, both_modes, unknown_modes],
    )

    assert {game["name"] for game in result["recommendations"]} == {
        "Both modes",
        "Unknown modes",
    }
def test_no_eligible_candidates_returns_no_recommendations():
    """Strict budget filters are preserved when all verified prices exceed them."""
    result = recommend_games(
        _preferences(max_budget=5),
        [_game("Too expensive", 1, 501)],
    )

    assert result["recommendations"] == []
    assert result["price_unverified"] == []
    assert "exceeds maximum price" in result["excluded"][0]["reasons"][0]


def test_very_positive_filter_requires_complete_steam_reviews_and_20_votes():
    """High-rating results require qualifying Steam reviews and the documented floor."""
    highly_rated = _game("Highly rated", 1)
    highly_rated["steam_reviews"] = _steam_reviews("Very Positive", 900, 100)
    lower_quality = _game("Positive", 2)
    lower_quality["steam_reviews"] = _steam_reviews("Positive", 980, 20)
    tiny_sample = _game("Tiny sample", 3)
    tiny_sample["steam_reviews"] = _steam_reviews(
        "Overwhelmingly Positive",
        19,
        0,
    )
    metacritic_only = _game("Metacritic only", 4, metacritic={"score": 100})

    result = recommend_games(
        _preferences(minimum_review_quality="Very Positive"),
        [highly_rated, lower_quality, tiny_sample, metacritic_only],
    )

    assert [game["name"] for game in result["recommendations"]] == ["Highly rated"]
    assert result["recommendations"][0]["steam_positive_percentage"] == 90.0
    assert len(result["excluded"]) == 3
    assert any("at least 20" in reason for reason in result["excluded"][1]["reasons"])
    assert any(
        "unavailable or incomplete" in reason
        for item in result["excluded"]
        for reason in item["reasons"]
    )


def test_explicit_minimum_review_count_is_enforced():
    """A user-specified review count is enforced independently of rating quality."""
    enough = _game("Enough", 1)
    enough["steam_reviews"] = _steam_reviews("Mixed", 400, 100)
    too_few = _game("Too few", 2)
    too_few["steam_reviews"] = _steam_reviews("Very Positive", 99, 0)

    result = recommend_games(
        _preferences(minimum_review_count=100),
        [enough, too_few],
    )

    assert [game["name"] for game in result["recommendations"]] == ["Enough"]


def test_ranking_uses_steam_quality_positive_rate_and_sample_confidence():
    """Same-tier ratings use Wilson confidence, percentage, and count deterministically."""
    smaller = _game("Smaller sample", 1, genres=["RPG", "Action"])
    smaller["steam_reviews"] = _steam_reviews("Very Positive", 100, 0)
    larger = _game("Larger sample", 2, genres=["RPG", "Adventure"])
    larger["steam_reviews"] = _steam_reviews("Very Positive", 990, 10)

    result = recommend_games(
        _preferences(minimum_review_quality="Positive"),
        [smaller, larger],
    )

    assert [game["name"] for game in result["recommendations"]] == [
        "Larger sample",
        "Smaller sample",
    ]


def test_20_to_99_reviews_can_qualify_but_receive_a_sample_warning():
    """Qualifying 20-99 review summaries are eligible and visibly caveated."""
    limited = _game("Limited sample", 1, genres=["RPG", "Action"])
    limited["steam_reviews"] = _steam_reviews("Very Positive", 45, 5)
    normal = _game("Normal sample", 2, genres=["RPG", "Adventure"])
    normal["steam_reviews"] = _steam_reviews("Very Positive", 90, 10)

    result = recommend_games(
        _preferences(minimum_review_quality="Very Positive"),
        [limited, normal],
    )

    assert [game["name"] for game in result["recommendations"]] == [
        "Normal sample",
        "Limited sample",
    ]
    assert "review_sample_warning" not in result["recommendations"][0]
    assert "fewer than 100" in result["recommendations"][1]["review_sample_warning"]


def test_candidate_stage_counts_are_independent_and_deterministic():
    """Diagnostics count verified budget and review stages before ranking."""
    under_budget = _game("Within", 1, 500)
    under_budget["steam_reviews"] = _steam_reviews("Very Positive", 45, 5)
    over_budget = _game("Over", 2, 501)
    over_budget["steam_reviews"] = _steam_reviews(
        "Overwhelmingly Positive",
        200,
        0,
    )
    missing_reviews = _game("No review summary", 3, 300)

    result = recommend_games(
        _preferences(max_budget=5, minimum_review_quality="Very Positive"),
        [under_budget, over_budget, missing_reviews],
    )

    assert result["pipeline_counts"] == {
        "discovered": 3,
        "price_overviews": 3,
        "verified_sgd_prices": 3,
        "missing_prices": 0,
        "missing_price_currencies": 0,
        "unexpected_currencies": 0,
        "malformed_price_data": 0,
        "explicit_free_prices": 0,
        "verified_price_over_budget": 1,
        "verified_price_below_minimum": 0,
        "within_budget": 2,
        "review_summaries": 1,
        "review_data_available": 1,
        "review_count_eligible": 1,
        "meets_quality_threshold": 1,
        "within_price_constraints": 2,
        "eligible_after_filters": 1,
    }

