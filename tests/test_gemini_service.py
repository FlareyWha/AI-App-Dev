"""Offline tests for Gemini fallback and structured recommendation helpers."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.genai.errors import ClientError
from pydantic import ValidationError

import config
from modules.recommendation import find_preference_conflicts
from services import gemini_client, gemini_explanations, gemini_service
from services.gemini_service import (
    GamePreferences,
    GeminiServiceError,
    IntentClassificationError,
    PreferenceExtractionError,
    RequestIntent,
    classify_request_intent,
    create_client,
    explain_recommendations,
    extract_preferences,
    generate_with_fallback,
)


def _client_with_models(*models):
    """Create a mock client whose model listing returns the supplied models."""
    client = Mock()
    client.models.list.return_value = list(models)
    return client


def _preference_data(**overrides):
    """Return a complete preference payload with caller-selected overrides."""
    data = {
        "reference_games": [],
        "genres": ["RPG"],
        "gameplay_preferences": ["challenging combat"],
        "multiplayer_preferences": [],
        "excluded_features": [],
        "maximum_budget": 30,
        "minimum_price": None,
        "target_price": None,
        "currency": "SGD",
        "minimum_review_quality": None,
        "minimum_review_count": None,
        "single_player_preference": True,
        "supports_both_player_modes": False,
    }
    data.update(overrides)
    return data


def _extract_with_payload(monkeypatch, user_text, payload, **kwargs):
    """Run preference extraction against a deterministic structured response."""
    monkeypatch.setattr(
        gemini_client,
        "CANDIDATE_MODELS",
        ("gemini-price-model",),
    )
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-price-model", supported_actions=None)
    )
    client.models.generate_content.return_value = SimpleNamespace(
        text=None,
        parsed=payload,
    )
    preferences, _ = extract_preferences(
        user_text,
        client=client,
        **kwargs,
    )
    return preferences


def _price_constraints(preferences):
    """Return only the validated price fields saved for follow-up requests."""
    return {
        field: getattr(preferences, field)
        for field in gemini_service.PRICE_CONSTRAINT_FIELDS
    }


def test_create_client_requires_key_and_uses_bounded_sdk_options(monkeypatch):
    """Client setup rejects a missing key and configures finite timeout/retries."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    with pytest.raises(GeminiServiceError, match="GEMINI_API_KEY is missing"):
        create_client()

    client_factory = Mock(return_value=Mock())
    monkeypatch.setattr(gemini_service.genai, "Client", client_factory)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "unit-test-key")
    client = create_client()

    assert client is client_factory.return_value
    assert client_factory.call_args.kwargs["api_key"] == "unit-test-key"
    http_options = client_factory.call_args.kwargs["http_options"]
    assert http_options.timeout == config.GEMINI_REQUEST_TIMEOUT_MS
    assert http_options.retry_options.attempts == 1


def test_model_fallback_prefers_available_candidates_and_skips_unsupported():
    """Fallback uses listed generateContent models in configured order."""
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-model-a", supported_actions=None),
        SimpleNamespace(
            name="models/gemini-model-b",
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(name="models/embed-only", supported_actions=["embedContent"]),
        SimpleNamespace(
            name="models/antigravity-preview-agent",
            supported_actions=["generateContent"],
        ),
    )
    client.models.generate_content.side_effect = [
        RuntimeError("api-key=do-not-expose"),
        SimpleNamespace(text="grounded response", parsed=None),
    ]

    response, model_id = generate_with_fallback(
        client,
        "request",
        candidate_models=(
            "not-listed",
            "gemini-model-b",
            "gemini-model-a",
            "antigravity-preview-agent",
        ),
    )

    assert response.text == "grounded response"
    assert model_id == "gemini-model-a"
    assert [
        call.kwargs["model"]
        for call in client.models.generate_content.call_args_list
    ] == ["gemini-model-b", "gemini-model-a"]


def test_model_fallback_does_not_try_unconfigured_available_models():
    """Only configured standard models are attempted when an available match exists."""
    client = _client_with_models(
        SimpleNamespace(
            name="models/gemini-model-a",
            supported_actions=["generateContent"],
        ),
        SimpleNamespace(
            name="models/gemini-unconfigured",
            supported_actions=["generateContent"],
        ),
    )
    client.models.generate_content.return_value = SimpleNamespace(
        text="response",
        parsed=None,
    )

    _, model_id = generate_with_fallback(
        client,
        "request",
        candidate_models=("gemini-model-a",),
    )

    assert model_id == "gemini-model-a"
    assert client.models.generate_content.call_count == 1


def test_all_model_failures_are_summarized_without_raw_error_text(caplog):
    """Failure messages identify status but never expose arbitrary SDK messages."""
    client = Mock()
    client.models.list.side_effect = RuntimeError("api-key=secret-value")
    client.models.generate_content.side_effect = RuntimeError("api-key=secret-value")

    with pytest.raises(GeminiServiceError) as raised:
        generate_with_fallback(
            client,
            "request",
            candidate_models=("candidate-a", "candidate-b"),
        )

    message = str(raised.value)
    assert "secret-value" not in message
    assert "secret-value" not in caplog.text
    assert "RuntimeError" in message
    assert "quota exhaustion" in message
    assert client.models.generate_content.call_count == 2


def test_http_400_preserves_api_error_and_does_not_try_another_model(monkeypatch):
    """Malformed requests stop on HTTP 400 and expose sanitized API details."""
    monkeypatch.setenv("GEMINI_API_KEY", "sensitive-test-key")
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-model-a", supported_actions=None),
        SimpleNamespace(name="models/gemini-model-b", supported_actions=None),
    )
    client.models.generate_content.side_effect = ClientError(
        400,
        {
            "error": {
                "code": 400,
                "status": "INVALID_ARGUMENT",
                "message": (
                    "Invalid response schema; request used "
                    "?key=sensitive-test-key"
                ),
            }
        },
    )

    with pytest.raises(GeminiServiceError) as raised:
        generate_with_fallback(
            client,
            "request",
            candidate_models=("gemini-model-a", "gemini-model-b"),
        )

    message = str(raised.value)
    assert "HTTP 400" in message
    assert "INVALID_ARGUMENT" in message
    assert "Invalid response schema" in message
    assert "sensitive-test-key" not in message
    assert client.models.generate_content.call_count == 1


def test_preference_extraction_validates_schema_and_reports_model(monkeypatch):
    """Preference extraction returns validated values and the successful model."""
    monkeypatch.setattr(
        gemini_client,
        "CANDIDATE_MODELS",
        ("gemini-preference-model",),
    )
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-preference-model", supported_actions=None)
    )
    client.models.generate_content.return_value = SimpleNamespace(
        text=None,
        parsed=_preference_data(),
    )

    preferences, model_id = extract_preferences(
        "I like RPGs and challenging combat. Budget SGD 30.",
        client=client,
    )

    assert preferences == GamePreferences.model_validate(_preference_data())
    assert preferences.max_budget == 30
    assert model_id == "gemini-preference-model"
    preference_contents = json.loads(
        client.models.generate_content.call_args.kwargs["contents"]
    )
    assert preference_contents == {
        "task": "preference_extraction",
        "user_message": "I like RPGs and challenging combat. Budget SGD 30.",
    }
    generation_config = client.models.generate_content.call_args.kwargs["config"]
    assert generation_config.response_mime_type == "application/json"
    assert generation_config.system_instruction == config.PLAYFINDER_SYSTEM_PROMPT
    assert (
        generation_config.response_json_schema
        == GamePreferences.model_json_schema()
    )
    assert {
        "maximum_price",
        "minimum_price",
        "target_price",
        "minimum_review_quality",
        "minimum_review_count",
        "reference_games",
        "genres",
        "gameplay_preferences",
        "multiplayer_preferences",
    }.issubset(generation_config.response_json_schema["properties"])
    assert generation_config.response_schema is None


@pytest.mark.parametrize(
    ("user_text", "minimum", "maximum", "target"),
    [
        ("I want a game above SGD 300.", 300, None, None),
        ("Recommend relaxing farming games below SGD 20.", None, 20, None),
        ("I want a game around SGD 30.", None, None, 30),
        ("I want a game exactly SGD 30.", 30, 30, None),
        ("I want a game between SGD 20 and SGD 30.", 20, 30, 25),
    ],
)
def test_price_extraction_preserves_direction_and_separate_bounds(
    monkeypatch,
    user_text,
    minimum,
    maximum,
    target,
):
    """Explicit price language is mapped to the matching constraint fields."""
    preferences = _extract_with_payload(
        monkeypatch,
        user_text,
        _preference_data(
            minimum_price=None,
            maximum_budget=None,
            target_price=None,
            currency=None,
        ),
    )

    assert preferences.minimum_price == minimum
    assert preferences.maximum_price == maximum
    assert preferences.target_price == target
    assert preferences.currency == "SGD"


def test_price_extraction_does_not_invent_constraints_when_none_are_stated(
    monkeypatch,
):
    """Unstated prices from model output are cleared instead of becoming limits."""
    monkeypatch.setattr(
        gemini_client,
        "CANDIDATE_MODELS",
        ("gemini-price-model",),
    )
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-price-model", supported_actions=None)
    )
    client.models.generate_content.return_value = SimpleNamespace(
        text=None,
        parsed=_preference_data(
            minimum_price=5,
            maximum_budget=10,
            target_price=8,
        ),
    )

    preferences, _ = extract_preferences(
        "I want a horror game with fishing and farming.",
        client=client,
    )

    assert preferences.minimum_price is None
    assert preferences.maximum_price is None
    assert preferences.target_price is None
    assert preferences.currency is None


@pytest.mark.parametrize("user_text", ["free games", "free-to-play games"])
def test_free_game_intent_sets_zero_budget_and_clears_other_price_fields(
    monkeypatch,
    user_text,
):
    """Free-game wording is a local zero-price constraint, not an AI guess."""
    preferences = _extract_with_payload(
        monkeypatch,
        user_text,
        _preference_data(
            minimum_price=10,
            maximum_budget=25,
            target_price=20,
            currency="USD",
        ),
    )

    assert preferences.minimum_price is None
    assert preferences.maximum_price == 0
    assert preferences.target_price is None
    assert preferences.currency == "SGD"


def test_price_intent_preserves_model_constraints_without_local_replacement(
    monkeypatch,
):
    """Price-related wording not covered by the local parser keeps valid AI data."""
    preferences = _extract_with_payload(
        monkeypatch,
        "I want a well-priced RPG.",
        _preference_data(
            minimum_price=5,
            maximum_budget=25,
            target_price=15,
            currency="SGD",
        ),
    )

    assert preferences.minimum_price == 5
    assert preferences.maximum_price == 25
    assert preferences.target_price == 15
    assert preferences.currency == "SGD"


def test_range_and_additional_price_bound_are_combined(monkeypatch):
    """All stated range and cap constraints contribute to the final interval."""
    preferences = _extract_with_payload(
        monkeypatch,
        "Between SGD 10 and SGD 50, ideally under SGD 25.",
        _preference_data(
            minimum_price=None,
            maximum_budget=None,
            target_price=None,
            currency=None,
        ),
    )

    assert preferences.minimum_price == 10
    assert preferences.maximum_price == 25
    assert preferences.target_price == 17.5
    assert preferences.currency == "SGD"


def test_reversed_range_is_reported_as_a_preference_conflict(monkeypatch):
    """The parser preserves reversed range direction for the conflict validator."""
    preferences = _extract_with_payload(
        monkeypatch,
        "Between SGD 30 and SGD 20.",
        _preference_data(
            minimum_price=None,
            maximum_budget=None,
            target_price=None,
            currency=None,
        ),
    )

    assert preferences.minimum_price == 30
    assert preferences.maximum_price == 20
    assert find_preference_conflicts(preferences)


def test_multiple_different_target_prices_require_clarification(monkeypatch):
    """Different target prices are not silently reduced to whichever came last."""
    with pytest.raises(
        PreferenceExtractionError,
        match="Multiple different target prices",
    ):
        _extract_with_payload(
            monkeypatch,
            "Around SGD 20 and around SGD 30.",
            _preference_data(),
        )


@pytest.mark.parametrize(
    ("user_text", "expected_maximum", "expected_currency"),
    [
        ("Below SGD 20.", 20, "SGD"),
        ("Below S$20.", 20, "SGD"),
        ("Below $20.", 20, "$"),
        ("Below 20 dollars.", 20, "DOLLARS"),
        ("Below CAD 20.", 20, "CAD"),
        ("Under SGD 1,000.", 1000, "SGD"),
        ("Under S$1,200.50.", 1200.5, "SGD"),
    ],
)
def test_price_amounts_and_currency_markers_are_normalized(
    monkeypatch,
    user_text,
    expected_maximum,
    expected_currency,
):
    """Thousands separators, decimals, and explicit currency remain accurate."""
    preferences = _extract_with_payload(
        monkeypatch,
        user_text,
        _preference_data(
            minimum_price=None,
            maximum_budget=None,
            target_price=None,
            currency=None,
        ),
    )

    assert preferences.maximum_price == expected_maximum
    assert preferences.currency == expected_currency
    if expected_currency != "SGD":
        assert find_preference_conflicts(preferences)


@pytest.mark.parametrize(
    "user_text",
    ["Under SGD 1,00.", "Under SGD 1,000.123."],
)
def test_malformed_price_number_format_is_rejected(monkeypatch, user_text):
    """Malformed grouping and unsupported precision do not parse partially."""
    with pytest.raises(
        PreferenceExtractionError,
        match="valid thousands separators",
    ):
        _extract_with_payload(monkeypatch, user_text, _preference_data())


@pytest.mark.parametrize(
    ("user_text", "error_message"),
    [
        ("Under SGD -20.", "cannot be negative"),
        ("give me a game that is below -100sgd", "cannot be negative"),
        (f"Under SGD {'9' * 400}.", "finite number"),
    ],
)
def test_invalid_price_amount_values_are_rejected(
    monkeypatch,
    user_text,
    error_message,
):
    """Negative and non-finite numeric conversions cannot become constraints."""
    with pytest.raises(PreferenceExtractionError, match=error_message):
        _extract_with_payload(monkeypatch, user_text, _preference_data())


def test_invalid_saved_price_state_is_rejected_before_gemini_request():
    """Corrupt session price state is surfaced before contacting Gemini."""
    client = Mock()

    with pytest.raises(
        PreferenceExtractionError,
        match="Saved price preferences are invalid",
    ):
        extract_preferences(
            "Exclude turn-based combat.",
            client=client,
            price_input="Exclude turn-based combat.",
            previous_price_constraints={"maximum_price": -1},
        )

    client.models.generate_content.assert_not_called()


@pytest.mark.parametrize(
    ("previous_values", "latest_input", "expected_minimum", "expected_maximum"),
    [
        (
            {"minimum_price": 10, "maximum_budget": 30, "target_price": 20},
            "Actually, keep it under SGD 20.",
            10,
            20,
        ),
        (
            {"minimum_price": 10, "maximum_budget": 20, "target_price": 15},
            "Actually, raise the price cap to SGD 40.",
            10,
            40,
        ),
        (
            {"minimum_price": 10, "maximum_budget": 20, "target_price": 15},
            "Actually, I can spend up to 40.",
            10,
            40,
        ),
    ],
)
def test_followup_bounds_replace_only_the_explicit_previous_field(
    monkeypatch,
    previous_values,
    latest_input,
    expected_minimum,
    expected_maximum,
):
    """Follow-up caps can tighten or relax without erasing other saved bounds."""
    previous = GamePreferences.model_validate(
        _preference_data(**previous_values, currency="SGD")
    )
    preferences = _extract_with_payload(
        monkeypatch,
        f"Previous request: under SGD 30. Follow-up: {latest_input}",
        _preference_data(
            minimum_price=None,
            maximum_budget=None,
            target_price=None,
            currency=None,
        ),
        price_input=latest_input,
        previous_price_constraints=_price_constraints(previous),
    )

    assert preferences.minimum_price == expected_minimum
    assert preferences.maximum_price == expected_maximum
    assert preferences.currency == "SGD"


@pytest.mark.parametrize(
    "clear_text",
    ["Remove the price cap.", "No price cap."],
)
def test_followup_can_remove_a_previous_price_cap(monkeypatch, clear_text):
    """An explicit cap-removal phrase clears only the saved maximum."""
    previous = GamePreferences.model_validate(
        _preference_data(
            minimum_price=10,
            maximum_budget=20,
            target_price=15,
            currency="SGD",
        )
    )
    preferences = _extract_with_payload(
        monkeypatch,
        f"Previous request: under SGD 20. {clear_text}",
        _preference_data(
            minimum_price=99,
            maximum_budget=20,
            target_price=99,
            currency="USD",
        ),
        price_input=clear_text,
        previous_price_constraints=_price_constraints(previous),
    )

    assert preferences.minimum_price == 10
    assert preferences.maximum_price is None
    assert preferences.target_price == 15
    assert preferences.currency == "SGD"


def test_followup_without_price_intent_preserves_previous_constraints(monkeypatch):
    """A non-price follow-up does not erase the existing budget."""
    previous = GamePreferences.model_validate(
        _preference_data(
            minimum_price=10,
            maximum_budget=20,
            target_price=15,
            currency="SGD",
        )
    )
    preferences = _extract_with_payload(
        monkeypatch,
        "Previous request: under SGD 20. Avoid turn-based combat.",
        _preference_data(
            minimum_price=None,
            maximum_budget=None,
            target_price=None,
            currency=None,
        ),
        price_input="Avoid turn-based combat.",
        previous_price_constraints=_price_constraints(previous),
    )

    assert preferences.minimum_price == 10
    assert preferences.maximum_price == 20
    assert preferences.target_price == 15
    assert preferences.currency == "SGD"


def test_followup_can_remove_all_previous_price_constraints(monkeypatch):
    """An explicit no-budget request clears every saved price field."""
    previous = GamePreferences.model_validate(
        _preference_data(
            minimum_price=10,
            maximum_budget=20,
            target_price=15,
            currency="SGD",
        )
    )
    preferences = _extract_with_payload(
        monkeypatch,
        "Previous request: between SGD 10 and SGD 20. No budget limit.",
        _preference_data(maximum_budget=20, currency="SGD"),
        price_input="No budget limit.",
        previous_price_constraints=_price_constraints(previous),
    )

    assert preferences.minimum_price is None
    assert preferences.maximum_price is None
    assert preferences.target_price is None
    assert preferences.currency is None


@pytest.mark.parametrize(
    ("user_text", "extracted"),
    [
        (
            "I want a game similar to Bloons TD 6.",
            {
                "reference_games": ["Bloons TD 6"],
                "single_player_preference": None,
            },
        ),
        (
            "I want a game that includes horror multiplayer action-adventure "
            "relaxing farming fishing that is above 300 SGD.",
            {
                "genres": ["horror", "action-adventure"],
                "gameplay_preferences": ["relaxing", "farming", "fishing"],
                "multiplayer_preferences": ["multiplayer"],
                "single_player_preference": None,
                "minimum_price": 300,
                "maximum_budget": None,
                "target_price": None,
            },
        ),
        (
            "I want a horror game with fishing and farming.",
            {
                "genres": ["horror"],
                "gameplay_preferences": ["fishing", "farming"],
                "single_player_preference": None,
            },
        ),
    ],
)
def test_extraction_keeps_reference_genre_gameplay_and_mode_fields_separate(
    monkeypatch,
    user_text,
    extracted,
):
    """Preference values are preserved in their distinct schema fields."""
    monkeypatch.setattr(
        gemini_client,
        "CANDIDATE_MODELS",
        ("gemini-preference-model",),
    )
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-preference-model", supported_actions=None)
    )
    client.models.generate_content.return_value = SimpleNamespace(
        text=None,
        parsed=_preference_data(**extracted),
    )

    preferences, _ = extract_preferences(user_text, client=client)

    for field, expected in extracted.items():
        if field == "maximum_budget":
            assert preferences.maximum_price == expected
        else:
            assert getattr(preferences, field) == expected
    assert find_preference_conflicts(preferences) == []


def test_request_intent_classification_is_structured_and_uses_supplied_context(
    monkeypatch,
):
    """Intent classification is validated before preference extraction."""
    monkeypatch.setattr(
        gemini_client,
        "CANDIDATE_MODELS",
        ("gemini-intent-model",),
    )
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-intent-model", supported_actions=None)
    )
    client.models.generate_content.return_value = SimpleNamespace(
        text=None,
        parsed={
            "classification": "game_discovery",
            "uses_previous_request": True,
        },
    )

    intent, model_id = classify_request_intent(
        "Make it cheaper and avoid multiplayer.",
        previous_request="Find single-player RPGs under SGD 30.",
        client=client,
    )

    assert intent == RequestIntent(
        classification="game_discovery",
        uses_previous_request=True,
    )
    assert model_id == "gemini-intent-model"
    generation_call = client.models.generate_content.call_args.kwargs
    assert generation_call["config"].response_mime_type == "application/json"
    assert (
        generation_call["config"].system_instruction
        == config.PLAYFINDER_SYSTEM_PROMPT
    )
    assert (
        generation_call["config"].response_json_schema
        == RequestIntent.model_json_schema()
    )
    assert json.loads(generation_call["contents"]) == {
        "task": "intent_classification",
        "latest_user_message": "Make it cheaper and avoid multiplayer.",
        "previous_discovery_request": "Find single-player RPGs under SGD 30.",
    }


@pytest.mark.parametrize(
    "classification",
    ["ambiguous", "out_of_scope"],
)
def test_request_intent_parser_accepts_only_supported_categories(classification):
    """The intent response schema prevents unsupported classifications."""
    assert RequestIntent(
        classification=classification,
        uses_previous_request=False,
    ).classification == classification

    with pytest.raises(ValidationError):
        RequestIntent.model_validate(
            {
                "classification": "out_of_scope",
                "uses_previous_request": True,
            }
        )
    with pytest.raises(ValidationError):
        RequestIntent.model_validate(
            {
                "classification": "game_related",
                "uses_previous_request": False,
            }
        )


def test_invalid_intent_response_raises_instead_of_defaulting(monkeypatch):
    """Invalid classification output does not silently enter recommendation flow."""
    monkeypatch.setattr(
        gemini_client,
        "CANDIDATE_MODELS",
        ("gemini-intent-model",),
    )
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-intent-model", supported_actions=None)
    )
    client.models.generate_content.return_value = SimpleNamespace(
        text='{"classification":"maybe","uses_previous_request":false}',
        parsed=None,
    )

    with pytest.raises(
        IntentClassificationError,
        match="invalid request-intent classification",
    ):
        classify_request_intent("I like games.", client=client)


def test_intent_cannot_claim_followup_without_previous_context(monkeypatch):
    """A model cannot trigger context-based extraction without prior context."""
    monkeypatch.setattr(
        gemini_client,
        "CANDIDATE_MODELS",
        ("gemini-intent-model",),
    )
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-intent-model", supported_actions=None)
    )
    client.models.generate_content.return_value = SimpleNamespace(
        text=None,
        parsed={
            "classification": "game_discovery",
            "uses_previous_request": True,
        },
    )

    with pytest.raises(
        IntentClassificationError,
        match="without previous request context",
    ):
        classify_request_intent("Make it cheaper.", client=client)


def test_preference_extraction_rejects_missing_fields_invalid_currency_and_budget(
    monkeypatch,
):
    """Invalid or incomplete model output is reported instead of defaulted."""
    monkeypatch.setattr(
        gemini_client,
        "CANDIDATE_MODELS",
        ("gemini-preference-model",),
    )
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-preference-model", supported_actions=None)
    )
    client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps({"genres": []}),
        parsed=None,
    )

    with pytest.raises(PreferenceExtractionError, match="missing or invalid"):
        extract_preferences("I like games.", client=client)

    client.models.generate_content.return_value = SimpleNamespace(
        text="{invalid json",
        parsed=None,
    )
    with pytest.raises(PreferenceExtractionError, match="invalid JSON"):
        extract_preferences("I like games.", client=client)

    unsupported_currency = GamePreferences.model_validate(
        _preference_data(currency="USD")
    )
    assert unsupported_currency.currency == "USD"
    assert any("explicit SGD" in item
               for item in find_preference_conflicts(unsupported_currency))
    with pytest.raises(ValidationError):
        GamePreferences.model_validate(_preference_data(maximum_budget=-1))
    inconsistent = GamePreferences.model_validate(
        _preference_data(maximum_budget=20, target_price=25)
    )
    assert inconsistent.maximum_price == 20
    assert inconsistent.target_price == 25
    assert any("exceeds the stated maximum" in item
               for item in find_preference_conflicts(inconsistent))
    target_without_bound = GamePreferences.model_validate(
        _preference_data(maximum_budget=None, target_price=5)
    )
    assert target_without_bound.target_price == 5
    with pytest.raises(ValidationError):
        GamePreferences.model_validate(_preference_data(minimum_review_count=-1))


@pytest.mark.parametrize(
    ("requested_quality", "expected_quality"),
    [
        ("high ratings", "Very Positive"),
        ("at least Very Positive reviews", "Very Positive"),
        ("mostly-positive", "Mostly Positive"),
    ],
)
def test_review_quality_preferences_normalize_to_steam_labels(
    requested_quality,
    expected_quality,
):
    """Natural-language quality thresholds normalize to official Steam labels."""
    preferences = GamePreferences.model_validate(
        _preference_data(minimum_review_quality=requested_quality)
    )

    assert preferences.minimum_review_quality == expected_quality


def test_maximum_budget_aliases_remain_compatible_and_optional():
    """Budget extraction accepts the new field and the earlier alias."""
    current_name = GamePreferences.model_validate(
        _preference_data(maximum_budget=5)
    )
    legacy_data = _preference_data()
    legacy_data.pop("maximum_budget")
    legacy_data["max_budget"] = 5
    legacy_name = GamePreferences.model_validate(legacy_data)

    assert current_name.maximum_budget == legacy_name.maximum_budget == 5
    assert current_name.max_budget == legacy_name.max_budget == 5


def test_minimum_maximum_and_target_prices_are_separate_and_optional():
    """Price semantics are represented independently without implied bounds."""
    maximum_only = GamePreferences.model_validate(
        _preference_data(maximum_budget=30)
    )
    around_budget = GamePreferences.model_validate(
        _preference_data(maximum_budget=None, target_price=30)
    )
    range_values = _preference_data()
    range_values.pop("maximum_budget")
    range_values.update(
        minimum_price=20,
        maximum_price=30,
        target_price=25,
    )
    range_midpoint = GamePreferences.model_validate(range_values)

    assert maximum_only.minimum_price is None
    assert maximum_only.maximum_price == 30
    assert maximum_only.target_price is None
    assert around_budget.target_price == 30
    assert around_budget.maximum_price is None
    assert range_midpoint.minimum_price == 20
    assert range_midpoint.maximum_price == 30
    assert range_midpoint.target_price == 25


def test_unstated_preferences_remain_empty_or_none(monkeypatch):
    """Unstated budget, currency, and preferences are not filled in."""
    monkeypatch.setattr(
        gemini_client,
        "CANDIDATE_MODELS",
        ("gemini-preference-model",),
    )
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-preference-model", supported_actions=None)
    )
    payload = {
        "reference_games": [],
        "genres": [],
        "gameplay_preferences": [],
        "excluded_features": [],
        "maximum_budget": None,
        "target_price": None,
        "currency": None,
        "minimum_review_quality": None,
        "minimum_review_count": None,
        "single_player_preference": None,
    }
    client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(payload),
        parsed=None,
    )

    preferences, _ = extract_preferences("I want a good game.", client=client)

    assert preferences.max_budget is None
    assert preferences.currency is None
    assert preferences.genres == []
    assert preferences.single_player_preference is None


def test_explanation_uses_only_selected_games_and_returns_model_id(monkeypatch):
    """JSON explanations are validated and reduced to selected-game prose."""
    monkeypatch.setattr(
        gemini_client,
        "CANDIDATE_MODELS",
        ("gemini-explanation-model",),
    )
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-explanation-model", supported_actions=None)
    )
    client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "task": "recommendation_explanation",
                "explanations": [
                    {
                        "name": "Portal 2",
                        "steam_appid": 620,
                        "price_formatted": "S$20.00",
                        "review_summary": "Very Positive",
                        "explanation": (
                            "It may fit because its supplied genre data "
                            "lists puzzle."
                        ),
                    },
                    {
                        "name": "Not Selected",
                        "steam_appid": 999,
                        "explanation": "This game must not be shown.",
                    },
                ],
            }
        ),
        parsed=None,
    )
    selected_games = [{"steam_appid": 620, "name": "Portal 2", "genres": ["Puzzle"]}]

    explanation, model_id = explain_recommendations(
        GamePreferences.model_validate(_preference_data()),
        selected_games,
        client=client,
    )

    request_data = json.loads(
        client.models.generate_content.call_args.kwargs["contents"]
    )
    assert request_data["task"] == "recommendation_explanation"
    assert request_data["selected_games"] == selected_games
    instruction = (
        client.models.generate_content.call_args.kwargs["config"].system_instruction
    )
    assert instruction == config.PLAYFINDER_SYSTEM_PROMPT
    assert "do not decide whether a game meets" in instruction.lower()
    generation_config = client.models.generate_content.call_args.kwargs["config"]
    assert generation_config.response_mime_type == "application/json"
    assert (
        generation_config.response_json_schema
        == gemini_service.RecommendationExplanations.model_json_schema()
    )
    assert explanation == (
        "Portal 2: It may fit because its supplied genre data lists puzzle."
    )
    assert "Not Selected" not in explanation
    assert "recommendation_explanation" not in explanation
    assert model_id == "gemini-explanation-model"


def test_explanation_does_not_repeat_name_when_body_starts_with_it(monkeypatch):
    """A model-supplied title prefix is not duplicated by our game label."""
    monkeypatch.setattr(
        gemini_explanations,
        "generate_with_fallback",
        lambda *_args, **_kwargs: (
            SimpleNamespace(
                parsed={
                    "explanations": [
                        {
                            "name": "FINAL FANTASY RESONANCE",
                            "steam_appid": 3259780,
                            "explanation": (
                                "FINAL FANTASY RESONANCE is an RPG priced at "
                                "S$67.90 with Overwhelmingly Positive reviews."
                            ),
                        }
                    ]
                }
            ),
            "gemini-test-model",
        ),
    )
    selected_games = [
        {"steam_appid": 3259780, "name": "FINAL FANTASY RESONANCE"}
    ]

    explanation, _ = explain_recommendations(
        GamePreferences.model_validate(_preference_data()),
        selected_games,
        client=Mock(),
    )

    assert explanation == (
        "FINAL FANTASY RESONANCE is an RPG priced at S$67.90 with "
        "Overwhelmingly Positive reviews."
    )


def test_explanation_rejects_output_not_tied_to_a_selected_game(monkeypatch):
    """An explanation for an unknown App ID is never displayed."""
    monkeypatch.setattr(
        gemini_client,
        "CANDIDATE_MODELS",
        ("gemini-explanation-model",),
    )
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-explanation-model", supported_actions=None)
    )
    client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "explanations": [
                    {
                        "name": "Other game",
                        "steam_appid": 999,
                        "explanation": "Unselected game explanation.",
                    }
                ]
            }
        ),
        parsed=None,
    )

    with pytest.raises(
        GeminiServiceError,
        match="no explanations for the selected games",
    ):
        explain_recommendations(
            GamePreferences.model_validate(_preference_data()),
            [{"steam_appid": 620, "name": "Portal 2"}],
            client=client,
        )


def test_explanation_rejects_invalid_structured_output(monkeypatch):
    """Malformed explanation JSON is not passed through to the Streamlit UI."""
    monkeypatch.setattr(
        gemini_client,
        "CANDIDATE_MODELS",
        ("gemini-explanation-model",),
    )
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-explanation-model", supported_actions=None)
    )
    client.models.generate_content.return_value = SimpleNamespace(
        text='{"explanations":[{"name":"Portal 2","steam_appid":"620"}]}',
        parsed=None,
    )

    with pytest.raises(
        GeminiServiceError,
        match="invalid structured explanation data",
    ):
        explain_recommendations(
            GamePreferences.model_validate(_preference_data()),
            [{"steam_appid": 620, "name": "Portal 2"}],
            client=client,
        )


def test_empty_model_response_falls_back_to_next_model():
    """A blank response is a failed attempt and does not become fabricated output."""
    client = _client_with_models(
        SimpleNamespace(name="models/gemini-first", supported_actions=None),
        SimpleNamespace(name="models/gemini-second", supported_actions=None),
    )
    client.models.generate_content.side_effect = [
        SimpleNamespace(text="  ", parsed=None),
        SimpleNamespace(text="usable response", parsed=None),
    ]

    response, model_id = generate_with_fallback(
        client,
        "request",
        candidate_models=("gemini-first", "gemini-second"),
    )

    assert response.text == "usable response"
    assert model_id == "gemini-second"
