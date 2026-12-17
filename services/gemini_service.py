"""Gemini client, preference extraction, and grounded explanation service."""

import json
import logging
import os
import re
from collections.abc import Iterable, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    ValidationError,
    field_validator,
    model_validator,
)

import config

logger = logging.getLogger(__name__)

# These standard Gemini model IDs were confirmed through models.list().
CANDIDATE_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
)
MAX_MODEL_ATTEMPTS = 3
_CURRENCY_TOKEN = r"(?:SGD|S\$|USD|US\$|EUR|GBP|[$€£])"
_AMOUNT_TOKEN = r"\d+(?:\.\d{1,2})?"
_PRICE_RANGE_PATTERN = re.compile(
    rf"\b(?:between|from)\s*"
    rf"(?P<currency_1>{_CURRENCY_TOKEN})?\s*(?P<amount_1>{_AMOUNT_TOKEN})"
    rf"\s*(?P<suffix_1>{_CURRENCY_TOKEN})?\s*(?:and|to|[-\u2013])\s*"
    rf"(?P<currency_2>{_CURRENCY_TOKEN})?\s*(?P<amount_2>{_AMOUNT_TOKEN})"
    rf"\s*(?P<suffix_2>{_CURRENCY_TOKEN})?",
    re.IGNORECASE,
)
_PRICE_CONSTRAINT_PATTERN = re.compile(
    rf"\b(?P<relation>no more than|more than|less than|at least|at most|"
    rf"up to|above|over|below|under|minimum(?:\s+price)?|"
    rf"maximum(?:\s+price)?|min(?:imum)?|max(?:imum)?|around|about|"
    rf"approximately|roughly|exactly|precisely|budget|price|cost)\b"
    rf"\s*(?:(?:price|budget|cost|of|is)\s*)?[\s:=]*"
    rf"(?P<currency_before>{_CURRENCY_TOKEN})?\s*"
    rf"(?P<amount>{_AMOUNT_TOKEN})\s*"
    rf"(?P<currency_after>{_CURRENCY_TOKEN})?",
    re.IGNORECASE,
)
_PRICE_CONTEXT_PATTERN = re.compile(
    r"\b(?:price|budget|cost|spend|sgd|dollars?)\b|s\$|[$€£]",
    re.IGNORECASE,
)

class GeminiServiceError(RuntimeError):
    """Raised when Gemini cannot provide a usable response."""


class PreferenceExtractionError(GeminiServiceError):
    """Raised when Gemini's extracted preference data is invalid."""


class IntentClassificationError(GeminiServiceError):
    """Raised when Gemini's request-intent classification is invalid."""


class _EmptyModelResponse(Exception):
    """Internal marker for a model response with no usable content."""


class GamePreferences(BaseModel):
    """Validated preferences extracted from one natural-language request."""

    model_config = ConfigDict(extra="forbid")

    reference_games: list[str]
    genres: list[str]
    gameplay_preferences: list[str]
    multiplayer_preferences: list[str] = Field(default_factory=list)
    excluded_features: list[str]
    minimum_price: FiniteFloat | None = Field(default=None, ge=0)
    maximum_price: FiniteFloat | None = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices(
            "maximum_price",
            "maximum_budget",
            "max_budget",
        ),
    )
    target_price: FiniteFloat | None = Field(default=None, ge=0)
    currency: str | None = None
    minimum_review_quality: str | None
    minimum_review_count: int | None = Field(default=None, ge=0, strict=True)
    single_player_preference: bool | None = None
    supports_both_player_modes: bool = Field(default=False, strict=True)

    @property
    def max_budget(self) -> float | None:
        """Preserve compatibility with callers using the earlier budget name."""
        return self.maximum_price

    @property
    def maximum_budget(self) -> float | None:
        """Preserve compatibility with callers using the former field name."""
        return self.maximum_price

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, value: str | None) -> str | None:
        """Normalize currency without discarding unsupported user input."""
        if value is None:
            return None
        normalized = value.strip().upper()
        if normalized == "S$":
            return "SGD"
        if normalized == "US$":
            return "USD"
        return normalized or None

    @field_validator("minimum_review_quality")
    @classmethod
    def validate_review_quality(cls, value: str | None) -> str | None:
        """Normalize common rating requests to Steam's official labels."""
        if value is None:
            return None
        labels = {
            "overwhelmingly positive": "Overwhelmingly Positive",
            "very positive": "Very Positive",
            "positive": "Positive",
            "mostly positive": "Mostly Positive",
            "mixed": "Mixed",
            "mostly negative": "Mostly Negative",
            "negative": "Negative",
            "very negative": "Very Negative",
            "overwhelmingly negative": "Overwhelmingly Negative",
        }
        normalized = " ".join(value.casefold().replace("-", " ").split())
        if normalized in {"high", "high ratings", "highly rated"}:
            return "Very Positive"
        for suffix in (" or better", " or higher", " reviews"):
            normalized = normalized.removesuffix(suffix)
        if normalized.startswith("at least "):
            normalized = normalized.removeprefix("at least ")
        if normalized not in labels:
            raise ValueError("Review quality must be a Steam review label.")
        return labels[normalized]

class RequestIntent(BaseModel):
    """Validated request-intent classification used before preference extraction."""

    model_config = ConfigDict(extra="forbid")

    classification: Literal["game_discovery", "ambiguous", "out_of_scope"]
    uses_previous_request: bool = Field(strict=True)

    @model_validator(mode="after")
    def validate_previous_request_usage(self) -> "RequestIntent":
        """Only game-discovery follow-ups may rely on prior request context."""
        if self.uses_previous_request and self.classification != "game_discovery":
            raise ValueError(
                "Only game-discovery intent may use previous request context."
            )
        return self


def create_client() -> genai.Client:
    """Create a Gemini client from config or the GEMINI_API_KEY environment variable."""
    api_key = os.getenv("GEMINI_API_KEY") or config.GEMINI_API_KEY
    if not api_key:
        raise GeminiServiceError(
            "GEMINI_API_KEY is missing. Add it to your local .env file."
        )

    try:
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=config.GEMINI_REQUEST_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
    except Exception as error:
        raise GeminiServiceError(
            f"Could not initialize the Gemini client ({type(error).__name__})."
        ) from None


def _normalise_model_name(value: Any) -> str | None:
    """Normalize a Gemini model resource name to a model ID."""
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().removeprefix("models/")


def _available_model_names(client: genai.Client) -> list[str]:
    """List standard Gemini models advertising generateContent support."""
    names = []
    for model in client.models.list():
        name = _normalise_model_name(getattr(model, "name", None))
        if name is None:
            continue
        if not name.startswith(("gemini-", "gemma-")):
            continue

        actions = getattr(model, "supported_actions", None)
        if actions is None:
            actions = getattr(model, "supported_generation_methods", None)
        if actions is not None and "generateContent" not in actions:
            continue
        names.append(name)
    return list(dict.fromkeys(names))


def _build_model_order(
    available: Iterable[str] | None,
    candidates: Sequence[str],
) -> list[str]:
    """Order available configured candidates first, with a bounded fallback."""
    candidate_order = list(dict.fromkeys(
        candidate.strip()
        for candidate in candidates
        if isinstance(candidate, str) and candidate.strip()
    ))
    if available is None:
        return candidate_order[:MAX_MODEL_ATTEMPTS]

    available_order = list(dict.fromkeys(
        name for raw_name in available
        if (name := _normalise_model_name(raw_name)) is not None
    ))
    available_set = set(available_order)
    ordered = [name for name in candidate_order if name in available_set]
    if not ordered:
        ordered = candidate_order
    return ordered[:MAX_MODEL_ATTEMPTS]


def _safe_failure_summary(error: Exception) -> str:
    """Preserve API status details while redacting possible credential values."""
    if isinstance(error, _EmptyModelResponse):
        return "empty response"

    code = getattr(error, "code", None) or getattr(error, "status_code", None)
    status = getattr(error, "status", None)
    message = getattr(error, "message", None)
    if not isinstance(message, str) or not message.strip():
        message = None

    details = []
    if code is not None:
        details.append(f"HTTP {code}")
    if status:
        details.append(str(status))
    summary = f"{type(error).__name__}"
    if details:
        summary += f" ({', '.join(details)})"
    if message:
        api_key = os.getenv("GEMINI_API_KEY") or config.GEMINI_API_KEY
        if api_key:
            message = message.replace(api_key, "[REDACTED]")
        message = re.sub(
            r"(?i)(x-goog-api-key\s*[:=]\s*|[?&]key=|api[_-]?key\s*[:=]\s*)"
            r"[^&\s,;]+",
            r"\1[REDACTED]",
            message,
        )
        summary += f": {message}"
    return summary


def generate_with_fallback(
    client: genai.Client,
    contents: str,
    *,
    system_instruction: str | None = None,
    response_schema: type[BaseModel] | None = None,
    max_output_tokens: int = 1024,
    candidate_models: Sequence[str] | None = None,
) -> tuple[Any, str]:
    """Try available models in order and return the response with its model ID."""
    candidates = CANDIDATE_MODELS if candidate_models is None else candidate_models
    listing_error = None
    try:
        available = _available_model_names(client)
    except Exception as error:
        available = None
        listing_error = _safe_failure_summary(error)

    models_to_try = _build_model_order(available, candidates)
    if not models_to_try:
        raise GeminiServiceError("No Gemini model candidates are configured.")

    failures = []
    if listing_error:
        failures.append(f"model listing: {listing_error}")
        logger.warning("Gemini model listing failed: %s", listing_error)

    generation_config: dict[str, Any] = {
        "system_instruction": system_instruction,
        "max_output_tokens": max_output_tokens,
    }
    if response_schema is not None:
        generation_config["response_mime_type"] = "application/json"
        generation_config["response_json_schema"] = response_schema.model_json_schema()

    for model_id in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=contents,
                config=types.GenerateContentConfig(**generation_config),
            )
            text = getattr(response, "text", None)
            parsed = getattr(response, "parsed", None)
            has_text = isinstance(text, str) and bool(text.strip())
            has_structured_data = response_schema is not None and parsed is not None
            if not has_text and not has_structured_data:
                raise _EmptyModelResponse()
            return response, model_id
        except Exception as error:
            failure = _safe_failure_summary(error)
            failures.append(f"{model_id}: {failure}")
            logger.warning("Gemini model %s failed: %s", model_id, failure)
            status_code = getattr(error, "code", None) or getattr(
                error, "status_code", None
            )
            if status_code == 400:
                raise GeminiServiceError(
                    "Gemini rejected the request with HTTP 400. The request "
                    f"or structured-output configuration is invalid: {failure}"
                ) from None

    summary = "; ".join(failures)
    raise GeminiServiceError(
        "Gemini failed for all attempted models. Check API configuration, "
        "service availability, quota, and network connectivity. Switching "
        "models may not resolve account-wide quota exhaustion or network "
        f"outages. Failures: {summary}"
    )


def _parse_preferences(response: Any) -> GamePreferences:
    """Validate structured SDK output or parse and validate its JSON text."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, BaseModel):
        parsed = parsed.model_dump()
    elif parsed is None:
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise PreferenceExtractionError(
                "Gemini returned no preference data."
            )
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as error:
            raise PreferenceExtractionError(
                "Gemini returned invalid JSON for preferences."
            ) from error

    try:
        return GamePreferences.model_validate(parsed)
    except ValidationError as error:
        raise PreferenceExtractionError(
            "Gemini returned preferences with missing or invalid fields."
        ) from error


def _parse_request_intent(response: Any) -> RequestIntent:
    """Validate structured intent output or its JSON text representation."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, BaseModel):
        parsed = parsed.model_dump()
    elif parsed is None:
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise IntentClassificationError(
                "Gemini returned no request-intent classification."
            )
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as error:
            raise IntentClassificationError(
                "Gemini returned invalid JSON for request intent."
            ) from error

    try:
        return RequestIntent.model_validate(parsed)
    except ValidationError as error:
        raise IntentClassificationError(
            "Gemini returned an invalid request-intent classification."
        ) from error


def classify_request_intent(
    user_input: str,
    *,
    previous_request: str | None = None,
    client: genai.Client | None = None,
) -> tuple[RequestIntent, str]:
    """Classify discovery intent before any preference extraction or Steam work."""
    if not isinstance(user_input, str) or not user_input.strip():
        raise ValueError("Intent input must be a non-empty string.")
    if previous_request is not None and not isinstance(previous_request, str):
        raise ValueError("Previous request context must be a string or None.")

    contents = json.dumps(
        {
            "task": "intent_classification",
            "latest_user_message": user_input.strip(),
            "previous_discovery_request": (
                previous_request.strip()
                if isinstance(previous_request, str) and previous_request.strip()
                else None
            ),
        },
        ensure_ascii=False,
    )
    response, model_id = generate_with_fallback(
        client or create_client(),
        contents,
        system_instruction=config.PLAYFINDER_SYSTEM_PROMPT,
        response_schema=RequestIntent,
        max_output_tokens=128,
    )
    intent = _parse_request_intent(response)
    if intent.uses_previous_request and not (
        isinstance(previous_request, str) and previous_request.strip()
    ):
        raise IntentClassificationError(
            "Gemini marked this as a follow-up without previous request context."
        )
    return intent, model_id


def _currency_code(*tokens: str | None) -> str | None:
    """Normalize explicit currency markers while preserving unsupported ones."""
    for token in tokens:
        if not token:
            continue
        normalized = token.upper()
        if normalized == "S$":
            return "SGD"
        if normalized == "US$":
            return "USD"
        if normalized in {"$", "€", "£"}:
            return {"$": "$", "€": "EUR", "£": "GBP"}[normalized]
        return normalized
    return None


def _as_price(value: str) -> float:
    """Convert a matched decimal price into the preference schema's number."""
    try:
        price = Decimal(value)
    except InvalidOperation as error:
        raise ValueError("Invalid price in request.") from error
    if not price.is_finite() or price < 0:
        raise ValueError("Price must be a non-negative finite number.")
    return float(price)


def _explicit_price_constraints(user_input: str) -> dict[str, Any]:
    """Parse explicit price direction locally so minimums never become caps."""
    range_match = _PRICE_RANGE_PATTERN.search(user_input)
    if range_match:
        currencies = {
            _currency_code(currency)
            for currency in (
                range_match.group("currency_1"),
                range_match.group("suffix_1"),
                range_match.group("currency_2"),
                range_match.group("suffix_2"),
            )
            if currency
        }
        currency = (
            next(iter(currencies))
            if len(currencies) == 1
            else "MIXED" if currencies else None
        )
        first = _as_price(range_match.group("amount_1"))
        second = _as_price(range_match.group("amount_2"))
        return {
            "minimum_price": first,
            "maximum_price": second,
            "target_price": (first + second) / 2,
            "currency": currency or None,
        }

    matches = []
    for match in _PRICE_CONSTRAINT_PATTERN.finditer(user_input):
        context = user_input[max(0, match.start() - 24):match.end() + 16]
        currency = _currency_code(
            match.group("currency_before"),
            match.group("currency_after"),
        )
        if currency is None and not _PRICE_CONTEXT_PATTERN.search(context):
            continue
        matches.append((match, currency))

    if not matches:
        return {
            "minimum_price": None,
            "maximum_price": None,
            "target_price": None,
            "currency": None,
        }

    minimums = []
    maximums = []
    targets = []
    currencies = set()
    for match, currency in matches:
        if currency:
            currencies.add(currency)
        relation = " ".join(match.group("relation").casefold().split())
        amount = _as_price(match.group("amount"))
        if relation in {
            "above",
            "over",
            "more than",
            "at least",
            "minimum",
            "minimum price",
            "min",
            "min price",
        }:
            minimums.append(amount)
        elif relation in {
            "below",
            "under",
            "less than",
            "at most",
            "up to",
            "no more than",
            "maximum",
            "maximum price",
            "max",
            "max price",
        }:
            maximums.append(amount)
        elif relation in {"around", "about", "approximately", "roughly"}:
            targets.append(amount)
        elif relation in {"exactly", "precisely"}:
            minimums.append(amount)
            maximums.append(amount)
        elif relation in {"budget", "price", "cost"}:
            maximums.append(amount)

    return {
        "minimum_price": max(minimums) if minimums else None,
        "maximum_price": min(maximums) if maximums else None,
        "target_price": targets[-1] if targets else None,
        "currency": (
            next(iter(currencies))
            if len(currencies) == 1
            else "MIXED" if currencies else None
        ),
    }


def extract_preferences(
    user_input: str,
    *,
    client: genai.Client | None = None,
) -> tuple[GamePreferences, str]:
    """Extract validated preferences and return them with the successful model ID."""
    if not isinstance(user_input, str) or not user_input.strip():
        raise ValueError("Preference input must be a non-empty string.")

    contents = json.dumps(
        {
            "task": "preference_extraction",
            "user_message": user_input.strip(),
        },
        ensure_ascii=False,
    )
    response, model_id = generate_with_fallback(
        client or create_client(),
        contents,
        system_instruction=config.PLAYFINDER_SYSTEM_PROMPT,
        response_schema=GamePreferences,
    )
    extracted = _parse_preferences(response).model_dump()
    extracted.update(_explicit_price_constraints(user_input))
    return GamePreferences.model_validate(extracted), model_id


def explain_recommendations(
    preferences: GamePreferences | dict[str, Any],
    selected_games: list[dict[str, Any]],
    *,
    client: genai.Client | None = None,
) -> tuple[str, str]:
    """Explain only the supplied selected games and return the successful model ID."""
    try:
        validated_preferences = GamePreferences.model_validate(preferences)
    except ValidationError as error:
        raise ValueError(
            "Preferences must be valid PlayFinder preference data."
        ) from error
    if not selected_games or any(
        not isinstance(game, dict) for game in selected_games
    ):
        raise ValueError("At least one selected game record is required.")

    try:
        contents = json.dumps(
            {
                "task": "recommendation_explanation",
                "user_preferences": validated_preferences.model_dump(mode="json"),
                "selected_games": selected_games,
            },
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Selected game data must be valid JSON data.") from error

    response, model_id = generate_with_fallback(
        client or create_client(),
        contents,
        system_instruction=config.PLAYFINDER_SYSTEM_PROMPT,
    )
    explanation = response.text.strip()
    if not explanation:
        raise GeminiServiceError("Gemini returned an empty explanation.")
    return explanation, model_id
