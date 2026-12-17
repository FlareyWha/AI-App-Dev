"""Structured intent and preference extraction for PlayFinder."""

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from google import genai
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
from .gemini_client import (
    GeminiServiceError,
    create_client,
    generate_with_fallback,
)

_CURRENCY_TOKEN = (
    r"(?:SGD|S\$|USD|US\$|EUR|GBP|"
    r"dollars?|(?!(?:and|to|of|is)\b)[A-Z]{3}|[$€£])"
)

_AMOUNT_TOKEN = (
    r"(?<![\d,.])(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d{1,2})?(?!\w|,\d|\.\d)"
)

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
    rf"up to|above|over|below|under|price cap|budget cap|upper limit|"
    rf"price limit|budget limit|cap|limit|minimum(?:\s+price)?|"
    rf"maximum(?:\s+price)?|min(?:imum)?|max(?:imum)?|around|about|"
    rf"approximately|roughly|exactly|precisely|budget|price|cost)\b"
    rf"\s*(?:(?:price|budget|cost|of|is|to|at)\s*)?[\s:=]*"
    rf"(?P<currency_before>{_CURRENCY_TOKEN})?\s*"
    rf"(?P<amount>{_AMOUNT_TOKEN})\s*"
    rf"(?P<currency_after>{_CURRENCY_TOKEN})?",
    re.IGNORECASE,
)

_PRICE_CONTEXT_PATTERN = re.compile(
    r"\b(?:price|priced|pricey|budget|cost|spend|sgd|usd|eur|gbp|dollars?)\b|"
    r"s\$|us\$|[$€£]",
    re.IGNORECASE,
)

_PRICE_RELATION_CONTEXT_PATTERN = re.compile(
    r"\b(?:between|from|above|over|more than|at least|below|under|less than|"
    r"at most|up to|no more than|price cap|budget cap|cap|limit|minimum|"
    r"maximum|around|about|approximately|"
    r"roughly|exactly|precisely)\b",
    re.IGNORECASE,
)

_RAW_AMOUNT_PATTERN = re.compile(r"(?<![\w])\d+(?:[,.]\d+)*(?![\w])")

_NEGATIVE_COMPACT_PRICE_PATTERN = re.compile(
    rf"(?<![\w])-\s*\d+(?:[,.]\d+)*\s*(?:{_CURRENCY_TOKEN})(?!\w)",
    re.IGNORECASE,
)

_VALID_AMOUNT_PATTERN = re.compile(
    r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?"
)

_FREE_GAME_PATTERN = re.compile(
    r"\bfree[\s-]+to[\s-]+play\b|\bfree\s+games?\b|"
    r"\bgames?\s+(?:that\s+are\s+)?free\b",
    re.IGNORECASE,
)

_CLEAR_ALL_PRICE_PATTERN = re.compile(
    r"\b(?:no|without)\s+(?:any\s+)?(?:price|budget|cost)"
    r"(?:\s+(?:limit|constraint|restriction))?(?!\s+cap\b)\b|"
    r"\b(?:remove|drop|ignore|forget|clear|waive)\s+"
    r"(?:(?:my|the|any|previous)\s+)?(?:price|budget|cost)"
    r"(?:\s+(?:limit|constraint|restriction))?(?!\s+cap\b)\b|"
    r"\b(?:price|budget|cost)(?:\s+(?:limit|cap|constraint|restriction))?"
    r"\s+(?:does not|doesn't|is not|isn't)\s+matter\b",
    re.IGNORECASE,
)

_CLEAR_MAX_PRICE_PATTERN = re.compile(
    r"\b(?:remove|drop|ignore|forget|clear|lift)\s+"
    r"(?:(?:my|the|any|previous)\s+)?"
    r"(?:maximum(?:\s+price)?|budget\s+cap|price\s+cap|upper\s+limit|cap)\b|"
    r"\b(?:no|without)\s+(?:the\s+)?(?:price|budget)\s+cap\b|"
    r"\b(?:no longer|do not|don't)\s+(?:want|need|have)\s+"
    r"(?:a\s+)?(?:maximum|budget\s+cap|price\s+cap|cap)\b",
    re.IGNORECASE,
)

_CLEAR_MIN_PRICE_PATTERN = re.compile(
    r"\b(?:remove|drop|ignore|forget|clear|lift)\s+"
    r"(?:(?:my|the|any|previous)\s+)?"
    r"(?:minimum(?:\s+price)?|lower\s+limit)\b",
    re.IGNORECASE,
)

PRICE_CONSTRAINT_FIELDS = (
    "minimum_price",
    "maximum_price",
    "target_price",
    "currency",
)

_MAXIMUM_PRICE_RELATIONS = {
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
    "price cap",
    "budget cap",
    "upper limit",
    "price limit",
    "budget limit",
    "cap",
    "limit",
}

_MINIMUM_PRICE_RELATIONS = {
    "above",
    "over",
    "more than",
    "at least",
    "minimum",
    "minimum price",
    "min",
    "min price",
}

_TARGET_PRICE_RELATIONS = {
    "around",
    "about",
    "approximately",
    "roughly",
}

_EQUALITY_PRICE_RELATIONS = {"exactly", "precisely"}

_UNBOUNDED_PRICE_RELATIONS = {"budget", "price", "cost"}

_PRICE_RANGE_CONTEXT_PATTERN = re.compile(
    r"\b(?:between|from)\b",
    re.IGNORECASE,
)

class PreferenceExtractionError(GeminiServiceError):
    """Raised when Gemini's extracted preference data is invalid."""

class IntentClassificationError(GeminiServiceError):
    """Raised when Gemini's request-intent classification is invalid."""

@dataclass(frozen=True)
class _ParsedPriceConstraints:
    updates: dict[str, Any]
    has_price_intent: bool
    replace_existing: bool = False
    clear_fields: frozenset[str] = frozenset()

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
        price = Decimal(value.replace(",", ""))
    except InvalidOperation as error:
        raise ValueError("Invalid price in request.") from error
    if not price.is_finite() or price < 0:
        raise ValueError("Price must be a non-negative finite number.")
    converted = float(price)
    if not math.isfinite(converted):
        raise PreferenceExtractionError(
            "Price must be a non-negative finite number."
        )
    return converted

def _validate_price_number_format(user_input: str) -> None:
    """Reject malformed grouped or decimal amounts near explicit price wording."""
    for match in _NEGATIVE_COMPACT_PRICE_PATTERN.finditer(user_input):
        context = user_input[max(0, match.start() - 32):match.end() + 32]
        if (
            _PRICE_CONTEXT_PATTERN.search(context)
            or _PRICE_RELATION_CONTEXT_PATTERN.search(context)
        ):
            raise PreferenceExtractionError(
                "Price amounts cannot be negative."
            )

    range_second_amounts = {
        match.start("amount_2")
        for match in _PRICE_RANGE_PATTERN.finditer(user_input)
    }
    for match in _RAW_AMOUNT_PATTERN.finditer(user_input):
        amount = match.group()
        context = user_input[max(0, match.start() - 32):match.end() + 32]
        if not (
            _PRICE_CONTEXT_PATTERN.search(context)
            or _PRICE_RELATION_CONTEXT_PATTERN.search(context)
            or _PRICE_RANGE_CONTEXT_PATTERN.search(context)
        ):
            continue
        if (
            match.start() not in range_second_amounts
            and re.search(r"-\s*$", user_input[:match.start()])
        ):
            raise PreferenceExtractionError(
                "Price amounts cannot be negative."
            )
        if "," not in amount and "." not in amount:
            continue
        if not _VALID_AMOUNT_PATTERN.fullmatch(amount):
            raise PreferenceExtractionError(
                "Price amounts must use valid thousands separators and "
                "at most two decimal places."
            )

def _explicit_price_constraints(user_input: str) -> _ParsedPriceConstraints:
    """Parse explicit price updates without discarding unrelated model fields."""
    _validate_price_number_format(user_input)

    clear_all = bool(_CLEAR_ALL_PRICE_PATTERN.search(user_input))
    clear_fields: set[str] = set()
    if not clear_all:
        if _CLEAR_MAX_PRICE_PATTERN.search(user_input):
            clear_fields.add("maximum_price")
        if _CLEAR_MIN_PRICE_PATTERN.search(user_input):
            clear_fields.add("minimum_price")

    free_price = bool(_FREE_GAME_PATTERN.search(user_input))
    minimums: list[float] = []
    maximums: list[float] = []
    targets: list[float] = []
    currencies: set[str] = set()
    has_local_constraint = False
    has_range = False

    for match in _PRICE_RANGE_PATTERN.finditer(user_input):
        has_local_constraint = True
        has_range = True
        currency_tokens = (
            match.group("currency_1"),
            match.group("suffix_1"),
            match.group("currency_2"),
            match.group("suffix_2"),
        )
        currencies.update(
            currency
            for currency in (
                _currency_code(token)
                for token in currency_tokens
                if token
            )
            if currency
        )
        minimums.append(_as_price(match.group("amount_1")))
        maximums.append(_as_price(match.group("amount_2")))

    for match in _PRICE_CONSTRAINT_PATTERN.finditer(user_input):
        context = user_input[max(0, match.start() - 32):match.end() + 32]
        currency = _currency_code(
            match.group("currency_before"),
            match.group("currency_after"),
        )
        if currency is None and not _PRICE_CONTEXT_PATTERN.search(context):
            continue

        has_local_constraint = True
        if currency:
            currencies.add(currency)
        relation = " ".join(match.group("relation").casefold().split())
        amount = _as_price(match.group("amount"))
        if relation in _MINIMUM_PRICE_RELATIONS:
            minimums.append(amount)
        elif relation in _MAXIMUM_PRICE_RELATIONS:
            maximums.append(amount)
        elif relation in _TARGET_PRICE_RELATIONS:
            targets.append(amount)
        elif relation in _EQUALITY_PRICE_RELATIONS:
            minimums.append(amount)
            maximums.append(amount)
        elif relation in _UNBOUNDED_PRICE_RELATIONS:
            maximums.append(amount)

    if free_price:
        clear_all = True
        has_local_constraint = True
        maximums.append(0.0)
        currencies.add("SGD")

    if len(set(targets)) > 1:
        raise PreferenceExtractionError(
            "Multiple different target prices were stated. Please clarify "
            "which target price you prefer."
        )

    updates: dict[str, Any] = {}
    if minimums:
        updates["minimum_price"] = max(minimums)
    if maximums:
        updates["maximum_price"] = min(maximums)
    if targets:
        updates["target_price"] = targets[0]
    elif has_range:
        minimum = max(minimums) if minimums else None
        maximum = min(maximums) if maximums else None
        if minimum is not None and maximum is not None:
            updates["target_price"] = (minimum + maximum) / 2
    if has_local_constraint:
        updates["currency"] = (
            next(iter(currencies))
            if len(currencies) == 1
            else "MIXED" if currencies else None
        )

    return _ParsedPriceConstraints(
        updates=updates,
        has_price_intent=bool(
            has_local_constraint
            or free_price
            or clear_all
            or clear_fields
            or _PRICE_CONTEXT_PATTERN.search(user_input)
        ),
        replace_existing=clear_all,
        clear_fields=frozenset(clear_fields),
    )

def _validate_previous_price_constraints(
    constraints: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate saved price state using the same schema as extracted preferences."""
    data = {
        "reference_games": [],
        "genres": [],
        "gameplay_preferences": [],
        "excluded_features": [],
        "minimum_review_quality": None,
        "minimum_review_count": None,
        "single_player_preference": None,
    }
    data.update(
        {
            field: constraints.get(field)
            for field in PRICE_CONSTRAINT_FIELDS
        }
    )
    try:
        validated = GamePreferences.model_validate(data)
    except ValidationError as error:
        raise PreferenceExtractionError(
            "Saved price preferences are invalid. Please start a new "
            "discovery request."
        ) from error
    return {
        field: getattr(validated, field)
        for field in PRICE_CONSTRAINT_FIELDS
    }

def extract_preferences(
    user_input: str,
    *,
    client: genai.Client | None = None,
    price_input: str | None = None,
    previous_price_constraints: Mapping[str, Any] | None = None,
) -> tuple[GamePreferences, str]:
    """Extract validated preferences and return them with the successful model ID."""
    if not isinstance(user_input, str) or not user_input.strip():
        raise ValueError("Preference input must be a non-empty string.")
    if price_input is not None and not isinstance(price_input, str):
        raise ValueError("Price input must be a string or None.")
    if previous_price_constraints is not None:
        if not isinstance(previous_price_constraints, Mapping):
            raise ValueError(
                "Previous price constraints must be a mapping or None."
            )
        previous_values = _validate_previous_price_constraints(
            previous_price_constraints
        )
    else:
        previous_values = None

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

    price_text = user_input if price_input is None else price_input
    parsed_prices = _explicit_price_constraints(price_text)
    if previous_values is not None:
        price_values = {
            field: previous_values[field]
            for field in PRICE_CONSTRAINT_FIELDS
        }
        if parsed_prices.replace_existing:
            price_values = {
                field: None
                for field in PRICE_CONSTRAINT_FIELDS
            }
        else:
            for field in parsed_prices.clear_fields:
                price_values[field] = None
            if (
                parsed_prices.has_price_intent
                and not parsed_prices.updates
                and not parsed_prices.clear_fields
            ):
                for field in PRICE_CONSTRAINT_FIELDS:
                    if (
                        field not in parsed_prices.clear_fields
                        and extracted[field] is not None
                    ):
                        price_values[field] = extracted[field]
        price_values.update(parsed_prices.updates)
        if (
            not parsed_prices.replace_existing
            and "currency" in parsed_prices.updates
            and parsed_prices.updates["currency"] is None
            and previous_values["currency"] is not None
        ):
            price_values["currency"] = previous_values["currency"]
        extracted.update(price_values)
    else:
        if parsed_prices.replace_existing or not parsed_prices.has_price_intent:
            for field in PRICE_CONSTRAINT_FIELDS:
                extracted[field] = None
        else:
            for field in parsed_prices.clear_fields:
                extracted[field] = None
        extracted.update(parsed_prices.updates)

    return GamePreferences.model_validate(extracted), model_id
