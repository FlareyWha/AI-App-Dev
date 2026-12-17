"""Validated, Steam-grounded recommendation explanations."""

import json
from typing import Any

from google import genai
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

import config
from .gemini_client import (
    GeminiServiceError,
    create_client,
    generate_with_fallback,
)
from .gemini_preferences import GamePreferences

class GameExplanation(BaseModel):
    """Validated explanation tied to one selected Steam game."""

    model_config = ConfigDict(extra="ignore")

    name: str = Field(min_length=1)
    steam_appid: int = Field(gt=0, strict=True)
    explanation: str = Field(min_length=1)

    @field_validator("name", "explanation")
    @classmethod
    def require_nonempty_text(cls, value: str) -> str:
        """Reject whitespace-only response fields."""
        normalized = value.strip()
        if not normalized:
            raise ValueError("Explanation fields must not be empty.")
        return normalized

class RecommendationExplanations(BaseModel):
    """Structured model output for explaining selected games."""

    model_config = ConfigDict(extra="ignore")

    explanations: list[GameExplanation] = Field(min_length=1)

def _format_game_explanation(name: str, explanation: str) -> str:
    """Avoid adding a game label when the explanation already starts with it."""
    starts_with_name = (
        explanation[: len(name)].casefold() == name.casefold()
        and (
            len(explanation) == len(name)
            or not (
                explanation[len(name)].isalnum()
                or explanation[len(name)] == "_"
            )
        )
    )
    if starts_with_name:
        return explanation
    return f"{name}: {explanation}"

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
    selected_by_id: dict[int, str] = {}
    for game in selected_games:
        app_id = game.get("steam_appid")
        name = game.get("name")
        if (
            isinstance(app_id, bool)
            or not isinstance(app_id, int)
            or app_id <= 0
            or not isinstance(name, str)
            or not name.strip()
        ):
            raise ValueError(
                "Selected games must include a valid Steam App ID and name."
            )
        selected_by_id[app_id] = name.strip()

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
        response_schema=RecommendationExplanations,
    )
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, BaseModel):
        parsed = parsed.model_dump()
    if parsed is None:
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise GeminiServiceError("Gemini returned an empty explanation.")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as error:
            raise GeminiServiceError(
                "Gemini returned invalid structured explanation data."
            ) from error
    try:
        validated_response = RecommendationExplanations.model_validate(parsed)
    except ValidationError as error:
        raise GeminiServiceError(
            "Gemini returned invalid structured explanation data."
        ) from error

    rendered_explanations = []
    explained_app_ids = set()
    for item in validated_response.explanations:
        selected_name = selected_by_id.get(item.steam_appid)
        if (
            selected_name is None
            or selected_name.casefold() != item.name.casefold()
            or item.steam_appid in explained_app_ids
        ):
            continue
        explained_app_ids.add(item.steam_appid)
        rendered_explanations.append(
            _format_game_explanation(selected_name, item.explanation)
        )
    if not rendered_explanations:
        raise GeminiServiceError(
            "Gemini returned no explanations for the selected games."
        )
    return "\n\n".join(rendered_explanations), model_id
