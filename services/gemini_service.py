"""Compatibility exports for PlayFinder's Gemini service modules."""

from google import genai

from .gemini_client import (
    CANDIDATE_MODELS,
    MAX_MODEL_ATTEMPTS,
    GeminiServiceError,
    create_client,
    generate_with_fallback,
)
from .gemini_explanations import (
    GameExplanation,
    RecommendationExplanations,
    explain_recommendations,
)
from .gemini_preferences import (
    PRICE_CONSTRAINT_FIELDS,
    GamePreferences,
    IntentClassificationError,
    PreferenceExtractionError,
    RequestIntent,
    classify_request_intent,
    extract_preferences,
)

__all__ = [
    "CANDIDATE_MODELS",
    "MAX_MODEL_ATTEMPTS",
    "GeminiServiceError",
    "GameExplanation",
    "GamePreferences",
    "IntentClassificationError",
    "PRICE_CONSTRAINT_FIELDS",
    "PreferenceExtractionError",
    "RecommendationExplanations",
    "RequestIntent",
    "classify_request_intent",
    "create_client",
    "explain_recommendations",
    "extract_preferences",
    "generate_with_fallback",
    "genai",
]
