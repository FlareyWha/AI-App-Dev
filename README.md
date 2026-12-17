# PlayFinder

## Project Overview

PlayFinder is a Streamlit application for discovering Steam games from a
natural-language description of what a player enjoys. It is intended for
players who want to narrow down Steam's catalogue using preferences such as
genre, gameplay, player mode, similar game titles, price, or Steam review
quality.

PlayFinder combines Gemini's language understanding with Steam Store data. It
does not ask Gemini to decide whether a game is eligible: Python validates
preferences and applies recommendation filters and ranking to the data
retrieved from Steam.

## Features

- Accepts natural-language requests in the Streamlit interface.
- Uses Gemini to classify whether a request is about game discovery and to
  extract validated preferences, including references, genres, gameplay,
  player modes, exclusions, SGD price constraints, and review requirements.
- Searches Steam's Singapore storefront in English, then retrieves app details
  and Steam user-review summaries for a bounded set of candidates.
- Applies deterministic Python filters for verified prices, explicit
  exclusions, review requirements, and player modes when Steam categories
  provide evidence.
- Ranks eligible candidates using available gameplay, genre/reference, Steam
  review, and optional target-price evidence. It can reduce repetition using
  recent recommendations held in the current Streamlit session.
- Requests an AI-generated explanation for selected results. If explanation
  generation fails, the Steam recommendations remain available.
- Handles known Gemini and Steam request errors with bounded model fallback,
  finite request timeouts, and user-facing status messages.

## Technology Stack

- Python 3.10 or later (the source uses PEP 604 union type syntax such as
  `str | None`).
- Streamlit for the web interface.
- Google Gen AI SDK (`google-genai`) for Gemini model requests.
- Steam Storefront search and app-details endpoints, plus Steam's user-review
  summary endpoint, accessed with `requests`.
- Pydantic for validated preferences and request-intent data.
- `python-dotenv` for loading `GEMINI_API_KEY` from `.env`.
- `pytest` for automated tests.
- Python standard-library modules for JSON handling, logging, URL parsing,
  decimal arithmetic, and deterministic ranking calculations.

Dependencies are listed in `requirements.txt`; versions are not pinned there.

## Setup and Installation

### Requirements

Install Python 3.10 or later and Git. The commands below use Windows
PowerShell.

### Clone the repository

```powershell
git clone https://github.com/FlareyWha/AI-App-Dev.git
Set-Location AI-App-Dev
```

Alternatively, download the repository as a ZIP and open a PowerShell window
in the extracted project directory.

### Create a virtual environment and install dependencies

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install -r requirements.txt
```

Confirm that the selected Python version is 3.10 or later.
If PowerShell does not allow virtual-environment activation, run commands with
the environment's Python executable directly, for example
`.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

### Configure Gemini

Copy the example environment file and edit the local copy:

```powershell
Copy-Item .env.example .env
notepad .env
```

Replace the placeholder with your own Gemini API key:

```dotenv
GEMINI_API_KEY=your_gemini_api_key_here
```

Keep the real key only in `.env` or another secure local environment setting.
Do not commit `.env`. Steam Storefront requests do not require a Steam API key.

### Run the application

With the virtual environment active:

```powershell
streamlit run app.py
```

Streamlit prints a local URL in the terminal. Open that URL in a browser.

## How It Works

1. The user submits a description through the Streamlit form. Empty
   submissions are rejected before any API calls.
2. Gemini classifies the request as game discovery, ambiguous, or out of
   scope. Ambiguous and out-of-scope requests stop before preference
   extraction or Steam search.
3. For discovery requests, Gemini extracts preference data using a Pydantic
   response schema. Python validates the response and separately parses
   explicit price wording so that minimums, maximums, and target prices retain
   their intended meaning.
4. The app builds up to three search terms from reference titles, genres, and
   gameplay preferences. If those are unavailable, it uses bounded generic
   discovery terms. It retrieves at most four unique search candidates per
   term and at most twelve app-detail records overall. Steam review summaries
   are then requested for successfully retrieved games.
5. Python checks the retrieved records. When price constraints are supplied,
   only a verified SGD final price (or an explicitly free game) can satisfy
   them. Missing or non-SGD prices are not treated as zero or as proof that a
   constraint is met. Steam metadata is also used for explicit exclusions,
   review thresholds, and player-mode decisions.
6. Python ranks eligible games using the available metadata and returns no
   more than five recommendations. Missing metadata is treated as unknown
   rather than as evidence of a match or a mismatch.
7. Gemini receives only the selected Steam records and validated preferences
   to write an explanation. The UI displays the Steam data and the
   explanation, if available.

### The system prompt and validation

`config.py` defines the single named prompt, `PLAYFINDER_SYSTEM_PROMPT`. It
provides task-specific guidance for intent classification, preference
extraction, and recommendation explanations. Each Gemini request supplies the
relevant task data and, for structured responses, a response schema.

Prompt instructions are not the application's validation boundary. Pydantic
validates AI-produced preference and intent data, and Python's recommendation
module decides candidate eligibility and ranking from the retrieved Steam
records.

### Why Python enforces budget rules

Gemini can interpret phrases such as “under SGD 20” or “around SGD 30,” but
Python preserves those as separate maximum and target constraints and checks
them against Steam's normalized price data. This prevents a generated
explanation or an incorrect model response from overriding eligibility.
When an explicit price bound cannot be checked because the price is missing,
invalid, or in another currency, the game is not presented as verified to
meet that bound.

## Error Handling and Limitations

### Gemini

- `GEMINI_API_KEY` must be configured for intent classification and preference
  extraction. A missing key is reported as a service error.
- Gemini requests have a 30-second configured timeout and the SDK is
  configured for one attempt per request. The service tries at most three
  configured model candidates in sequence; model-list failures fall back to
  those configured candidates.
- Empty responses and invalid JSON or schema data are rejected rather than
  used as preferences. An invalid structured response after a model returns
  is reported; it does not trigger another model attempt.
- Model IDs can become unavailable or unsupported. If all attempted models
  fail, PlayFinder reports a Gemini service error. Switching models may not
  resolve account-wide quota exhaustion or a network outage.
- Explanations are guided to use only supplied Steam data, but the generated
  explanation is not programmatically checked for factual consistency.

### Steam data and pricing

- Steam requests have a 15-second timeout and no retry loop. Search, detail,
  and review endpoints can be unavailable, rate-limited, or return incomplete
  data. Failed searches are reported; failed detail requests skip that
  candidate; missing review summaries remain unavailable.
- Searches use Steam's Singapore storefront (`cc=sg`) and English language
  setting. Search coverage is limited to at most three terms, twelve detail
  candidates, and five recommendations.
- Only verified SGD prices can satisfy explicit price constraints. Steam may
  omit prices or return other currencies; those prices are shown as
  unavailable for SGD verification. A game is considered free only when
  Steam explicitly marks it free and provides no price overview.
- Genres, categories, descriptions, and review data may be absent. The
  application displays missing metadata as unavailable and avoids inferring
  a player mode when Steam categories do not establish it.
- Review-quality filtering relies on Steam user-review summaries, not
  Metacritic. A quality threshold requires at least 20 reviews; samples of
  20-99 can qualify with a limited-sample warning, while 100 or more is the
  normal sample size.

### Matching and application behavior

- Gameplay matching is based on phrases present in retrieved titles,
  descriptions, genres, or categories. It is not semantic similarity and
  cannot reliably infer subjective qualities that Steam metadata does not
  state.
- Reference titles can inform search terms. Ranking does not retrieve a
  reference game's full profile or calculate embedding-based similarity.
- A player-mode exclusion is applied only when Steam categories confirm the
  incompatible mode. Missing or inconclusive categories remain unknown.
- If all Steam search attempts fail, the application reports that search is
  unavailable. If searches succeed but no candidates or no eligible games
  remain, the UI explains the applicable result stage.
- If explanation generation fails after ranking, valid Steam results are
  still shown without an explanation.
- Known Gemini and Steam service errors are handled by the app. Unexpected
  exceptions are not converted into a PlayFinder-specific message and are
  left to Streamlit's error handling.
- Recent recommendation IDs are kept in Streamlit session state, are bounded
  to 50 entries, and are not stored in a persistent user account or database.

## Testing

Run the automated test suite from the project directory:

```powershell
python -m pytest -v
```

Tests use mocked Gemini and Steam responses; running them does not require
live API credentials or make ordinary Steam or Gemini network requests.
Coverage includes:

- Gemini client setup, bounded fallback, empty responses, structured
  preference and intent validation, price extraction, and explanation input.
- Steam request parameters, normalization, missing and invalid metadata,
  prices, empty search results, review summaries, and request failures.
- Recommendation budget eligibility, exclusions, player-mode evidence,
  ranking, review requirements, and result limits.
- Application search limits, service failure handling, result presentation,
  and preserving Steam results when explanations fail.

Example requests to try in the app:

- “I enjoy challenging single-player RPGs with exploration. My budget is SGD
  30.”
- “Find a relaxing farming game below SGD 20.”
- “Suggest games similar to Bloons TD 6.”

These are example inputs, not guarantees that Steam will return matching
games.

## Project Structure

```text
AI-App-Dev/
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── .gitignore
├── modules/
│   ├── __init__.py
│   └── recommendation.py
├── services/
│   ├── __init__.py
│   ├── gemini_service.py
│   └── steam_service.py
└── tests/
    ├── test_app.py
    ├── test_gemini_service.py
    ├── test_recommendation.py
    └── test_steam_service.py
```
