# PlayFinder

## Project Title and Description

PlayFinder is a Streamlit app that helps Steam players discover games from
natural-language preferences. Gemini interprets the request, while Python
filters and ranks candidates using data retrieved from Steam.

## Problem Statement

Finding games by combining several preferences—such as genre, gameplay,
player mode, review quality, and price—can take time with ordinary store
searches. PlayFinder lets players describe those preferences together and
returns a small, ranked set of Steam candidates when available.

## Technology Stack

- Python 3.11 or later
- Streamlit
- Google Gen AI SDK (`google-genai`) and the Gemini API
- Steam Storefront search and app-details endpoints
- Steam user-review summary endpoint
- Pydantic for structured preference and intent validation
- `requests` for Steam HTTP requests
- `python-dotenv` for loading the Gemini API key from `.env`
- `pytest` for automated tests

The project also uses Python standard-library modules for JSON, logging,
URL parsing, decimal arithmetic, and ranking calculations. Direct runtime
and test dependencies are pinned in `requirements.txt` to the stable versions
installed and validated in the project's `.venv`.

## Setup Instructions

The commands below are for Windows PowerShell. Install Git and Python 3.11 or
later first; the pinned Streamlit and Google Gen AI SDK versions require
Python 3.11 or later.

1. Clone the repository and enter its folder:

   ```powershell
   git clone https://github.com/FlareyWha/AI-App-Dev.git
   Set-Location AI-App-Dev
   ```

   Alternatively, download the repository ZIP and open PowerShell in the
   extracted folder.

2. Create and activate a virtual environment, confirm its Python version, and
   install dependencies:

   ```powershell
   py -3 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python --version
   python -m pip install -r requirements.txt
   ```

   Confirm that `python --version` reports Python 3.11 or later. If
   PowerShell activation is unavailable, use the environment executable
   directly, for example:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and replace its placeholder with your own
   Gemini API key:

   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```

   The local `.env` entry should have this form:

   ```dotenv
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

   Keep your real key private and do not commit `.env`. Steam requests do not
   require a Steam API key.

4. Start PlayFinder:

   ```powershell
   streamlit run app.py
   ```

   If the virtual environment is not activated, use
   `.\.venv\Scripts\streamlit.exe run app.py` instead. Open the local URL
   printed by Streamlit.

## Section 5 — Usage Examples

**Input**

> I enjoy challenging single-player RPGs with exploration. My budget is SGD
> 30.

**Output**

On a successful run, PlayFinder displays up to five ranked candidates that
meet the explicit price constraint using verified SGD prices. Cards show the
Steam title and link, available price and review information, and available
game metadata. Gemini may provide an explanation. The actual games and values
come from live Steam and Gemini responses, so they are not fixed.

**Input**

> *(Submit the form without entering any text.)*

**Output**

> Please describe the games or gameplay you are looking for.

**Input**

> How do I write a Python loop?

**Output**

If Gemini classifies the request as out of scope, PlayFinder responds:

> PlayFinder only helps discover video games. Try asking for games based on a
> genre, gameplay style, reference game, or constraint.

## Known Limitations

- Searches use Steam's Singapore storefront in English and are bounded to
  three search terms and twelve app-detail candidates. Steam results may be
  incomplete. Paid-game price constraints require verified SGD prices; Steam's
  explicit free flag is handled separately, while missing or non-SGD prices
  are not assumed to be free.
- Empty-result messages distinguish search, detail-retrieval, price-verification,
  budget, and other preference-filter outcomes. Detailed Steam pipeline and
  price diagnostics are logged at DEBUG level and are not shown in the normal
  results interface.
- Price parsing recognizes common bounds, ranges, target prices, and free-game
  wording. Less conventional wording still depends on Gemini extraction;
  currencies are not converted, and unsupported or ambiguous currency markers
  cannot satisfy SGD price constraints.
- Gameplay matching uses phrases in retrieved titles, descriptions, genres,
  and categories; it is not semantic similarity. Player-mode exclusions rely
  on Steam category evidence, so missing categories leave the mode unknown.
- Gemini explanations are prompted to use only selected Steam data, but their
  factual consistency is not programmatically verified. Invalid structured
  output is rejected and does not trigger another model attempt.
- Gemini and Steam calls can fail. Requests have finite timeouts and model
  fallback is bounded, but fallback cannot resolve all account-wide quota,
  network, or service outages.

## Future Improvements

- Explore semantic matching for gameplay and reference-game preferences,
  while keeping price and other hard eligibility decisions in Python.
- Support additional storefront regions and currencies with explicit tests
  for how their prices affect eligibility.
