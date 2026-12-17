"""Offline tests for Steam Storefront response handling."""

import json
from unittest import TestCase
from unittest.mock import patch

import requests

from services.steam_service import (
    SteamServiceError,
    get_game_details,
    get_game_details_with_outcome,
    get_review_summary,
    search_games,
)


class SteamServiceTests(TestCase):
    """Verify valid Steam data is normalized and failures are explicit."""

    @patch("services.steam_service.requests.get")
    def test_search_filters_invalid_results_and_uses_singapore(self, mock_get):
        """Search returns valid IDs and names using configured storefront params."""
        response = mock_get.return_value
        response.json.return_value = {
            "items": [
                {"id": 620, "name": " Portal 2 "},
                {"id": "bad-id", "name": "Invalid"},
                {"id": 123, "name": ""},
                None,
            ]
        }

        results = search_games("  Portal 2 ")

        self.assertEqual(results, [{"steam_appid": 620, "name": "Portal 2"}])
        self.assertEqual(
            mock_get.call_args.kwargs["params"],
            {"term": "Portal 2", "cc": "sg", "l": "english"},
        )
        self.assertEqual(mock_get.call_args.kwargs["timeout"], 15)

    @patch("services.steam_service.requests.get")
    def test_search_returns_empty_list_when_steam_has_no_results(self, mock_get):
        """A valid empty Steam result is distinct from a malformed response."""
        mock_get.return_value.json.return_value = {"items": []}

        self.assertEqual(search_games("Unlisted game"), [])

    @patch("services.steam_service.requests.get")
    def test_details_normalize_sgd_price_and_store_metadata(self, mock_get):
        """Details preserve price units while verifying SGD currency."""
        mock_get.return_value.json.return_value = {
            "620": {
                "success": True,
                "data": {
                    "type": "game",
                    "name": "Portal 2",
                    "steam_appid": 620,
                    "short_description": "Puzzle game",
                    "genres": [{"description": "Action"}],
                    "categories": [{"description": "Single-player"}],
                    "header_image": "https://example.test/header.jpg",
                    "price_overview": {
                        "currency": "SGD",
                        "initial": 1000,
                        "final": 500,
                        "initial_formatted": "S$10.00",
                        "final_formatted": "S$5.00",
                        "discount_percent": 50,
                    },
                    "metacritic": {"score": 95, "url": "https://example.test"},
                },
            }
        }

        game = get_game_details(620)

        self.assertEqual(game["steam_appid"], 620)
        self.assertEqual(game["genres"], ["Action"])
        self.assertEqual(game["categories"], ["Single-player"])
        self.assertEqual(game["price_overview"]["final"], 500)
        self.assertEqual(game["price_overview"]["initial"], 1000)
        self.assertEqual(game["price_overview"]["final_formatted"], "S$5.00")
        self.assertTrue(game["price_verified_sgd"])
        self.assertEqual(game["price_status"], "verified_sgd")
        self.assertNotIn("steam_reviews", game)
        self.assertEqual(
            mock_get.call_args.kwargs["params"],
            {"appids": 620, "cc": "sg", "l": "english"},
        )

    @patch("services.steam_service.requests.get")
    def test_lowercase_sgd_currency_is_canonicalized_and_verified(self, mock_get):
        """A valid SGD price is verified regardless of source casing."""
        mock_get.return_value.json.return_value = {
            "620": {
                "success": True,
                "data": {
                    "type": "game",
                    "name": "Lowercase currency",
                    "price_overview": {
                        "currency": "sgd",
                        "final": 4999,
                    },
                },
            }
        }

        game = get_game_details(620)

        self.assertEqual(game["price_overview"]["currency"], "SGD")
        self.assertTrue(game["price_verified_sgd"])
        self.assertEqual(game["price_diagnostic"], "verified_sgd")

    @patch("services.steam_service.requests.get")
    def test_details_default_missing_optional_metadata_and_app_id(self, mock_get):
        """Missing optional fields normalize safely and use the requested App ID."""
        mock_get.return_value.json.return_value = {
            "620": {
                "success": True,
                "data": {"type": "game", "name": "Metadata gaps"},
            }
        }

        game = get_game_details(620)

        self.assertEqual(game["steam_appid"], 620)
        self.assertIsNone(game["short_description"])
        self.assertEqual(game["genres"], [])
        self.assertEqual(game["categories"], [])

    @patch("services.steam_service.requests.get")
    def test_missing_price_is_not_assumed_free(self, mock_get):
        """Missing pricing is unavailable unless Steam explicitly says free."""
        response = mock_get.return_value
        response.json.side_effect = [
            {
                "10": {
                    "success": True,
                    "data": {"type": "game", "name": "Unknown price"},
                }
            },
            {
                "11": {
                    "success": True,
                    "data": {
                        "type": "game",
                        "name": "Free game",
                        "is_free": True,
                    },
                }
            },
        ]

        unknown = get_game_details(10)
        free = get_game_details(11)

        self.assertIsNone(unknown["price_overview"])
        self.assertIsNone(unknown["is_free"])
        self.assertFalse(unknown["price_verified_sgd"])
        self.assertEqual(unknown["price_status"], "unavailable")
        self.assertIsNone(free["price_overview"])
        self.assertTrue(free["is_free"])
        self.assertEqual(free["price_status"], "free")

    @patch("services.steam_service.requests.get")
    def test_non_sgd_price_is_not_verified(self, mock_get):
        """Prices in other currencies are preserved but not labelled verified SGD."""
        mock_get.return_value.json.return_value = {
            "20": {
                "success": True,
                "data": {
                    "type": "game",
                    "name": "Other storefront currency",
                    "price_overview": {
                        "currency": "USD",
                        "initial": 100,
                        "final": 100,
                        "initial_formatted": "$1.00",
                        "final_formatted": "$1.00",
                        "discount_percent": 0,
                    },
                },
            }
        }

        game = get_game_details(20)

        self.assertEqual(game["price_overview"]["currency"], "USD")
        self.assertFalse(game["price_verified_sgd"])
        self.assertEqual(game["price_status"], "unverified_currency")

    @patch("services.steam_service.requests.get")
    def test_invalid_final_price_values_are_not_verified(self, mock_get):
        """Negative and non-integer final prices cannot be verified as SGD."""
        invalid_prices = (-1, 1.5, True, "100")
        for final_price in invalid_prices:
            with self.subTest(final_price=final_price):
                mock_get.return_value.json.return_value = {
                    "20": {
                        "success": True,
                        "data": {
                            "type": "game",
                            "name": "Invalid price",
                            "price_overview": {
                                "currency": "SGD",
                                "final": final_price,
                            },
                        },
                    }
                }

                game = get_game_details(20)

                self.assertIsNone(game["price_overview"]["final"])
                self.assertFalse(game["price_verified_sgd"])
                self.assertEqual(game["price_status"], "unavailable")

    @patch("services.steam_service.requests.get")
    def test_non_game_product_types_are_unavailable(self, mock_get):
        """DLCs, demos, soundtracks, and bundles are not normalized as games."""
        for product_type in ("dlc", "demo", "music", "bundle"):
            with self.subTest(product_type=product_type):
                mock_get.return_value.json.return_value = {
                    "20": {
                        "success": True,
                        "data": {
                            "type": product_type,
                            "name": "Non-game product",
                        },
                    }
                }

                game, outcome = get_game_details_with_outcome(20)
                self.assertIsNone(game)
                self.assertEqual(outcome, "non_game")

    @patch("services.steam_service.requests.get")
    def test_missing_product_type_is_unavailable_not_malformed(self, mock_get):
        """Missing type metadata skips the app without a network/data error."""
        mock_get.return_value.json.return_value = {
            "20": {
                "success": True,
                "data": {"name": "Type not supplied"},
            }
        }

        self.assertIsNone(get_game_details(20))

    @patch("services.steam_service.requests.get")
    def test_unavailable_app_returns_none(self, mock_get):
        """Steam success=false is handled as an unavailable app."""
        mock_get.return_value.json.return_value = {"999": {"success": False}}

        self.assertIsNone(get_game_details(999))
        game, outcome = get_game_details_with_outcome(999)
        self.assertIsNone(game)
        self.assertEqual(outcome, "unsuccessful")

    @patch("services.steam_service.requests.get")
    def test_timeout_and_invalid_json_raise_service_errors(self, mock_get):
        """Network timeouts and undecodable responses have clear service errors."""
        mock_get.side_effect = requests.Timeout
        with self.assertRaisesRegex(SteamServiceError, "timed out"):
            search_games("Portal")

        mock_get.side_effect = None
        mock_get.return_value.json.side_effect = ValueError("invalid json")
        with self.assertRaisesRegex(SteamServiceError, "invalid JSON"):
            search_games("Portal")

    @patch("services.steam_service.requests.get")
    def test_connection_http_and_malformed_details_errors(self, mock_get):
        """Connection, HTTP, and malformed app-detail failures are explicit."""
        mock_get.side_effect = requests.ConnectionError
        with self.assertRaisesRegex(SteamServiceError, "Could not connect"):
            search_games("Portal")

        mock_get.side_effect = None
        response = mock_get.return_value
        response.status_code = 503
        response.raise_for_status.side_effect = requests.HTTPError
        with self.assertRaisesRegex(SteamServiceError, "HTTP 503"):
            search_games("Portal")

        response.raise_for_status.side_effect = None
        response.json.return_value = {"20": {"success": True, "data": []}}
        with self.assertRaisesRegex(SteamServiceError, "malformed game data"):
            get_game_details(20)

    @patch("services.steam_service.requests.get")
    def test_review_summary_uses_appreviews_and_normalizes_steam_totals(self, mock_get):
        """Review aggregates come from the appreviews query summary endpoint."""
        mock_get.return_value.json.return_value = {
            "response": {
                "query_summary": {
                    "review_score_desc": "Very Positive",
                    "total_positive": 900,
                    "total_negative": 100,
                    "total_reviews": 1000,
                },
                "reviews": [],
            },
        }

        summary = get_review_summary(620)

        self.assertEqual(
            summary,
            {
                "review_score_desc": "Very Positive",
                "total_positive": 900,
                "total_negative": 100,
                "total_reviews": 1000,
            },
        )
        self.assertEqual(
            mock_get.call_args.args[0],
            "https://api.steampowered.com/"
            "IUserReviewsService/GetAppReviews/v1/",
        )
        self.assertEqual(mock_get.call_args.kwargs["timeout"], 15)
        request_data = json.loads(mock_get.call_args.kwargs["params"]["input_json"])
        self.assertEqual(request_data["appid"], 620)
        self.assertEqual(request_data["num_per_page"], 1)
        self.assertEqual(request_data["review_type"], 0)
        self.assertEqual(request_data["purchase_type"], 1)

    @patch("services.steam_service.requests.get")
    def test_missing_review_summary_is_unavailable_not_positive(self, mock_get):
        """Missing review aggregates remain unavailable instead of receiving a rating."""
        mock_get.return_value.json.return_value = {
            "response": {
                "query_summary": {
                    "review_score_desc": None,
                    "total_positive": None,
                    "total_negative": None,
                    "total_reviews": None,
                }
            },
        }

        self.assertIsNone(get_review_summary(620))

    @patch("services.steam_service.requests.get")
    def test_missing_current_api_response_is_reported_as_malformed(self, mock_get):
        """A missing response wrapper is not mistaken for unavailable reviews."""
        mock_get.return_value.json.return_value = {"success": 1}

        with self.assertRaisesRegex(SteamServiceError, "malformed data"):
            get_review_summary(620)

