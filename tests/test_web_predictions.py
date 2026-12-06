import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from basketball_sim.data.loaders import load_nba_data
from basketball_sim.data.paths import TEAMS_JSON
from basketball_sim.web.app import create_app
from basketball_sim.web.export_static import export_static_site
from basketball_sim.web.lineups import PlayerIdResolver, to_bbref_abbr
from basketball_sim.web.predictions import (
    _predict_single_game,
    build_upcoming_predictions,
    get_fitted_model,
)


class TestWebPredictions(unittest.TestCase):
    def test_single_game_prediction_invariants(self) -> None:
        fitted = get_fitted_model()
        teams, _, league = load_nba_data(TEAMS_JSON)
        away = teams["Boston Celtics"]
        home = teams["Oklahoma City Thunder"]
        pred = _predict_single_game(
            fitted=fitted,
            away_stats=away,
            home_stats=home,
            league=league,
            away_rest=1.0,
            home_rest=2.0,
            is_neutral=False,
            game_seed=42,
            mc_games=100,
        )
        self.assertAlmostEqual(pred["home_win_prob"] + pred["away_win_prob"], 1.0, places=3)
        self.assertAlmostEqual(pred["proj_home_pts"] - pred["proj_away_pts"], pred["proj_margin_home"], delta=0.2)
        self.assertEqual(pred["home_win_prob"] >= 0.5, pred["proj_margin_home"] >= 0.0)

    def test_flask_routes_render_index_detail_and_json(self) -> None:
        teams, meta, league = load_nba_data(TEAMS_JSON)
        fake_event = {
            "id": "999001",
            "date": "2026-12-06T23:00Z",
            "competitions": [
                {
                    "venue": {"fullName": "TD Garden"},
                    "neutralSite": False,
                    "status": {"type": {"state": "pre", "shortDetail": "12/6 - 6:00 PM EST"}},
                    "odds": [{"details": "BOS -4.5", "spread": -4.5, "overUnder": 222.5}],
                    "competitors": [
                        {
                            "homeAway": "away",
                            "team": {
                                "displayName": "Miami Heat",
                                "shortDisplayName": "Heat",
                                "abbreviation": "MIA",
                                "logo": "",
                                "color": "98002e",
                            },
                            "records": [{"summary": "12-10"}],
                        },
                        {
                            "homeAway": "home",
                            "team": {
                                "displayName": "Boston Celtics",
                                "shortDisplayName": "Celtics",
                                "abbreviation": "BOS",
                                "logo": "",
                                "color": "007a33",
                            },
                            "records": [{"summary": "16-6"}],
                        },
                    ],
                }
            ],
        }

        def fake_fetch_day(_session, d: date):
            return [fake_event] if d.isoformat() == "2026-12-06" else []

        app = create_app()
        client = app.test_client()

        with (
            patch("basketball_sim.web.predictions.fetch_current_team_stats", return_value=(teams, meta, league, "test")),
            patch("basketball_sim.web.predictions._fetch_espn_day", side_effect=fake_fetch_day),
        ):
            payload = build_upcoming_predictions(days_ahead=2, force_refresh=True)
            with patch("basketball_sim.web.app.build_upcoming_predictions", return_value=payload):
                home_resp = client.get("/")
                self.assertEqual(home_resp.status_code, 200)
                self.assertIn(b"NBA Predictions", home_resp.data)
                self.assertIn(b"/game/999001", home_resp.data)

                detail_resp = client.get("/game/999001")
                self.assertEqual(detail_resp.status_code, 200)
                self.assertIn(b"Adjusted Matchup Inputs", detail_resp.data)
                self.assertIn(b"Boston Celtics", detail_resp.data)

                missing_resp = client.get("/game/does-not-exist")
                self.assertEqual(missing_resp.status_code, 404)

                about_resp = client.get("/about")
                self.assertEqual(about_resp.status_code, 200)
                self.assertIn(b"About the Model", about_resp.data)
                self.assertIn(b"The 6-State Markov Chain", about_resp.data)

                api_resp = client.get("/api/predictions?days=2")
                self.assertEqual(api_resp.status_code, 200)
                data = api_resp.get_json()
                self.assertEqual(data["days_ahead"], 2)

            with (
                tempfile.TemporaryDirectory() as tmpdir,
                patch("basketball_sim.web.export_static.build_upcoming_predictions", return_value=payload),
            ):
                out = export_static_site(output_dir=Path(tmpdir), days_ahead=2, force_refresh=False)
                self.assertTrue((out / "index.html").exists())
                self.assertTrue((out / "about" / "index.html").exists())
                self.assertTrue((out / "game" / "999001" / "index.html").exists())
                self.assertTrue((out / "api" / "predictions.json").exists())
                self.assertIn("game/999001/", (out / "index.html").read_text())

    def test_lineup_resolver_and_abbreviations(self) -> None:
        self.assertEqual(to_bbref_abbr("PHX"), "PHO")
        self.assertEqual(to_bbref_abbr("BKN"), "BRK")
        resolver = PlayerIdResolver()
        self.assertEqual(resolver.resolve("Jayson Tatum", "BOS"), "tatumja01")
        self.assertEqual(resolver.resolve("Miles Bridges", "PHO"), "bridgmi02")
        self.assertEqual(resolver.resolve("Mikal Bridges", "NYK"), "bridgmi01")
        self.assertEqual(resolver.resolve("Brand New Rookie", "BOS"), "name:brand_new_rookie")
