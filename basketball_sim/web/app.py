"""Flask web server for NBA matchup predictions."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

from flask import Flask, abort, jsonify, redirect, render_template, request, url_for

from basketball_sim.web.predictions import build_upcoming_predictions

WEB_DIR = Path(__file__).resolve().parent


def _find_game(payload: Dict[str, Any], game_id: str) -> Optional[Dict[str, Any]]:
    for day in payload.get("days", []):
        for game in day.get("games", []):
            if str(game.get("id")) == str(game_id):
                return game
    return None


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(WEB_DIR / "templates"),
        static_folder=str(WEB_DIR / "static"),
    )
    app.config["TEMPLATES_AUTO_RELOAD"] = True

    @app.route("/")
    def index() -> Any:
        force_refresh = request.args.get("refresh", default=0, type=int) == 1
        selected_day = request.args.get("day", default="ALL", type=str)
        data = build_upcoming_predictions(days_ahead=4, force_refresh=force_refresh)
        if force_refresh:
            return redirect(url_for("index", day=selected_day) if selected_day != "ALL" else url_for("index"))

        active_days = [d for d in data["days"] if d["game_count"] > 0]
        visible_days = (
            [d for d in active_days if d["date"] == selected_day]
            if selected_day != "ALL"
            else active_days
        )
        return render_template(
            "index.html",
            data=data,
            active_days=active_days,
            visible_days=visible_days,
            selected_day=selected_day,
            static_mode=False,
        )

    @app.route("/game/<game_id>")
    def game_detail(game_id: str) -> Any:
        data = build_upcoming_predictions(days_ahead=4, force_refresh=False)
        game = _find_game(data, game_id)
        if game is None:
            abort(404)
        return render_template("game.html", game=game, data=data, static_mode=False)

    @app.route("/about")
    def about() -> str:
        return render_template("about.html", static_mode=False)

    @app.route("/api/predictions")
    def api_predictions() -> Any:
        days_ahead = request.args.get("days", default=4, type=int)
        days_ahead = max(1, min(7, days_ahead))
        force_refresh = request.args.get("refresh", default=0, type=int) == 1
        data = build_upcoming_predictions(days_ahead=days_ahead, force_refresh=force_refresh)
        return jsonify(data)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the NBA Matchup Predictions web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=5050, help="Port to listen on")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    args = parser.parse_args()

    app = create_app()
    print(f"Serving NBA Matchup Predictions at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
