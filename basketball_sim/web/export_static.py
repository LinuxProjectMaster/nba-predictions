"""Export live NBA predictions into a static GitHub Pages site in `docs/`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from flask import render_template

from basketball_sim.data.paths import PROJECT_ROOT
from basketball_sim.web.app import WEB_DIR, create_app
from basketball_sim.web.predictions import build_upcoming_predictions

DEFAULT_DOCS_DIR = PROJECT_ROOT / "docs"


def export_static_site(
    output_dir: Path = DEFAULT_DOCS_DIR,
    days_ahead: int = 4,
    force_refresh: bool = True,
) -> Path:
    """Render index.html, per-game detail pages, CSS, and JSON into `output_dir`."""
    data = build_upcoming_predictions(days_ahead=days_ahead, force_refresh=force_refresh)
    active_days = [d for d in data["days"] if d["game_count"] > 0]

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / ".nojekyll").write_text("")

    static_out = output_dir / "static"
    shutil.copytree(WEB_DIR / "static", static_out)

    api_out = output_dir / "api"
    api_out.mkdir(parents=True, exist_ok=True)
    (api_out / "predictions.json").write_text(json.dumps(data, indent=2) + "\n")

    app = create_app()
    with app.app_context():
        index_html = render_template(
            "index.html",
            data=data,
            active_days=active_days,
            visible_days=active_days,
            selected_day="ALL",
            static_mode=True,
        )
        (output_dir / "index.html").write_text(index_html)

        about_dir = output_dir / "about"
        about_dir.mkdir(parents=True, exist_ok=True)
        (about_dir / "index.html").write_text(render_template("about.html", static_mode=True))

        for day in active_days:
            for game in day["games"]:
                game_dir = output_dir / "game" / str(game["id"])
                game_dir.mkdir(parents=True, exist_ok=True)
                game_html = render_template(
                    "game.html",
                    game=game,
                    data=data,
                    static_mode=True,
                )
                (game_dir / "index.html").write_text(game_html)

    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export static NBA predictions site to docs/.")
    parser.add_argument("--days", type=int, default=4)
    parser.add_argument("--output", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--no-refresh", action="store_true")
    args = parser.parse_args()

    out = export_static_site(
        output_dir=args.output,
        days_ahead=args.days,
        force_refresh=not args.no_refresh,
    )
    print(f"Exported static predictions site to {out}")


if __name__ == "__main__":
    main()
