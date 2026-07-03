"""Entry point — ``python -m moto_jarvis.main``.

Boots the HUD server (which in turn boots the orchestrator on startup).
"""

from __future__ import annotations

import logging

import uvicorn

from .config import CONFIG

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-24s %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
)

BANNER = r"""
   __  __       _              _   _   ___  __   _____ ___
  |  \/  | ___ | |_ ___       | | /_\ | _ \ \ \ / /_ _/ __|
  | |\/| |/ _ \|  _/ _ \  _   | |/ _ \|   /  \ V / | |\__ \
  |_|  |_|\___/ \__\___/ | |__| / /_\ \_|_\   \_/ |___|___/
                          \____/
        Just A Rather Very Intelligent Servicing system
"""


def main() -> None:
    print(BANNER)
    print(f"  HUD:  http://localhost:{CONFIG.hud_port}\n")
    uvicorn.run(
        "moto_jarvis.server:app",
        host="0.0.0.0",
        port=CONFIG.hud_port,
        log_level="warning",  # our own logs carry the narrative
    )


if __name__ == "__main__":
    main()
