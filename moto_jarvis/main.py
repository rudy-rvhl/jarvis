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
    import os

    # HTTPS: mobile browsers only grant camera/microphone access to secure
    # origins, so phone-sensor mode requires TLS. Generate a self-signed pair
    # with `python scripts/make_cert.py`, then set both paths in .env.
    certfile = os.environ.get("SSL_CERTFILE", "").strip() or None
    keyfile = os.environ.get("SSL_KEYFILE", "").strip() or None
    scheme = "https" if certfile and keyfile else "http"

    print(BANNER)
    print(f"  HUD:  {scheme}://localhost:{CONFIG.hud_port}")
    if scheme == "http":
        print("  Note: phone camera/mic capture requires HTTPS — "
              "run scripts/make_cert.py and set SSL_CERTFILE/SSL_KEYFILE.\n")
    else:
        print("  TLS enabled — phone sensors may be linked.\n")

    uvicorn.run(
        "moto_jarvis.server:app",
        host="0.0.0.0",
        port=CONFIG.hud_port,
        log_level="warning",  # our own logs carry the narrative
        ssl_certfile=certfile,
        ssl_keyfile=keyfile,
    )


if __name__ == "__main__":
    main()
