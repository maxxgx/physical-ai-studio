"""``python -m streamdeck_companion``: run the Stream Deck companion next to a running Studio.

Needs the ``streamdeck`` package and the system's hidapi library, plus read/write access to the deck
(a udev rule); see CES2027.md.
"""

import argparse
import asyncio
import os
import sys


def main() -> None:
    """Parse the options and run the companion until Ctrl-C."""
    parser = argparse.ArgumentParser(prog="python -m streamdeck_companion", description=__doc__)
    parser.add_argument(
        "--url",
        action="append",
        dest="urls",
        default=None,
        help="Studio address(es) to follow (pass multiple --url flags to follow both :3000 and :3001)",
    )
    parser.add_argument("--session", default=None, help="Follow this runtime session (default: the newest)")
    parser.add_argument("--brightness", type=int, default=70, help="Key brightness, 0-100")
    args = parser.parse_args()
    urls = args.urls or [f"http://127.0.0.1:{os.environ.get('PORT', '3000')}"]
    try:
        import StreamDeck  # noqa: F401  # pyrefly: ignore[missing-import]
    except ImportError:
        sys.exit("The streamdeck package is missing: uv pip install streamdeck (and apt install libhidapi-libusb0)")
    from streamdeck_companion.app import main as run

    try:
        asyncio.run(run(urls, args.session, args.brightness))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
