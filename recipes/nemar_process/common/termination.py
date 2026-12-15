"""Remember a SIGTERM even when an interrupted callback discards SystemExit."""

import signal

_received = False


def received() -> None:
    global _received
    _received = True


def reset() -> None:
    global _received
    _received = False


def check() -> None:
    if _received:
        raise SystemExit(128 + signal.SIGTERM)
