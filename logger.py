"""
logger.py — ET-aware multi-stream logging for QUANTUM PRIME X.

Five logical streams (each its own file under logs/, plus console for system
and error):
    system      -> logs/system.log
    error       -> logs/error.log
    trade       -> logs/trade.log
    settlement  -> logs/settlement.log
    websocket   -> logs/websocket.log

All timestamps are rendered in America/New_York ET via an ET formatter so the
log files match the dashboard and trade records (never UTC).
"""
from __future__ import annotations

import logging
from datetime import datetime
from logging import Logger

from config import ET, LOG_DIR, get_clock_offset, get_config


class _ETFormatter(logging.Formatter):
    """Formatter that prints timestamps in ET regardless of system clock TZ."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        # Use the same server-derived correction as now_et(), market expiry, and
        # DB records so one event has one timestamp throughout the running bot.
        dt = datetime.fromtimestamp(record.created + get_clock_offset(), tz=ET)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.strftime("%Y-%m-%d %H:%M:%S")


_FMT = "%(asctime)s ET | %(levelname)-7s | %(name)-10s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"

_STREAMS = {
    "system": "system.log",
    "error": "error.log",
    "trade": "trade.log",
    "settlement": "settlement.log",
    "websocket": "websocket.log",
}

_LOGGERS: dict[str, Logger] = {}
_CONSOLE_STREAMS = {"system", "error"}


def _build(name: str, filename: str) -> Logger:
    cfg = get_config()
    logger = logging.getLogger(f"qpx.{name}")
    logger.setLevel(getattr(logging, cfg.log_level, logging.INFO))
    logger.propagate = False

    if logger.handlers:  # already configured
        return logger

    fmt = _ETFormatter(_FMT, datefmt=_DATEFMT)

    fh = logging.FileHandler(LOG_DIR / filename, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    if name in _CONSOLE_STREAMS:
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        # keep console quieter than files unless DEBUG requested
        ch.setLevel(logging.WARNING if name == "error" else logger.level)
        logger.addHandler(ch)

    return logger


def get_logger(stream: str = "system") -> Logger:
    """Return one of the named log streams (system/error/trade/settlement/websocket)."""
    if stream not in _STREAMS:
        stream = "system"
    if stream not in _LOGGERS:
        _LOGGERS[stream] = _build(stream, _STREAMS[stream])
    return _LOGGERS[stream]


def reset_logs() -> list[str]:
    """Truncate every log file for a fresh run. Closes each stream's open
    FileHandler before truncating (so we're not fighting an append handle), then
    reopens it on the now-empty file. Console handlers are left untouched.
    Returns the list of files cleared. Call BEFORE the run does any logging."""
    cleared = []
    for name, filename in _STREAMS.items():
        path = LOG_DIR / filename
        logger = get_logger(name)   # ensure it exists so we reopen cleanly
        fhs = [h for h in list(logger.handlers) if isinstance(h, logging.FileHandler)]
        for h in fhs:
            h.close()
            logger.removeHandler(h)
        try:
            open(path, "w").close()   # truncate to empty
            cleared.append(filename)
        except OSError:
            pass
        for h in fhs:                 # reopen on the fresh file
            nh = logging.FileHandler(path, encoding="utf-8")
            nh.setFormatter(h.formatter)
            logger.addHandler(nh)
    return cleared


# Convenience singletons
system_log = get_logger("system")
error_log = get_logger("error")
trade_log = get_logger("trade")
settlement_log = get_logger("settlement")
websocket_log = get_logger("websocket")


if __name__ == "__main__":
    system_log.info("QUANTUM PRIME X logger online")
    trade_log.info("trade stream test")
    settlement_log.info("settlement stream test")
    websocket_log.info("websocket stream test")
    error_log.error("error stream test")
    print(f"Logs writing to: {LOG_DIR}")
