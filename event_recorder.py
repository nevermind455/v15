"""Asynchronous event-level recorder for research and loss attribution.

Raw normalized market events are queued on the trading event loop, then written
in bounded batches off-loop.  Parquet is the primary format; JSONL is a visible
fallback if PyArrow is unavailable.  SQLite stores only batch summaries so high
frequency telemetry cannot starve order handling.

The optional authenticated Polymarket user channel is read-only. It records
order/trade lifecycle updates (MATCHED -> MINED -> CONFIRMED and failures) but
never submits, cancels, signs an order, or redeems anything. Deriving missing L2
credentials is separately protected as a wallet-authentication signature.
"""
from __future__ import annotations

import asyncio
from collections import deque
import json
import math
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from config import BotMode, get_clock_offset, get_config
from database import get_db
from event_bus import Event, EventType, get_bus
from logger import get_logger
from latency_metrics import (
    begin_ws_frame, end_ws_frame, get_latency_registry, mark_json_decoded,
    mark_normalized)
from state_manager import get_state
from ws_runtime import ReconnectBackoff, finite_timestamp_relation, get_ws_runtime, validate_text_frame

log = get_logger("system")


_SENSITIVE_FRAGMENTS = (
    "secret", "private", "passphrase", "password", "api_key", "apikey",
    "authorization", "signature", "signed_order", "auth_header",
)
_USER_SAFE_FIELDS = {
    "event_type", "type", "status", "order_id", "orderID", "orderId", "id",
    "trade_id", "tradeID", "market", "market_id", "asset_id", "side", "price",
    "size", "size_matched", "matched_size", "timestamp", "created_at",
}


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value}")


_STRICT_JSON_DECODER = json.JSONDecoder(parse_constant=_reject_json_constant)


def _sanitize(value: Any, depth: int = 0) -> Any:
    if depth > 8:
        return "<max-depth>"
    if isinstance(value, dict):
        cleaned = {}
        for key, child in value.items():
            normalized = str(key).lower().replace("-", "_")
            cleaned[str(key)] = ("<redacted>" if any(part in normalized for part in _SENSITIVE_FRAGMENTS)
                                 else _sanitize(child, depth + 1))
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_sanitize(item, depth + 1) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class EventRecorder:
    def __init__(self) -> None:
        self.cfg = get_config()
        self.learning = self.cfg.learning
        self.bus = get_bus()
        self.db = get_db()
        self.state = get_state()
        self.queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(
            maxsize=max(1000, int(self.learning.event_queue_size)))
        self._running = False
        self._worker: Optional[asyncio.Task] = None
        self._user_task: Optional[asyncio.Task] = None
        self._batch_sequence = 0
        self._recorder_run_id = uuid.uuid4().hex
        self._manifested_dropped = 0
        self._buffered_bytes = 0
        self._user_event_keys: deque[tuple[str, ...]] = deque(maxlen=2048)
        self._user_event_key_set: set[tuple[str, ...]] = set()
        self.dropped = 0
        self.written = 0
        self.format = "parquet"
        self._ws_runtime = get_ws_runtime()
        self.bus.subscribe(EventType.DATA_CAPTURE, self._on_capture)
        for event_type in (EventType.MARKET_DISCOVERED, EventType.TRADE_EXECUTED,
                           EventType.SETTLEMENT_RECEIVED,
                           EventType.RISK_DECISION_MADE):
            self.bus.subscribe(event_type, self._on_lifecycle)

    async def start(self) -> None:
        if not self.learning.event_recording:
            return
        if self._running:
            return
        self._running = True
        Path(self.learning.event_dir).mkdir(parents=True, exist_ok=True)
        self._worker = asyncio.create_task(self._writer_loop(), name="qpx-event-writer")
        if (self.learning.user_stream_enabled
                and self.cfg.mode == BotMode.LIVE_TRADING):
            self._user_task = asyncio.create_task(
                self._user_stream_loop(), name="qpx-polymarket-user-stream")
        log.info("[recorder] event collection enabled -> %s", self.learning.event_dir)

    async def stop(self) -> None:
        self._running = False
        if self._user_task:
            self._user_task.cancel()
        if self._worker:
            # A sentinel wakes the writer so shutdown flushes immediately.
            try:
                self.queue.put_nowait({"_stop": True})
            except asyncio.QueueFull:
                pass
        tasks = [task for task in (self._user_task, self._worker) if task]
        if tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=max(1.0, float(getattr(
                        getattr(self.cfg, "feeds", None),
                        "ws_shutdown_timeout", 10.0))))
            except asyncio.TimeoutError:
                log.error("[recorder] bounded shutdown expired; abandoning telemetry flush")
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        self._user_task = self._worker = None

    async def _on_capture(self, event: Event) -> None:
        self.capture(**event.payload)

    async def _on_lifecycle(self, event: Event) -> None:
        payload = dict(event.payload)
        market = self.state.current_market()
        if market and event.type == EventType.MARKET_DISCOVERED:
            payload.update({
                "event_id": market.event_id, "price_to_beat": market.price_to_beat,
                "expiration_et": market.expiration_et.isoformat(),
                "up_token_id": market.up_token_id, "down_token_id": market.down_token_id,
                "fees_enabled": market.fees_enabled,
                "taker_fee_rate": market.taker_fee_rate,
            })
        self.capture("qpx_lifecycle", event.type.value, payload,
                     market_id=payload.get("market_id"))

    def capture(self, source: str, event_type: str, payload: Any,
                event_ts: float | None = None, received_ts: float | None = None,
                market_id: str | None = None) -> None:
        if not self._running:
            return
        try:
            received = (float(received_ts) if received_ts is not None
                        else time.time() + get_clock_offset())
        except (TypeError, ValueError):
            received = time.time() + get_clock_offset()
        if not math.isfinite(received) or received <= 0.0:
            received = time.time() + get_clock_offset()
        try:
            event_time = float(event_ts) if event_ts is not None else None
        except (TypeError, ValueError):
            event_time = None
        if event_time is not None and (not math.isfinite(event_time) or event_time <= 0.0):
            event_time = None
        market = self.state.current_market()
        try:
            seconds_remaining = float(market.seconds_remaining()) if market else None
        except (TypeError, ValueError):
            seconds_remaining = None
        if (seconds_remaining is not None
                and not math.isfinite(seconds_remaining)):
            seconds_remaining = None
        try:
            payload_json = json.dumps(
                _sanitize(payload), separators=(",", ":"), sort_keys=True,
                default=str, allow_nan=False)
        except (TypeError, ValueError, OverflowError):
            self.dropped += 1
            get_latency_registry().increment("recorder_malformed_events")
            return
        payload_bytes = len(payload_json.encode("utf-8"))
        learning = getattr(self, "learning", None)
        if payload_bytes > int(getattr(
                learning, "event_max_payload_bytes", 64 * 1024)):
            self.dropped += 1
            get_latency_registry().increment("recorder_oversized_events")
            return
        record_bytes = payload_bytes + 512
        buffered_bytes = int(getattr(self, "_buffered_bytes", 0))
        if (buffered_bytes + record_bytes
                > int(getattr(
                    learning, "event_queue_max_bytes", 32 * 1024 * 1024))):
            self.dropped += 1
            get_latency_registry().increment("recorder_queue_pressure")
            return
        row = {
            "schema_version": 3,
            "received_ts": received,
            "event_ts": event_time,
            "latency_ms": (max(0.0, (received - event_time) * 1000.0)
                           if event_time is not None else None),
            "source": str(source),
            "event_type": str(event_type),
            "market_id": market_id or (market.market_id if market else None),
            "event_id": market.event_id if market else None,
            "seconds_remaining": seconds_remaining,
            "payload_json": payload_json,
            "_record_bytes": record_bytes,
        }
        try:
            self.queue.put_nowait(row)
        except asyncio.QueueFull:
            self.dropped += 1
            get_latency_registry().increment("recorder_queue_pressure")
            if self.dropped in {1, 10, 100} or self.dropped % 1000 == 0:
                log.error("[recorder] queue full; dropped %d event(s)", self.dropped)
        else:
            self._buffered_bytes = buffered_bytes + record_bytes
            get_latency_registry().set_gauge(
                "recorder_buffered_bytes", self._buffered_bytes)

    async def _writer_loop(self) -> None:
        batch: list[dict[str, Any]] = []
        flush_every = max(0.25, float(self.learning.event_flush_seconds))
        batch_size = max(100, int(self.learning.event_batch_size))
        deadline = time.monotonic() + flush_every
        while self._running or not self.queue.empty():
            timeout = max(0.0, deadline - time.monotonic())
            try:
                item = await asyncio.wait_for(self.queue.get(), timeout=timeout)
            except asyncio.TimeoutError:
                item = None
            if item and not item.get("_stop"):
                batch.append(item)
            if len(batch) >= batch_size or time.monotonic() >= deadline or (not self._running and batch):
                if batch:
                    current, batch = batch, []
                    current_bytes = sum(
                        int(row.pop("_record_bytes", 0)) for row in current)
                    try:
                        summary = await asyncio.to_thread(self._write_batch, current)
                    except Exception as exc:  # noqa: BLE001 - telemetry must not stop trading
                        self.dropped += len(current)
                        log.error("[recorder] batch write failed (%d events): %r", len(current), exc)
                    else:
                        # The shard is durable even if its SQLite catalogue entry
                        # cannot be recorded.  Never report persisted rows as lost.
                        self.written += len(current)
                        try:
                            await asyncio.to_thread(self.db.record_event_batch, **summary)
                            self._manifested_dropped = max(
                                self._manifested_dropped,
                                int(summary["dropped_count"]))
                        except Exception as exc:  # noqa: BLE001 - data already persisted
                            log.error("[recorder] batch manifest failed for %s: %r",
                                      summary["path"], exc)
                    finally:
                        self._buffered_bytes = max(
                            0, self._buffered_bytes - current_bytes)
                        get_latency_registry().set_gauge(
                            "recorder_buffered_bytes", self._buffered_bytes)
                deadline = time.monotonic() + flush_every

    def _write_batch(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        self._batch_sequence += 1
        first_ts = min(float(row["received_ts"]) for row in rows)
        last_ts = max(float(row["received_ts"]) for row in rows)
        day = datetime.fromtimestamp(first_ts, tz=timezone.utc).strftime("%Y-%m-%d")
        directory = Path(self.learning.event_dir) / day
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.fromtimestamp(first_ts, tz=timezone.utc).strftime("%H%M%S_%f")
        stem = f"events_{stamp}_{self._batch_sequence:06d}_{uuid.uuid4().hex[:8]}"
        target = directory / f"{stem}.parquet"
        temporary = directory / f".{stem}.parquet.tmp"
        format_name = "parquet"
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            table = pa.Table.from_pylist(rows)
            pq.write_table(table, temporary, compression="zstd", use_dictionary=True)
            temporary.replace(target)
        except Exception as parquet_error:  # PyArrow can fail after importing
            temporary.unlink(missing_ok=True)
            format_name = "jsonl"
            target = directory / f"{stem}.jsonl"
            temporary = directory / f".{stem}.jsonl.tmp"
            try:
                with temporary.open("w", encoding="utf-8") as handle:
                    for row in rows:
                        handle.write(json.dumps(
                            row, sort_keys=True, allow_nan=False) + "\n")
                    handle.flush()
                temporary.replace(target)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise
            if self.format != "jsonl":
                log.warning("[recorder] Parquet write unavailable (%s); using JSONL fallback",
                            type(parquet_error).__name__)
        self.format = format_name
        sources = sorted({str(row["source"]) for row in rows})
        markets = sorted({str(row["market_id"]) for row in rows if row.get("market_id")})
        return {
            "path": str(target), "format": format_name, "event_count": len(rows),
            "first_ts": first_ts, "last_ts": last_ts,
            "sources_json": json.dumps(sources), "markets_json": json.dumps(markets),
            "dropped_count": self.dropped,
            "dropped_delta": max(
                0, self.dropped - int(getattr(self, "_manifested_dropped", 0))),
            "recorder_run_id": str(getattr(self, "_recorder_run_id", "")),
        }

    async def _user_auth(self) -> Optional[dict[str, str]]:
        if not (self.cfg.pm_api_key and self.cfg.pm_api_secret and self.cfg.pm_api_passphrase):
            if not self.cfg.pm_private_key:
                return None
            try:
                def derive():
                    from py_clob_client_v2.client import ClobClient
                    kwargs = {
                        "key": self.cfg.pm_private_key, "chain_id": 137,
                        "signature_type": self.cfg.pm_signature_type,
                    }
                    if self.cfg.pm_funder:
                        kwargs["funder"] = self.cfg.pm_funder
                    client = ClobClient(
                        self.cfg.feeds.polymarket_clob_rest, **kwargs)
                    from clob_auth import configure_l2_auth
                    return configure_l2_auth(
                        client, self.cfg, "read-only user-stream authentication")
                creds = await asyncio.to_thread(derive)
                value = (lambda *names: next(
                    (creds.get(name) if isinstance(creds, dict) else getattr(creds, name, None)
                     for name in names
                     if (creds.get(name) if isinstance(creds, dict)
                         else getattr(creds, name, None))), None))
                api_key = value("api_key", "apiKey", "key")
                secret = value("api_secret", "apiSecret", "secret")
                passphrase = value("api_passphrase", "apiPassphrase", "passphrase")
                if api_key and secret and passphrase:
                    return {"apiKey": str(api_key), "secret": str(secret),
                            "passphrase": str(passphrase)}
            except Exception as exc:  # never expose credential values
                log.warning("[recorder] could not derive user-stream credentials: %s",
                            type(exc).__name__)
            return None
        return {"apiKey": self.cfg.pm_api_key, "secret": self.cfg.pm_api_secret,
                "passphrase": self.cfg.pm_api_passphrase}

    async def _user_stream_loop(self) -> None:
        """Record authenticated order/trade status updates; read-only."""
        auth = await self._user_auth()
        if auth is None:
            log.warning("[recorder] user stream disabled: API key/secret/passphrase not configured; "
                        "REST order journal remains active")
            return
        from http_client import websocket_connect

        backoff = ReconnectBackoff(
            self.cfg.feeds.reconnect_base_delay,
            self.cfg.feeds.reconnect_max_delay,
            self.cfg.feeds.reconnect_jitter,
            self.cfg.feeds.reconnect_recovery_messages)
        while self._running:
            try:
                market = self.state.current_market()
                markets = [market.market_id] if market else []
                self._ws_runtime.connecting(
                    "polymarket_user", self.cfg.feeds.polymarket_user_ws)
                async with websocket_connect(
                        self.cfg.feeds.polymarket_user_ws,
                        open_timeout=self.cfg.feeds.ws_open_timeout,
                        ping_interval=None,
                        close_timeout=self.cfg.feeds.ws_close_timeout,
                        max_queue=self.cfg.feeds.ws_critical_queue,
                        max_size=self.cfg.feeds.ws_max_frame_bytes,
                        write_limit=self.cfg.feeds.ws_write_limit,
                        compression=("deflate" if self.cfg.feeds.ws_compression
                                     else None)) as ws:
                    backoff.connected()
                    # Authentication is sent to the server but never passed to capture().
                    await ws.send(json.dumps({"auth": auth, "markets": markets, "type": "user"}))
                    subscribed_market = market.market_id if market else None
                    while self._running:
                        current = self.state.current_market()
                        current_id = current.market_id if current else None
                        if current_id != subscribed_market:
                            break  # reconnect with the new market filter
                        try:
                            raw = await asyncio.wait_for(
                                ws.recv(), timeout=self.cfg.feeds.ws_pm_heartbeat_interval)
                        except asyncio.TimeoutError:
                            await ws.send("PING")
                            try:
                                raw = await asyncio.wait_for(
                                    ws.recv(), timeout=self.cfg.feeds.ws_ping_timeout)
                            except asyncio.TimeoutError as exc:
                                raise ConnectionError(
                                    "Polymarket user-stream heartbeat timed out") from exc
                        received_ns = time.monotonic_ns()
                        raw = validate_text_frame(
                            raw, self.cfg.feeds.ws_max_frame_bytes,
                            "polymarket_user", self._ws_runtime)
                        if raw is None:
                            continue
                        if raw.strip().upper() == "PONG":
                            self._ws_runtime.control("polymarket_user")
                            continue
                        valid_events = await self._handle_user_frame(
                            raw, received_ns, current_id)
                        if valid_events:
                            self._ws_runtime.valid("polymarket_user")
                            # Recovery is measured in independently received data
                            # frames, not the number of events batched into one
                            # frame. One unusually large batch must not reset a
                            # reconnect storm's backoff by itself.
                            backoff.valid_data()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._ws_runtime.disconnected("polymarket_user")
                log.warning("[recorder] Polymarket user stream unavailable: %r", exc)
                delay = backoff.next_delay()
                await asyncio.sleep(delay)

    async def _handle_user_frame(self, raw: str, received_ns: int,
                                 current_id: str | None) -> int:
        token = begin_ws_frame("polymarket_user", received_ns)
        try:
            try:
                payload = _STRICT_JSON_DECODER.decode(raw)
                mark_json_decoded()
            except (TypeError, ValueError):
                self._ws_runtime.count("polymarket_user", "malformed_frames")
                return 0
            events = payload if isinstance(payload, list) else [payload]
            valid_events = 0
            for item in events:
                if not isinstance(item, dict):
                    self._ws_runtime.count("polymarket_user", "malformed_frames")
                    continue
                kind = str(item.get("event_type") or item.get("type") or "user_event")
                if kind.strip().lower() in {
                        "ack", "subscribed", "subscription", "connected", "pong"}:
                    self._ws_runtime.control("polymarket_user")
                    continue
                event_ms = item.get("timestamp")
                try:
                    event_ts = float(event_ms)
                    if event_ts > 1e12:
                        event_ts /= 1000.0
                except (TypeError, ValueError, OverflowError):
                    event_ts = None
                if event_ms is not None and event_ts is None:
                    self._ws_runtime.count("polymarket_user", "malformed_frames")
                    continue
                if event_ts is not None:
                    relation = finite_timestamp_relation(
                        event_ts, time.time() + get_clock_offset(),
                        max_lag=max(300.0, self.cfg.feeds.ws_quiet_read_timeout),
                        max_future=self.cfg.feeds.global_flow_max_future_skew_seconds)
                    if relation == "stale":
                        self._ws_runtime.count("polymarket_user", "stale_frames")
                        continue
                    if relation == "future":
                        self._ws_runtime.count("polymarket_user", "future_frames")
                        continue
                    if relation != "valid":
                        self._ws_runtime.count("polymarket_user", "malformed_frames")
                        continue
                summary = self._user_public_summary(item)
                if not summary:
                    self._ws_runtime.control("polymarket_user")
                    continue
                explicit_market = str(summary.get("market_id") or "")
                if explicit_market and current_id and explicit_market != current_id:
                    self._ws_runtime.count("polymarket_user", "stale_frames")
                    continue
                active = self.state.current_market()
                explicit_asset = str(summary.get("asset_id") or "")
                if (explicit_asset and active is not None
                        and explicit_asset not in {
                            str(active.up_token_id or ""),
                            str(active.down_token_id or ""),
                        }):
                    self._ws_runtime.count("polymarket_user", "stale_frames")
                    continue
                event_key = (
                    str(current_id or ""),
                    str(summary.get("order_ref") or ""),
                    str(summary.get("status") or ""), kind,
                    str(summary.get("trade_id") or summary.get("tradeID") or ""),
                    str(event_ms or ""),
                )
                if event_key in self._user_event_key_set:
                    self._ws_runtime.count("polymarket_user", "duplicate_frames")
                    continue
                if len(self._user_event_keys) == self._user_event_keys.maxlen:
                    oldest = self._user_event_keys.popleft()
                    self._user_event_key_set.discard(oldest)
                self._user_event_keys.append(event_key)
                self._user_event_key_set.add(event_key)
                mark_normalized()
                valid_events += 1
                self.capture("polymarket_user", kind, summary,
                             event_ts=event_ts, market_id=current_id)
                await self.bus.publish(EventType.USER_ORDER_UPDATE, **summary)
            return valid_events
        finally:
            end_ws_frame(token)

    @staticmethod
    def _user_public_summary(item: dict[str, Any]) -> dict[str, Any]:
        """Whitelist non-secret lifecycle fields; never persist signed bodies."""
        summary = {str(key): _sanitize(value) for key, value in item.items()
                   if str(key) in _USER_SAFE_FIELDS}
        order_ref = next((summary.get(key) for key in (
            "order_id", "orderID", "orderId", "id") if summary.get(key)), None)
        if order_ref is not None:
            summary["order_ref"] = str(order_ref)[:256]
        market_ref = summary.get("market_id") or summary.get("market")
        if market_ref is not None:
            summary["market_id"] = str(market_ref)[:256]
        return summary if order_ref is not None else {}


__all__ = ["EventRecorder"]
