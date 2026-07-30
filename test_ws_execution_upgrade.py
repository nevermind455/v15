"""Offline regressions for the WebSocket and final-signing upgrade.

Every socket is loopback-only and every CLOB object is a fake.  The module
never imports a wallet key, derives authentication, or reaches an exchange.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import signal
import socket
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import conftest  # noqa: F401 - force hermetic paths and synthetic mode
del conftest

from config import (
    BotMode, FeedConfig, env_file_security_error, get_clock_offset, get_config, now_et)
from data_department import DataDepartment, MarketData
from database import Database
from event_bus import Event, EventType
from event_recorder import EventRecorder
from execution_department import ExecutionDepartment
from global_flow import GlobalFlowBook
from latency_metrics import (
    begin_ws_frame, end_ws_frame, event_loop_lag_monitor, get_latency_registry)
from main import _install_fast_event_loop, _install_shutdown_handlers
from state_manager import Market, get_state
from ws_runtime import ReconnectBackoff, get_ws_runtime, validate_text_frame


def _market(name: str = "WS-SAFE", seconds: float = 90.0) -> Market:
    return Market(
        name, f"btc-updown-5m-{name.lower()}", 68_000.0,
        now_et() + timedelta(seconds=seconds),
        now_et() + timedelta(seconds=seconds + 5), 1,
        up_token_id=f"{name}-UP", down_token_id=f"{name}-DOWN",
    )


def _fake_clob_modules():
    class AssetType:
        COLLATERAL = "COLLATERAL"

    class BalanceAllowanceParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class MarketOrderArgs:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class OrderType:
        FOK = "FOK"
        FAK = "FAK"

    names = [
        "py_clob_client_v2", "py_clob_client_v2.clob_types",
        "py_clob_client_v2.order_builder",
        "py_clob_client_v2.order_builder.constants",
    ]
    root = ModuleType(names[0])
    clob_types = ModuleType(names[1])
    clob_types.AssetType = AssetType
    clob_types.BalanceAllowanceParams = BalanceAllowanceParams
    clob_types.MarketOrderArgs = MarketOrderArgs
    clob_types.OrderType = OrderType
    builder = ModuleType(names[2])
    constants = ModuleType(names[3])
    constants.BUY = "BUY"
    return {
        names[0]: root, names[1]: clob_types, names[2]: builder,
        names[3]: constants,
    }


class ConfigurationAndRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        get_ws_runtime().reset()
        get_latency_registry().reset()

    def test_frame_queue_and_backoff_defaults_are_bounded(self) -> None:
        feeds = FeedConfig()
        self.assertLessEqual(feeds.ws_max_frame_bytes, 1024 * 1024)
        self.assertGreaterEqual(feeds.ws_trade_queue, 1)
        self.assertLessEqual(feeds.ws_trade_queue, 4096)
        dept = DataDepartment()
        self.assertEqual(dept._ws_kwargs("trade")["max_queue"], feeds.ws_trade_queue)
        self.assertEqual(dept._ws_kwargs("snapshot")["max_queue"], feeds.ws_snapshot_queue)
        self.assertIsNone(dept._ws_kwargs("trade")["compression"])
        self.assertIsNone(dept._ws_kwargs("trade")["ping_interval"])

        backoff = ReconnectBackoff(1.0, 8.0, 0.0, 3)
        self.assertEqual(backoff.next_delay(), 1.0)
        backoff.connected()
        self.assertFalse(backoff.valid_data())
        self.assertFalse(backoff.valid_data())
        self.assertGreater(backoff.current, 1.0)
        self.assertTrue(backoff.valid_data())
        self.assertEqual(backoff.current, 1.0)
        self.assertLessEqual(backoff.next_delay(), 8.0)

    def test_strict_configuration_rejects_attack_surface_and_auto_live_proxy(self) -> None:
        cfg = get_config()
        too_large = replace(
            cfg, feeds=replace(cfg.feeds, ws_max_frame_bytes=1024 * 1024 + 1))
        self.assertTrue(any("ws_max_frame_bytes" in error
                            for error in too_large.validation_errors()))
        auto_live = replace(
            cfg, mode=BotMode.LIVE_TRADING,
            feeds=replace(cfg.feeds, proxy_mode="AUTO", proxy_url=""))
        self.assertTrue(any("forbids" in error
                            for error in auto_live.validation_errors()))
        bad_proxy = replace(
            cfg, feeds=replace(cfg.feeds, proxy_mode="EXPLICIT",
                               proxy_url="http://proxy.invalid:notaport"))
        self.assertTrue(any("proxy" in error.lower()
                            for error in bad_proxy.validation_errors()))

    def test_oversized_binary_and_non_utf8_frames_fail_closed(self) -> None:
        registry = get_ws_runtime()
        self.assertIsNone(validate_text_frame(b"x" * 65, 64, "unit", registry))
        self.assertIsNone(validate_text_frame(b"\xff", 64, "unit", registry))
        state = registry.snapshot()["feeds"]["unit"]
        self.assertEqual(state["oversized_frames"], 1)
        self.assertEqual(state["malformed_frames"], 1)

    def test_proxy_policy_is_explicit_and_process_local(self) -> None:
        import http_client

        disabled = SimpleNamespace(feeds=replace(
            get_config().feeds, proxy_mode="DISABLED", proxy_url=""))
        with patch.dict(os.environ, {"HTTPS_PROXY": "http://inherited:8080"},
                        clear=False), patch.object(
                            http_client, "get_config", return_value=disabled):
            http_client._PROXY_POLICY_APPLIED = False
            self.assertEqual(http_client.configure_process_proxy_policy(), "disabled")
            self.assertNotIn("HTTPS_PROXY", os.environ)
            self.assertIsNone(http_client.websocket_proxy_value())

        explicit = SimpleNamespace(feeds=replace(
            get_config().feeds, proxy_mode="EXPLICIT",
            proxy_url="http://operator.example:3128"))
        with patch.dict(os.environ, {}, clear=False), patch.object(
                http_client, "get_config", return_value=explicit):
            http_client._PROXY_POLICY_APPLIED = False
            shown = http_client.configure_process_proxy_policy()
            self.assertEqual(shown, "explicit http://operator.example:3128")
            self.assertEqual(http_client.websocket_proxy_value(),
                             "http://operator.example:3128")

    def test_paths_with_spaces_and_database_permissions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="QPX path with spaces ") as directory:
            path = Path(directory) / "data folder" / "paper database.db"
            path.parent.mkdir()
            db = Database(str(path))
            try:
                self.assertEqual(db.query("PRAGMA quick_check")[0][0], "ok")
                self.assertTrue(path.exists())
            finally:
                db.close()

    def test_dotenv_is_checked_before_loading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dotenv = root / ".env"
            dotenv.write_text("QPX_ALLOW_LIVE=1\n", encoding="utf-8")
            if os.name == "posix":
                dotenv.chmod(0o644)
                self.assertIn("accessible", env_file_security_error(dotenv) or "")
                dotenv.chmod(0o600)
                self.assertIsNone(env_file_security_error(dotenv))
            link = root / "linked.env"
            try:
                link.symlink_to(dotenv)
            except OSError:
                return
            self.assertIn("non-symlink", env_file_security_error(link) or "")

    def test_event_recorder_has_payload_and_total_byte_caps(self) -> None:
        recorder = EventRecorder()
        recorder.learning = SimpleNamespace(
            event_max_payload_bytes=32, event_queue_max_bytes=1024)
        recorder._running = True
        recorder.capture("test", "oversized", {"value": "x" * 200})
        self.assertEqual(recorder.queue.qsize(), 0)
        self.assertEqual(recorder.dropped, 1)
        recorder._running = False

    def test_live_flow_freshness_ignores_wall_clock_jump(self) -> None:
        now = 1_700_000_000.0
        book = GlobalFlowBook(
            spot_weights={"binance": 1, "okx": 1, "bybit": 1},
            min_spot_venues=3, min_coverage=0.5, stale_seconds=3)
        for venue in ("binance", "okx", "bybit"):
            self.assertTrue(book.add_trade(
                venue, 30_000, 1, "buy", event_ts=now,
                received_ts=now, trade_id=venue))
        with patch("global_flow.time.time", return_value=now + 10_000):
            snapshot = book.snapshot(5)
            health = book.health()
        self.assertTrue(snapshot.trusted)
        self.assertTrue(all(row["fresh"] for row in health.values()
                            if row["enabled"]
                            and row["market_type"] == "spot"))

    def test_market_data_windows_ignore_wall_clock_jump(self) -> None:
        data = MarketData()
        self.assertTrue(data.add_cb_price(30_000))
        self.assertTrue(data.add_cb_price(30_001))
        self.assertTrue(data.set_pm_book(
            "UP", [{"price": 0.49, "size": 2}],
            [{"price": 0.51, "size": 2}]))
        with patch("data_department.time.time", return_value=time.time() + 10_000):
            self.assertEqual(len(data.tape_within(5)), 2)
            self.assertEqual(data.current_price(), 30_001)
            self.assertTrue(data.pm_book_is_fresh("UP", 5))

    def test_windows_keeps_native_asyncio_loop(self) -> None:
        fake_uvloop = SimpleNamespace(install=MagicMock())
        with patch("os.name", "nt"), patch.dict(
                sys.modules, {"uvloop": fake_uvloop}):
            _install_fast_event_loop()
        fake_uvloop.install.assert_not_called()


class StartupPreflightTests(unittest.IsolatedAsyncioTestCase):
    async def test_force_dry_run_blocks_before_live_balance_or_wallet_auth(self) -> None:
        import config
        import http_client
        import live_balance
        import main

        live_cfg = replace(get_config(), mode=BotMode.LIVE_TRADING)
        guard = MagicMock()
        guard.acquire.return_value = True
        with patch.dict(os.environ, {
                "BOT_MODE": "LIVE_TRADING", "QPX_FORCE_DRY_RUN": "1",
                "QPX_ALLOW_LIVE": "0", "QPX_ALLOW_WALLET_AUTH": "0",
        }, clear=False), patch.object(
                config, "get_config", return_value=live_cfg), patch.object(
                http_client, "configure_process_proxy_policy",
                return_value="disabled"), patch.object(
                main, "SingleInstanceGuard", return_value=guard), patch.object(
                live_balance, "fetch_live_usdc_balance") as balance:
            result = await main._amain(None)

        self.assertEqual(result, 2)
        balance.assert_not_called()
        guard.close.assert_called_once()


class LocalWebSocketTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        get_ws_runtime().reset()
        get_latency_registry().reset()

    async def test_fragmented_message_reassembles_and_oversized_message_closes(self) -> None:
        import websockets
        from websockets.asyncio.server import serve
        from websockets.exceptions import ConnectionClosed

        async def fragmented(ws):
            await ws.send(['{"type":"ticker",', '"price":"68000"}'])

        async with serve(fragmented, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with websockets.connect(
                    f"ws://127.0.0.1:{port}", proxy=None,
                    max_size=1024, compression=None) as client:
                raw_socket = client.transport.get_extra_info("socket")
                self.assertEqual(
                    raw_socket.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY), 1)
                payload = await client.recv()
                self.assertEqual(json.loads(payload)["price"], "68000")

        async def oversized(ws):
            try:
                await ws.send("x" * 4096)
                await ws.wait_closed()
            except ConnectionClosed:
                pass

        async with serve(oversized, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with websockets.connect(
                    f"ws://127.0.0.1:{port}", proxy=None,
                    max_size=1024, compression=None) as client:
                with self.assertRaises(ConnectionClosed):
                    await client.recv()

    async def test_trade_burst_is_preserved_with_bounded_websockets_queue(self) -> None:
        import websockets
        from websockets.asyncio.server import serve
        from websockets.exceptions import ConnectionClosed

        total = 300
        # Exchange timestamps live on the corrected/server clock. Using raw
        # host time makes this test order-dependent after clock-correction tests.
        now_ms = int((time.time() + get_clock_offset()) * 1000)

        async def sender(ws):
            for trade_id in range(1, total + 1):
                await ws.send(json.dumps({
                    "p": "68000", "q": "0.001", "m": False,
                    "t": trade_id, "T": now_ms + trade_id // 10,
                    "E": now_ms + trade_id // 10,
                }))

        department = DataDepartment()
        async with serve(sender, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with websockets.connect(
                    f"ws://127.0.0.1:{port}", proxy=None, max_queue=8,
                    max_size=64 * 1024, compression=None) as client:
                while len(department.data.trades) < total:
                    try:
                        raw = await client.recv()
                    except ConnectionClosed:
                        break
                    self.assertTrue(await department._on_binance_trade(raw))
        self.assertEqual(len(department.data.trades), total)
        self.assertEqual(
            get_ws_runtime().state("binance").estimated_trade_loss, 0)

    async def test_snapshot_coalescing_keeps_newest_only(self) -> None:
        class FakeSocket:
            def __init__(self):
                self.items = ["snapshot-1", "snapshot-2", "snapshot-3"]

            async def recv(self):
                if self.items:
                    return self.items.pop(0)
                await asyncio.sleep(1.0)

        department = DataDepartment()
        newest = await department._recv_live_edge(
            FakeSocket(), 0.1, coalesce=True, drain_ms=5.0,
            feed="snapshot_test")
        self.assertEqual(newest, "snapshot-3")
        self.assertEqual(
            get_ws_runtime().state("snapshot_test").snapshots_coalesced, 2)

    async def test_subscription_ack_malformed_and_wrong_shape_never_count_as_data(self) -> None:
        department = DataDepartment()
        self.assertFalse(await department._on_coinbase(
            json.dumps({"type": "subscriptions", "channels": []})))
        self.assertFalse(await department._on_binance_trade("{"))
        self.assertFalse(await department._on_binance_trade("[]"))
        self.assertFalse(await department._on_binance_trade(
            '{"p":NaN,"q":1,"t":1,"T":1,"E":1}'))
        backoff = ReconnectBackoff(0.1, 1.0, 0.0, 3)
        backoff.connected()
        self.assertEqual(backoff.valid_messages, 0)

    async def test_silent_socket_and_failed_application_heartbeat_surface(self) -> None:
        class SilentSocket:
            async def recv(self):
                await asyncio.sleep(10)

        department = DataDepartment()
        with self.assertRaises(ConnectionError):
            await department._recv_guarded(
                SilentSocket(), 0.01, coalesce=False, feed="silent",
                heartbeat_task=None)

        class BrokenSocket:
            async def send(self, _payload):
                raise OSError("closed")

        department._running = True
        heartbeat = asyncio.create_task(
            department._ws_heartbeat(BrokenSocket(), "ping", 0.0))
        # _ws_heartbeat has a conservative 5s minimum; inject an already failed
        # task to test the guarded receive path without waiting five seconds.
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)
        with self.assertRaises(ConnectionError):
            await department._recv_guarded(
                SilentSocket(), 0.1, coalesce=False, feed="heartbeat",
                heartbeat_task=heartbeat)
        department._running = False

    async def test_guarded_receive_is_cancelled_and_drained_with_owner(self) -> None:
        started = asyncio.Event()
        cancelled = asyncio.Event()

        class PendingSocket:
            async def recv(self):
                started.set()
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    cancelled.set()
                    raise

        department = DataDepartment()
        owner = asyncio.create_task(
            department._recv_guarded(
                PendingSocket(), 30.0, coalesce=False,
                feed="cancelled-owner", heartbeat_task=None))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        owner.cancel()
        await asyncio.gather(owner, return_exceptions=True)

        await asyncio.wait_for(cancelled.wait(), timeout=1.0)
        self.assertFalse(any(
            task.get_name() == "qpx-cancelled-owner-recv"
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task()))

    async def test_dns_failure_returns_to_library_resolver(self) -> None:
        import http_client

        class DirectResolver:
            async def gethostbyname(self, _host, _family):
                raise OSError("direct DNS down")

        fake_aiodns = SimpleNamespace(
            DNSResolver=lambda nameservers: DirectResolver())
        loop = asyncio.get_running_loop()
        http_client._WS_DNS_CACHE.clear()
        with patch.object(loop, "getaddrinfo", AsyncMock(
                side_effect=OSError("system DNS down"))), patch.dict(
                    sys.modules, {"aiodns": fake_aiodns}):
            self.assertIsNone(await http_client._resolve_ws_host(
                "unresolvable.invalid"))

    async def test_aiohttp_pool_is_reused_and_bounded(self) -> None:
        import http_client

        feeds = replace(
            get_config().feeds, dns_nameservers="", proxy_mode="DISABLED",
            http_pool_limit=7, http_pool_per_host=3)
        fake_config = SimpleNamespace(feeds=feeds)
        with patch.object(http_client, "get_config", return_value=fake_config):
            first = await http_client._shared_aiohttp_session()
            second = await http_client._shared_aiohttp_session()
            self.assertIs(first, second)
            self.assertFalse(first.trust_env)
            self.assertEqual(first.connector.limit, 7)
            self.assertEqual(first.connector.limit_per_host, 3)
            await http_client.close_http_clients()
            self.assertTrue(first.closed)

    async def test_preresolved_tls_keeps_original_sni_and_hostname(self) -> None:
        import http_client

        disabled = SimpleNamespace(feeds=replace(
            get_config().feeds, proxy_mode="DISABLED"))
        with patch.object(http_client, "get_config", return_value=disabled), \
                patch.object(http_client, "_resolve_ws_host", AsyncMock(
                    return_value="203.0.113.10")):
            kwargs = await http_client._websocket_dns_overrides(
                "wss://feed.example/ws")
        self.assertEqual(kwargs["host"], "203.0.113.10")
        self.assertEqual(kwargs["port"], 443)
        self.assertEqual(kwargs["server_hostname"], "feed.example")

    async def test_endpoint_failover_after_pre_data_failure(self) -> None:
        import http_client

        calls: list[str] = []

        class OneMessageSocket:
            async def recv(self):
                return "data"

            async def send(self, _payload):
                return None

        @asynccontextmanager
        async def fake_connect(uri, **_kwargs):
            calls.append(uri)
            if uri.endswith("one"):
                raise OSError("first endpoint unavailable")
            yield OneMessageSocket()

        department = DataDepartment()
        department.feeds = replace(
            department.feeds, reconnect_base_delay=0.01,
            reconnect_max_delay=0.02, reconnect_jitter=0.0)
        department._running = True

        async def handler(_raw):
            department._running = False
            return True

        with patch.object(http_client, "websocket_connect", fake_connect):
            await asyncio.wait_for(department._ws_loop(
                "failover", ["wss://endpoint-one", "wss://endpoint-two"],
                handler, optional=True), timeout=1.0)
        self.assertEqual(calls[:2], ["wss://endpoint-one", "wss://endpoint-two"])

    async def test_event_loop_lag_is_measured_with_monotonic_clock(self) -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(event_loop_lag_monitor(stop, 0.005))
        await asyncio.sleep(0.01)
        time.sleep(0.03)  # intentional local fault injection
        await asyncio.sleep(0.015)
        stop.set()
        await task
        stage = get_latency_registry().snapshot()["stages"]["event_loop_lag"]
        self.assertGreater(stage["max_us"], 10_000)

    async def test_live_frame_records_decode_normalize_and_update_stages(self) -> None:
        department = DataDepartment()
        now_ms = int(time.time() * 1000)
        frame = json.dumps({
            "p": "68000", "q": "0.01", "m": False,
            "t": 1, "T": now_ms, "E": now_ms,
        })
        token = begin_ws_frame("binance", time.monotonic_ns())
        try:
            self.assertTrue(await department._on_binance_trade(frame))
        finally:
            end_ws_frame(token)
        stages = get_latency_registry().snapshot()["stages"]
        for name in (
                "socket_receive_to_json_decoded",
                "json_decoded_to_normalized",
                "normalized_to_shared_state"):
            self.assertEqual(stages[name]["count"], 1)

    async def test_graceful_task_stop_and_signal_callback(self) -> None:
        department = DataDepartment()
        await department.start()
        await asyncio.sleep(0)
        await department.stop()
        self.assertFalse(department._tasks)
        self.assertIsNone(department._lag_task)

        callbacks = {}

        class FakeLoop:
            def add_signal_handler(self, sig, callback):
                callbacks[sig] = callback

        stopped = []
        _install_shutdown_handlers(FakeLoop(), lambda: stopped.append(True))
        callbacks[signal.SIGINT]()
        self.assertEqual(stopped, [True])


class OrderingAndRotationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        get_ws_runtime().reset()
        get_latency_registry().reset()

    async def test_duplicate_out_of_order_stale_and_future_trades_are_rejected(self) -> None:
        department = DataDepartment()
        now_ms = int(time.time() * 1000)

        def trade(identifier, stamp):
            return json.dumps({"p": "68000", "q": "0.01", "m": False,
                               "t": identifier, "T": stamp, "E": stamp})

        self.assertTrue(await department._on_binance_trade(trade(10, now_ms)))
        self.assertFalse(await department._on_binance_trade(trade(10, now_ms)))
        self.assertFalse(await department._on_binance_trade(trade(9, now_ms)))
        self.assertFalse(await department._on_binance_trade(
            trade(11, now_ms - 60_000)))
        self.assertFalse(await department._on_binance_trade(
            trade(11, now_ms + 60_000)))
        self.assertEqual(len(department.data.trades), 1)
        state = get_ws_runtime().state("binance")
        self.assertEqual(state.duplicate_frames, 1)
        self.assertEqual(state.out_of_order_frames, 1)
        self.assertEqual(state.stale_frames, 1)
        self.assertEqual(state.future_frames, 1)

    async def test_trade_sequence_gap_is_reported_without_dropping_later_trade(self) -> None:
        department = DataDepartment()
        stamp = int(time.time() * 1000)
        for identifier in (1, 4):
            self.assertTrue(await department._on_binance_trade(json.dumps({
                "p": "68000", "q": "0.01", "m": False,
                "t": identifier, "T": stamp, "E": stamp,
            })))
        state = get_ws_runtime().state("binance")
        self.assertEqual(state.sequence_gaps, 1)
        self.assertEqual(state.estimated_trade_loss, 2)
        self.assertEqual(len(department.data.trades), 2)

    async def test_coinbase_trade_sequence_gap_and_duplicates_are_observable(self) -> None:
        department = DataDepartment()
        stamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        def trade(identifier):
            return json.dumps({
                "type": "match", "price": "68000", "size": "0.01",
                "side": "sell", "trade_id": identifier, "time": stamp,
            })

        self.assertTrue(await department._on_coinbase(trade(100)))
        self.assertTrue(await department._on_coinbase(trade(103)))
        self.assertFalse(await department._on_coinbase(trade(103)))
        self.assertFalse(await department._on_coinbase(trade(102)))
        state = get_ws_runtime().state("coinbase")
        self.assertEqual(state.sequence_gaps, 1)
        self.assertEqual(state.estimated_trade_loss, 2)
        self.assertEqual(state.duplicate_frames, 1)
        self.assertEqual(state.out_of_order_frames, 1)
        self.assertEqual(len(department.data.cb_trades), 2)

    async def test_derivatives_sequence_and_timestamp_validation(self) -> None:
        department = DataDepartment()
        now_ms = int(time.time() * 1000)

        def trade(identifier, stamp=now_ms):
            return json.dumps({
                "e": "aggTrade", "p": "68000", "q": "0.01",
                "m": False, "a": identifier, "T": stamp, "E": stamp,
            })

        self.assertTrue(await department._on_binance_futures(trade(50)))
        self.assertTrue(await department._on_binance_futures(trade(53)))
        self.assertFalse(await department._on_binance_futures(trade(53)))
        self.assertFalse(await department._on_binance_futures(
            trade(54, now_ms - 60_000)))
        state = get_ws_runtime().state("derivatives")
        self.assertEqual(state.sequence_gaps, 1)
        self.assertEqual(state.estimated_trade_loss, 2)
        self.assertEqual(state.duplicate_frames, 1)
        self.assertEqual(state.stale_frames, 1)
        self.assertEqual(len(department.data.perp_trades), 2)

    async def test_market_rotation_ignores_delta_until_new_snapshot(self) -> None:
        department = DataDepartment()
        department.set_pm_tokens("OLD-UP", "OLD-DOWN")
        snapshot = json.dumps({
            "event_type": "book", "asset_id": "OLD-UP",
            "timestamp": int(time.time() * 1000),
            "bids": [{"price": "0.49", "size": "100"}],
            "asks": [{"price": "0.51", "size": "100"}],
        })
        self.assertTrue(department._parse_pm(snapshot))
        self.assertTrue(department.data.pm_up_book.asks)
        department.data.add_pm_trade("UP", 0.51, 1, "buy")
        self.assertTrue(department.data.pm_book_events)
        self.assertTrue(department.data.pm_trade_events)

        department.set_pm_tokens("NEW-UP", "NEW-DOWN")
        self.assertFalse(department.data.pm_up_book.asks)
        self.assertFalse(department.data.pm_book_events)
        self.assertFalse(department.data.pm_trade_events)
        self.assertFalse(department._parse_pm(snapshot))
        delta = json.dumps({
            "event_type": "price_change", "timestamp": int(time.time() * 1000),
            "price_changes": [{"asset_id": "NEW-UP", "side": "SELL",
                               "price": "0.52", "size": "10"}],
        })
        self.assertFalse(department._parse_pm(delta))
        self.assertFalse(department._pm_resync_required)
        self.assertFalse(department.data.pm_book_synchronized)
        self.assertFalse(department.data.pm_up_book.asks)

    async def test_snapshot_rejects_crossed_and_nonfinite_levels(self) -> None:
        data = MarketData()
        self.assertFalse(data.set_pm_book(
            "UP", [{"price": 0.6, "size": 1}],
            [{"price": 0.5, "size": 1}]))
        self.assertFalse(data.set_pm_book(
            "UP", [{"price": float("nan"), "size": 1}], []))
        self.assertFalse(data.pm_up_book.bids)

        department = DataDepartment()
        self.assertFalse(department._set_pm_quote("UP", 0.61, 0.59))

    async def test_final_level_removal_validates_resulting_book(self) -> None:
        data = MarketData()
        self.assertTrue(data.set_pm_book(
            "UP", [{"price": 0.49, "size": 2}],
            [{"price": 0.51, "size": 2}]))
        self.assertTrue(data.update_pm_level("UP", "BUY", 0.49, 0))
        self.assertIsNone(data.pm_up_book.best_bid)
        self.assertEqual(data.pm_up_book.best_ask, 0.51)

    async def test_authoritative_quotes_prune_stale_complement_levels(self) -> None:
        data = MarketData()
        self.assertTrue(data.set_pm_book(
            "UP", [(0.96, 10.72), (0.95, 5.0), (0.94, 122.89)],
            [(0.97, 384.05), (0.98, 1162.47)]))
        self.assertTrue(data.update_pm_level(
            "UP", "SELL", 0.95, 9.28,
            best_bid="0.94", best_ask="0.95"))
        self.assertEqual(data.pm_up_book.bids[0][0], 0.94)
        self.assertEqual(data.pm_up_book.asks[0], (0.95, 9.28))

        self.assertTrue(data.set_pm_book(
            "DOWN", [(0.03, 384.05), (0.02, 1162.47)],
            [(0.04, 10.72), (0.05, 5.0), (0.06, 122.89)]))
        self.assertTrue(data.update_pm_level(
            "DOWN", "BUY", 0.05, 9.28,
            best_bid="0.05", best_ask="0.06"))
        self.assertEqual(data.pm_down_book.bids[0], (0.05, 9.28))
        self.assertEqual(data.pm_down_book.asks[0][0], 0.06)



class FinalExecutionBoundaryTests(unittest.IsolatedAsyncioTestCase):
    def _strict_executor(self):
        data = MarketData()
        data.set_pm_book(
            "UP", [{"price": 0.49, "size": 100}],
            [{"price": 0.51, "size": 100}])
        data.set_pm_book(
            "DOWN", [{"price": 0.48, "size": 100}],
            [{"price": 0.52, "size": 100}])
        data.pm_book_synchronized = True
        data.global_flow_snapshot = lambda *_args: SimpleNamespace(
            trusted=True, active_venues=("binance", "coinbase", "bybit"),
            coverage=0.47)
        executor = ExecutionDepartment(data)
        health = {
            "feeds": {
                "chainlink": "LIVE", "coinbase": "LIVE",
                "polymarket": "LIVE",
            },
            "health_ok": True,
        }
        executor.state = SimpleNamespace(snapshot=lambda: health)
        return executor, data, health

    async def test_strict_gate_requires_core_flow_and_synchronized_books(self) -> None:
        executor, data, health = self._strict_executor()
        self.assertIn(
            "clock is not corroborated", executor._strict_feed_readiness("UP"))
        with patch(
                "execution_department.corrected_clock_status",
                return_value=(True, "test corroborated")):
            self.assertIsNone(executor._strict_feed_readiness("UP"))

            health["feeds"]["coinbase"] = "DISCONNECTED"
            self.assertIn("core feed not LIVE", executor._strict_feed_readiness("UP"))
            health["feeds"]["coinbase"] = "LIVE"

            data.global_flow_snapshot = lambda *_args: SimpleNamespace(
                trusted=False, active_venues=(), coverage=0.0)
            self.assertIn("global flow untrusted", executor._strict_feed_readiness("UP"))
            data.global_flow_snapshot = lambda *_args: SimpleNamespace(
                trusted=True, active_venues=("binance", "coinbase", "bybit"),
                coverage=0.47)

            data.pm_book_synchronized = False
            self.assertIn("not synchronized", executor._strict_feed_readiness("UP"))

    async def test_live_strict_gate_does_not_accept_only_corrected_clock(self) -> None:
        executor, _data, _health = self._strict_executor()
        executor.cfg = replace(executor.cfg, mode=BotMode.LIVE_TRADING)
        with (
            patch("execution_department.corrected_clock_status", return_value=(True, "corrected")),
            patch("execution_department.clock_status", return_value=(False, "host clock differs")),
        ):
            reason = executor._strict_feed_readiness("UP")
        self.assertIsNotNone(reason)
        self.assertIn("clock is not corroborated", reason)

    async def test_connected_dry_run_skips_fill_when_strict_gate_fails(self) -> None:
        executor, _data, _health = self._strict_executor()
        market = _market("STRICT-DRY")
        with (patch("execution_department.is_simulate", return_value=False),
              patch.object(
                  executor, "_strict_feed_readiness",
                  return_value="global flow untrusted: 0 venues, 0% coverage")):
            ref = await executor._place(
                market, "UP", 0.51, 5.10, 10.0)
        self.assertIsNone(ref)
        self.assertEqual(executor._last_place_status, "FAILED")
        self.assertIn("global flow untrusted", executor._last_place_reason)

    async def test_scheduler_readiness_uses_same_connected_execution_gate(self) -> None:
        executor, _data, _health = self._strict_executor()
        with (patch("execution_department.is_simulate", return_value=False),
              patch.object(
                  executor, "_strict_feed_readiness",
                  return_value="Polymarket book stale: DOWN")):
            self.assertEqual(
                executor.connected_feed_readiness("UP"),
                "Polymarket book stale: DOWN")
        with (patch("execution_department.is_simulate", return_value=True),
              patch.object(
                  executor, "_strict_feed_readiness",
                  return_value="should be bypassed")):
            self.assertIsNone(executor.connected_feed_readiness("UP"))

    async def test_operator_live_kill_is_rechecked_at_signing_boundary(self) -> None:
        data = MarketData()
        self.assertTrue(data.set_pm_book(
            "UP", [{"price": 0.49, "size": 100}],
            [{"price": 0.51, "size": 100}]))
        market = _market("FINAL-LIVE-KILL")
        get_state().set_market(market)
        executor = ExecutionDepartment(data)
        with (patch("execution_department.is_simulate", return_value=False),
              patch("execution_department.force_dry_run", return_value=False),
              patch("execution_department.live_allowed", return_value=False)):
            reason = executor._final_market_and_risk_check(
                market, market.up_token_id, "UP", 0.55, 10.0, 18.18,
                usdc=100.0, allowance=100.0)
        self.assertIn("QPX_ALLOW_LIVE", reason)

    async def _run_moving_guard_case(self, mutation: str) -> tuple[object, object]:
        data = MarketData()
        data.set_pm_book(
            "UP", [{"price": 0.49, "size": 100}],
            [{"price": 0.51, "size": 100}])
        market = _market(f"FINAL-{mutation.upper()}")
        get_state().set_market(market)

        with tempfile.TemporaryDirectory() as directory:
            db = Database(str(Path(directory) / "execution.db"))
            db.record_market(
                market.market_id, event_id=market.event_id, cycle=1,
                up_token_id=market.up_token_id,
                down_token_id=market.down_token_id,
                expiry_et=market.expiration_et.isoformat(), phase="DISCOVERED")

            class FakeClob:
                def __init__(self):
                    self.balance_calls = 0
                    self.signs = 0
                    self.posts = 0

                def get_tick_size(self, _token):
                    return 0.01

                def get_neg_risk(self, _token):
                    return False

                def get_balance_allowance(self, _params):
                    self.balance_calls += 1
                    if self.balance_calls == 2:
                        if mutation == "book":
                            data.set_pm_book(
                                "UP", [{"price": 0.49, "size": 100}],
                                [{"price": 0.60, "size": 100}])
                        else:
                            market.expiration_et = now_et() - timedelta(seconds=1)
                    return {"balance": 100_000_000,
                            "allowances": {"exchange": 100_000_000}}

                def create_market_order(self, _args):
                    self.signs += 1
                    return {"id": "fake-signed-reference"}

                def post_order(self, _signed, _order_type):
                    self.posts += 1
                    return {"success": True, "status": "matched",
                            "orderID": "fake-order"}

            executor = ExecutionDepartment(data)
            executor.db = db
            executor._clob = FakeClob()
            executor.cfg = SimpleNamespace(
                pm_signature_type=0,
                feeds=SimpleNamespace(stale_feed_seconds=10.0),
                risk=SimpleNamespace(
                    live_min_seconds_left=5.0, min_position_usd=1.0,
                    live_order_type="FOK", live_order_attempts=1,
                    live_order_retry_delay=0.0, live_call_timeout=1.0,
                    max_slippage=0.05),
                require_live_credentials=lambda: [],
            )
            fake = executor._clob
            with patch.dict(sys.modules, _fake_clob_modules()):
                result = await executor._place_live(
                    market, "UP", 0.55, 10.0, 18.18)
            intent = db.query(
                "SELECT status,error FROM order_intents ORDER BY id DESC LIMIT 1")
            db.close()
            return result, SimpleNamespace(fake=fake, intent=intent)

    async def test_slow_balance_then_moved_book_blocks_before_signing(self) -> None:
        result, state = await self._run_moving_guard_case("book")
        self.assertIsNone(result)
        self.assertEqual(state.fake.signs, 0)
        self.assertEqual(state.fake.posts, 0)
        self.assertEqual(state.intent[0]["status"], "FAILED")

    async def test_time_window_expiring_during_preparation_blocks_signing(self) -> None:
        result, state = await self._run_moving_guard_case("time")
        self.assertIsNone(result)
        self.assertEqual(state.fake.signs, 0)
        self.assertEqual(state.fake.posts, 0)
        self.assertEqual(state.intent[0]["status"], "FAILED")

    async def test_user_stream_hint_only_triggers_authoritative_rest_reconciliation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db = Database(str(Path(directory) / "hints.db"))
            market = _market("USER-HINT")
            db.record_market(
                market.market_id, event_id=market.event_id, cycle=1,
                up_token_id=market.up_token_id,
                down_token_id=market.down_token_id,
                expiry_et=market.expiration_et.isoformat(), phase="DISCOVERED")
            db.create_order_intent(
                "hint-intent", market_id=market.market_id,
                token_id=market.up_token_id, side="UP", order_type="FOK",
                requested_price=0.5, requested_notional=2.0,
                requested_shares=4.0, attempts=1, status="UNKNOWN",
                order_ref="hint-order")
            executor = ExecutionDepartment(MarketData())
            executor.db = db
            executor.cfg = replace(get_config(), mode=BotMode.LIVE_TRADING)
            executor.reconcile_all_orders = AsyncMock()
            await executor.start()
            try:
                await executor._on_user_order_update(Event(
                    EventType.USER_ORDER_UPDATE,
                    {"order_ref": "hint-order", "status": "MATCHED"}))
                await asyncio.sleep(0.08)
                executor.reconcile_all_orders.assert_awaited()
                self.assertEqual(
                    db.unresolved_order_intent_by_ref("hint-order")["status"],
                    "UNKNOWN")
            finally:
                await executor.stop()
                db.close()

    async def test_user_subscription_ack_is_not_a_reconciliation_event(self) -> None:
        recorder = EventRecorder()
        published = []

        async def publish(kind, **payload):
            published.append((kind, payload))

        recorder.bus = SimpleNamespace(publish=publish)
        count = await recorder._handle_user_frame(
            json.dumps({"type": "subscribed", "id": "not-an-order"}),
            time.monotonic_ns(), "market")
        self.assertEqual(count, 0)
        self.assertFalse(published)

    async def test_user_event_from_rotated_market_is_rejected(self) -> None:
        recorder = EventRecorder()
        active = _market("ACTIVE-USER")
        recorder.state = SimpleNamespace(current_market=lambda: active)
        published = []

        async def publish(kind, **payload):
            published.append((kind, payload))

        recorder.bus = SimpleNamespace(publish=publish)
        count = await recorder._handle_user_frame(json.dumps({
            "event_type": "order", "order_id": "old-order",
            "market": "OLD-MARKET", "asset_id": "OLD-TOKEN",
            "status": "MATCHED", "timestamp": int(time.time() * 1000),
        }), time.monotonic_ns(), active.market_id)
        self.assertEqual(count, 0)
        self.assertFalse(published)


if __name__ == "__main__":
    unittest.main(verbosity=2)
