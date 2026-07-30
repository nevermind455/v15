"""
settlement_department.py — Independent settlement for QUANTUM PRIME X.

CONTINUOUS SETTLEMENT MODE: SettlementChecker runs as its own background task,
decoupled from the trading loop. It polls the `markets` table for rows in
AWAITING_SETTLEMENT whose official result is available, resolves them
(final price vs price-to-beat), computes win/loss + PnL, updates the portfolio,
model accuracy, and marks them SETTLED. A delayed result never blocks trading.

OFFICIAL-ONLY SETTLEMENT: the only source of truth for real markets is
Polymarket's on-chain resolution (`_fetch_polymarket_resolution`, source
'OFFICIAL'). A real market that has not officially resolved stays AWAITING and
is never guessed. Explicitly synthetic ``SIM-*`` markets can resolve from their
synthetic at-expiry price, but are tagged source 'TEST' and quarantined from all
official performance, calibration, and training data.

Tests inject a deterministic `outcome_provider` to drive settlement without the
network; its settlements are tagged source 'TEST' and are quarantined from
training/backtests exactly like the legacy SIM rows.

Settlement readiness: ready once now >= expiry + resolution_grace (or the short
settlement_sim_lag when a test resolver is injected).

Rules: never evaluate before settlement is available; only the official result
counts; one settlement per market.
"""
from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from config import ET, UTC, get_config, now_et
from data_department import MarketData, is_simulate
from database import get_db
from event_bus import EventType, get_bus
from logger import get_logger
from model_registry import get_registry
from state_manager import MarketPhase, get_state

log = get_logger("settlement")
ledger = get_logger("trade")   # unified per-trade PnL ledger -> logs/trade.log

_DEFERRED_NOTICE_INTERVAL_SECONDS = 60.0


@dataclass
class Settlement:
    market_id: str
    price_to_beat: float
    final_price: float
    official_outcome: str   # UP | DOWN
    prediction: str
    result: str             # WIN | LOSS | N/A
    pnl: float


class SettlementChecker:
    def __init__(self, data: MarketData, portfolio=None, registry=None,
                 dashboard=None, outcome_provider=None) -> None:
        self.cfg = get_config()
        self.data = data
        self.state = get_state()
        self.bus = get_bus()
        self.db = get_db()
        self.portfolio = portfolio
        self.registry = registry or get_registry()
        self.dashboard = dashboard
        # Optional deterministic resolver for tests: callable(m) -> (outcome,
        # final_price, source) or None. When set, settlement bypasses the network
        # and uses this instead of the official Polymarket fetch. Production
        # leaves this None -> official resolution is the ONLY source.
        self._outcome_provider = outcome_provider
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self.settled_count = 0
        self._deferred_notice_at: dict[tuple[str, str], float] = {}

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(
            self._loop(), name="qpx-settlement-checker"
        )
        log.info("[checker] settlement checker online (poll %ds)",
                 self.cfg.cycle.settlement_poll_interval)

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self) -> None:
        interval = self.cfg.cycle.settlement_poll_interval
        while self._running:
            try:
                await self._sweep()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — checker must never crash
                log.error("[checker] sweep error: %r", exc)
            await asyncio.sleep(interval)

    async def _sweep(self) -> None:
        self._report_pnl_monitor()
        # Crash-resilient recovery: any market that has expired but is not yet
        # SETTLED gets promoted to AWAITING_SETTLEMENT (capturing a final price
        # if the scheduler died before doing so), then settled when ready. This
        # ensures a market traded just before a crash is never orphaned.
        candidates = self.db.markets_in_phase(
            MarketPhase.DISCOVERED.value, MarketPhase.ANALYZED.value,
            MarketPhase.TRADED.value, MarketPhase.EXPIRED.value,
            MarketPhase.AWAITING_SETTLEMENT.value)
        now = now_et()
        sim = is_simulate()
        for m in candidates:
            # In a pure-SIM run (synthetic feed) with no injected resolver, don't
            # hit the network to resolve a real on-chain market — leave it
            # AWAITING for a real/live run. (A test resolver, when injected,
            # settles deterministically with no network and is allowed through.)
            if (sim and self._outcome_provider is None
                    and str(m["market_id"]).startswith("0x")):
                continue
            expiry = self._parse(m["expiry_et"])
            if expiry is None or now < expiry:
                continue  # still trading — leave it alone
            if m["phase"] != MarketPhase.AWAITING_SETTLEMENT.value:
                fp = m["final_price"] if m["final_price"] is not None \
                    else self.data.current_price()
                self.db.update_market(
                    m["market_id"], phase=MarketPhase.AWAITING_SETTLEMENT.value,
                    final_price=fp,
                    final_price_source="LOCAL_EXPIRY_FALLBACK")
                log.info("[checker] recovered orphaned %s (%s -> AWAITING_SETTLEMENT)",
                         m["market_id"], m["phase"])
                m = self.db.get_market(m["market_id"])
            if self._ready(m):
                await self._settle(m)
        self._report_pnl_monitor()

    def _report_pnl_monitor(self) -> None:
        """Publish a display heartbeat without changing PnL accounting."""
        if self.dashboard is None:
            return
        setter = getattr(self.dashboard, "set_pnl_monitor_status", None)
        if not callable(setter):
            return
        try:
            setter(
                pending=self.db.pending_settlement_count(),
                settled_count=self.settled_count,
            )
        except Exception:  # noqa: BLE001 - telemetry must never stop settlement
            return

    def _deferred_notice_due(self, market_id: str, reason: str) -> bool:
        notices = getattr(self, "_deferred_notice_at", None)
        if notices is None:
            notices = self._deferred_notice_at = {}
        key = (str(market_id), reason)
        now = time.monotonic()
        previous = notices.get(key)
        if (previous is not None
                and now - previous < _DEFERRED_NOTICE_INTERVAL_SECONDS):
            return False
        notices[key] = now
        return True

    def _clear_deferred_notices(self, market_id: str) -> None:
        notices = getattr(self, "_deferred_notice_at", None)
        if not notices:
            return
        market_id = str(market_id)
        for key in tuple(notices):
            if key[0] == market_id:
                notices.pop(key, None)

    def _ready(self, m) -> bool:
        expiry = self._parse(m["expiry_et"])
        if expiry is None:
            return True
        elapsed = (now_et() - expiry).total_seconds()
        # An injected test resolver settles fast (no on-chain finality to wait
        # for); the real official path waits the resolution grace window.
        if self._outcome_provider is not None:
            return elapsed >= self.cfg.cycle.settlement_sim_lag
        return elapsed >= self.cfg.cycle.resolution_grace

    async def _settle(self, m) -> None:
        market_id = m["market_id"]
        ptb = m["price_to_beat"]

        # An UNKNOWN/PENDING live submission may already be filled. Settling it
        # as N/A would permanently erase the position from accounting. Keep the
        # market awaiting until execution reconciliation reaches a final state.
        intent = self.db.unresolved_order_intent(market_id)
        if intent is not None:
            log.error("[checker] %s has unresolved live intent %s (%s) — "
                      "settlement deferred", market_id, intent["intent_key"],
                      intent["status"])
            return

        # Obtain the OFFICIAL outcome for real markets. Explicit SIM-* markets
        # and injected test resolvers are tagged TEST and remain quarantined from
        # official performance/training. An unresolved real market stays
        # AWAITING; its outcome is never fabricated from a price proxy.
        resolved = await self._official_outcome(m)
        if resolved is None:
            # not officially resolved yet — keep waiting unless past hard timeout
            expiry = self._parse(m["expiry_et"])
            waited = (now_et() - expiry).total_seconds() if expiry else 0
            if (waited > self.cfg.cycle.settlement_timeout
                    and self._deferred_notice_due(market_id, "official-resolution")):
                log.warning(
                    "[checker] %s still awaiting official Polymarket resolution "
                    "%.0fs past expiry; background PnL monitor remains active",
                    market_id, waited,
                )
            return
        try:
            if not isinstance(resolved, (tuple, list)) or len(resolved) not in {3, 4}:
                raise ValueError("settlement payload must contain 3 or 4 fields")
            official, final_price, source = resolved[:3]
            final_price = float(final_price)
        except (TypeError, ValueError):
            log.error("[checker] %s returned malformed settlement payload", market_id)
            return
        official = str(official).upper()
        if (official not in {"UP", "DOWN", "SPLIT"}
                or not math.isfinite(final_price) or final_price <= 0.0):
            log.error("[checker] %s returned invalid official outcome/price", market_id)
            return
        source = str(source or "").upper()
        if source not in {"OFFICIAL", "TEST"}:
            log.error("[checker] %s returned invalid settlement source %r",
                      market_id, source)
            return
        self._clear_deferred_notices(market_id)
        final_price_source = (
            str(resolved[3] or "").upper() if len(resolved) == 4
            else ("TEST" if source == "TEST" else "UNVERIFIED"))
        if final_price_source not in {
                "POLYMARKET_CRYPTO_CLOSE", "LOCAL_EXPIRY_FALLBACK",
                "TEST", "UNVERIFIED"}:
            log.error("[checker] %s returned invalid final-price source %r",
                      market_id, final_price_source)
            return

        side = m["side"]
        prediction = m["prediction"] or official
        if side:
            if side not in {"UP", "DOWN"}:
                log.error("[checker] %s has invalid ledger side %r", market_id, side)
                return
            try:
                size = float(m["size_usd"])
                shares = float(m["shares"])
                fees = float(m["fees_usd"] or 0.0)
            except (TypeError, ValueError):
                log.error("[checker] %s has malformed position ledger", market_id)
                return
            if (not math.isfinite(size) or size <= 0.0
                    or not math.isfinite(shares) or shares <= 0.0
                    or not math.isfinite(fees) or fees < 0.0):
                log.error("[checker] %s has invalid/non-finite position ledger", market_id)
                return
            result = "PUSH" if official == "SPLIT" else ("WIN" if side == official else "LOSS")
            pnl = self._pnl(m, result)
        else:
            result, pnl = "N/A", 0.0

        finalized = self.db.finalize_market_settlement(
            {
                "market_id": market_id, "event_id": m["event_id"],
                "cycle": m["cycle"], "price_to_beat": ptb,
                "final_price": final_price, "official_outcome": official,
                "prediction": prediction, "result": result, "pnl": pnl,
                "source": source, "final_price_source": final_price_source,
            },
            {
                "phase": MarketPhase.SETTLED.value, "final_price": final_price,
                "final_price_source": final_price_source,
                "official_outcome": official, "result": result, "pnl": pnl,
                "settle_source": source, "settled_et": now_et().isoformat(),
            },
            expected_market={
                key: m[key] for key in (
                    "phase", "event_id", "cycle", "price_to_beat", "side",
                    "size_usd", "shares", "fees_usd", "prediction", "trade_db_id")
                if key in m.keys()
            })
        if not finalized:
            current = self.db.get_market(market_id)
            if (current is not None
                    and current["phase"] != MarketPhase.SETTLED.value):
                log.warning("[checker] %s ledger changed or gained an unresolved "
                            "intent during settlement — deferred", market_id)
            else:
                log.info("[checker] %s already settled by another worker", market_id)
            return

        self.settled_count += 1
        log.info("[checker] SETTLED %s [%s] | beat=%.2f final=%.2f -> %s | pred=%s -> %s "
                 "| pnl=%+.2f", market_id, source, ptb, final_price, official,
                 prediction, result, pnl)

        # update portfolio + model accuracy (independent of trading loop)
        snap = None
        if self.portfolio:
            snap = self.portfolio.refresh()
            self.registry.record_performance(
                trades=snap.normal_trades, wins=snap.normal_wins,
                avg_edge=snap.normal_avg_edge)
            # persist a metrics time-series (previously the table went unused)
            self.db.record_metric("win_rate", snap.normal_win_rate)
            self.db.record_metric("official_all_win_rate", snap.official_win_rate)
            self.db.record_metric("roi", snap.roi)
            self.db.record_metric("bankroll", snap.bankroll)
            await self.bus.publish(EventType.PORTFOLIO_UPDATED, bankroll=snap.bankroll,
                                   trades=snap.normal_trades,
                                   win_rate=snap.normal_win_rate)
            # Unified PnL ledger -> logs/trade.log (pairs with the [exec] OPEN
            # line). One tailable record per real trade with the running totals,
            # so PnL/win-rate can be tracked live: `Get-Content logs\trade.log -Wait`.
            if side:
                ledger.info(
                    "SETTLE %s [%s] | %s->%s %+.2f | model %dW/%dL %.0f%% "
                    "| forced %d/%d excluded | PnL %+.2f | bank $%.2f",
                    market_id, source, prediction, result, pnl,
                    snap.normal_wins, snap.normal_trades - snap.normal_wins,
                    snap.normal_win_rate * 100, snap.forced_wins,
                    snap.forced_trades, snap.total_pnl, snap.bankroll)

        settlement = Settlement(market_id, ptb, final_price, official,
                                prediction, result, pnl)
        if self.dashboard:
            self.dashboard.set_settlement(settlement)
        await self.bus.publish(
            EventType.SETTLEMENT_RECEIVED, market_id=market_id, outcome=official,
            result=result, pnl=pnl, final_price=final_price)

    def _pnl(self, m, result: str) -> float:
        # L-3: explicit None handling so a genuine 0.0 is preserved (a truthy
        # `or` would treat a legitimate zero identically to a NULL).
        size = m["size_usd"] if m["size_usd"] is not None else 0.0
        shares = m["shares"] if m["shares"] is not None else 0.0
        try:
            fees = (m["fees_usd"] or 0.0) if "fees_usd" in m.keys() else 0.0
        except AttributeError:
            fees = m.get("fees_usd", 0.0) or 0.0
        payout = shares if result == "WIN" else (0.5 * shares if result == "PUSH" else 0.0)
        return round(payout - size - fees, 2)

    async def _official_outcome(self, m):
        """Return (outcome, final_price, source) or None if not yet resolved.

        Official Polymarket on-chain resolution ('OFFICIAL') is the ONLY source
        of truth — None until the market resolves (caller keeps it AWAITING and
        retries). There is deliberately NO price-proxy fallback: a fabricated
        outcome is worse than no outcome. A test may inject `_outcome_provider`
        to resolve deterministically without the network (tagged 'TEST').
        """
        if self._outcome_provider is not None:
            return self._outcome_provider(m)
        if is_simulate() and str(m["market_id"] or "").startswith("SIM-"):
            try:
                ptb = float(m["price_to_beat"])
                raw_final = (m["final_price"] if m["final_price"] is not None
                             else self.data.current_price())
                final = float(raw_final)
            except (KeyError, TypeError, ValueError):
                return None
            if (not math.isfinite(ptb) or ptb <= 0.0
                    or not math.isfinite(final) or final <= 0.0):
                return None
            outcome = "UP" if final > ptb else "DOWN" if final < ptb else "SPLIT"
            return outcome, final, "TEST"
        return await self._fetch_polymarket_resolution(m)

    async def _fetch_polymarket_resolution(self, m):
        """Fetch Polymarket's official resolution; None if not yet resolved.

        market_id holds the on-chain conditionId (0x…) and event_id the market
        slug — NEITHER is the numeric Gamma id that `GET /markets/{id}` expects.
        Querying that path with a conditionId 404s, which previously left every
        live market stuck in AWAITING_SETTLEMENT forever. We instead look the
        market up via Gamma query filters (condition_ids, then slug), each of
        which returns a list we take the first match from.
        """
        base = f"{self.cfg.feeds.polymarket_gamma_rest}/markets"
        # Resolution is only ever read for an ALREADY-EXPIRED market, which Gamma
        # marks closed=true. The /markets list filter DEFAULTS to excluding closed
        # markets, so a plain condition_ids/slug query returns an EMPTY list for a
        # resolved market — the bot then never sees the outcome and leaves it
        # AWAITING forever (the symptom: old markets stuck pending). So query with
        # closed=true first, then fall back to the unfiltered form for the brief
        # window where the close flag still lags the on-chain resolution.
        lookups = []
        for key, ident in (("condition_ids", m["market_id"]), ("slug", m["event_id"])):
            if ident:
                lookups.append({key: ident, "closed": "true"})
                lookups.append({key: ident})
        try:
            from http_client import aiohttp_session
            async with aiohttp_session() as s:
                for params in lookups:
                    async with s.get(base, params=params, timeout=10) as r:
                        payload = await r.json()
                    market = payload[0] if isinstance(payload, list) and payload \
                        else (payload if isinstance(payload, dict) else None)
                    outcome = (self._outcome_from_winning_asset(market, m)
                               or self._parse_official_outcome(market))
                    if outcome is not None:
                        final = await self._polymarket_crypto_close(m)
                        if final is None:
                            final = m["final_price"] if m["final_price"] is not None \
                                else m["price_to_beat"]
                            final_source = "LOCAL_EXPIRY_FALLBACK"
                        else:
                            final_source = "POLYMARKET_CRYPTO_CLOSE"
                        return (outcome, round(final, 2), "OFFICIAL", final_source)
        except Exception as exc:  # noqa: BLE001
            log.warning("[checker] resolution fetch failed for %s: %r", m["market_id"], exc)
            return None
        return None  # market found but not yet resolved -> caller keeps AWAITING

    @staticmethod
    def _outcome_from_winning_asset(payload, market_row) -> Optional[str]:
        if not isinstance(payload, dict):
            return None
        winner = (payload.get("winningAssetId")
                  or payload.get("winning_asset_id"))
        if winner in (None, ""):
            return None
        winner = str(winner)
        if winner == str(market_row["up_token_id"] or ""):
            return "UP"
        if winner == str(market_row["down_token_id"] or ""):
            return "DOWN"
        return None

    async def _polymarket_crypto_close(self, m) -> Optional[float]:
        start_iso = self._start_iso_from_slug(m["event_id"])
        expiry = self._parse(m["expiry_et"])
        if not start_iso or expiry is None:
            return None
        try:
            from http_client import aiohttp_session
            url = f"{self.cfg.feeds.polymarket_site_rest}/api/crypto/crypto-price"
            params = {
                "symbol": "BTC",
                "eventStartTime": start_iso,
                "variant": "fiveminute",
                "endDate": expiry.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            async with aiohttp_session() as s:
                async with s.get(url, params=params, timeout=10) as r:
                    payload = await r.json()
                    if r.status >= 400:
                        raise ConnectionError(str(payload)[:200])
            val = payload.get("closePrice") if isinstance(payload, dict) else None
            if val in (None, ""):
                return None
            close = float(val)
            return close if math.isfinite(close) and close > 0.0 else None
        except Exception as exc:  # noqa: BLE001
            log.warning("[checker] Polymarket crypto close fetch failed for %s: %r",
                        m["market_id"], exc)
            return None

    @staticmethod
    def _start_iso_from_slug(slug: str | None) -> Optional[str]:
        if not slug or "btc-updown-5m-" not in slug:
            return None
        try:
            ts = int(str(slug).rsplit("-", 1)[-1])
            return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _parse_official_outcome(p):
        """Map a Gamma market payload to UP/DOWN/SPLIT, or None if unresolved.

        ``closed`` only means trading has stopped; it is not resolution proof.
        Require explicit resolver status/flag or an explicit winning outcome.
        """
        if not isinstance(p, dict):
            return None
        status = str(p.get("umaResolutionStatus") or p.get("resolutionStatus") or "").lower()
        winner = p.get("winningOutcome") or p.get("winning_outcome")
        if winner:
            name = str(winner).strip().lower()
            if name in ("up", "yes", "above"):
                return "UP"
            if name in ("down", "no", "below"):
                return "DOWN"
            if name in ("split", "tie", "50/50"):
                return "SPLIT"
        resolved_flag = p.get("resolved")
        if isinstance(resolved_flag, str):
            resolved_flag = resolved_flag.strip().lower() == "true"
        resolved = status in {"resolved", "finalized"} or resolved_flag is True
        if not resolved:
            return None
        outcomes = p.get("outcomes")
        prices = p.get("outcomePrices")
        if isinstance(outcomes, str):
            import json
            try:
                outcomes = json.loads(outcomes)
            except ValueError:
                outcomes = None
        if isinstance(prices, str):
            import json
            try:
                prices = json.loads(prices)
            except ValueError:
                prices = None
        if outcomes and prices and len(outcomes) == len(prices):
            try:
                numeric = [float(x) for x in prices]
            except (TypeError, ValueError):
                return None
            if (not numeric or any(not math.isfinite(value) or not 0.0 <= value <= 1.0
                                   for value in numeric)):
                return None
            if (len(numeric) == 2 and abs(numeric[0] - 0.5) <= 0.02
                    and abs(numeric[1] - 0.5) <= 0.02):
                return "SPLIT"
            win_idx = max(range(len(numeric)), key=lambda i: numeric[i])
            # Resolution prices must identify a real winner. A transient 0.52 /
            # 0.48 quote on a merely closed market is not a settlement result.
            if numeric[win_idx] < 0.99:
                return None
            name = str(outcomes[win_idx]).strip().lower()
            if name in ("up", "yes", "above"):
                return "UP"
            if name in ("down", "no", "below"):
                return "DOWN"
        return None

    @staticmethod
    def _parse(s: str) -> Optional[datetime]:
        try:
            dt = datetime.fromisoformat(s)
            return dt if dt.tzinfo else dt.replace(tzinfo=ET)
        except (ValueError, TypeError):
            return None


if __name__ == "__main__":
    import os
    import tempfile
    os.environ.setdefault("QPX_SIMULATE", "1")
    # Throwaway DB so the self-test's CHK-/SIM- markets don't pollute the live DB.
    os.environ.setdefault("QPX_DB_PATH", os.path.join(tempfile.gettempdir(), "qpx_selftest.db"))
    from datetime import timedelta

    async def _demo() -> None:
        from data_department import DataDepartment
        from portfolio_department import get_portfolio
        dd = DataDepartment(); await dd.start(); await asyncio.sleep(1.5)
        db = get_db()
        # expiry well in the past so it's settle-ready under any sim lag default
        exp = (now_et() - timedelta(seconds=30)).isoformat()
        db.record_market("CHK-1", event_id="e", cycle=1,
                         price_to_beat=round(dd.data.current_price(), 2),
                         expiry_et=exp, phase=MarketPhase.AWAITING_SETTLEMENT.value,
                         side="UP", entry_price=0.5, size_usd=10.0, shares=20.0,
                         prediction="UP", final_price=dd.data.current_price() + 5)
        # deterministic TEST resolver (production resolves officially via network)
        def _resolver(m):
            final = round(m["final_price"] if m["final_price"] is not None
                          else dd.data.current_price(), 2)
            return ("UP" if final >= m["price_to_beat"] else "DOWN", final, "TEST")
        checker = SettlementChecker(dd.data, get_portfolio(),
                                    outcome_provider=_resolver); await checker.start()
        # drive a few sweeps deterministically regardless of poll interval
        for _ in range(4):
            await checker._sweep()
            await asyncio.sleep(0.3)
        await checker.stop(); await dd.stop()
        row = db.get_market("CHK-1")
        print("market phase:", row["phase"], "| result:", row["result"],
              "| pnl:", row["pnl"])

    asyncio.run(_demo())
