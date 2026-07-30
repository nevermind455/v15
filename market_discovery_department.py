"""
market_discovery_department.py — Automatic BTC 5-minute market detection.

Discovers the currently active Polymarket BTC 5-minute Up/Down market, extracts
market ID, event ID, price-to-beat, expiration and settlement times, verifies it
is the correct/active market, and tracks the next cycle. No manual market IDs.

Live path queries the Polymarket Gamma API. Synthetic mode (QPX_SIMULATE=1)
fabricates a market anchored to the current synthetic BTC price so the lifecycle
runs end-to-end offline.
"""
from __future__ import annotations

import os
import math
import statistics
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from config import get_config, now_et
from data_department import MarketData, is_simulate
from logger import get_logger
from state_manager import Market

log = get_logger("system")
_CLOCK_SAMPLES: deque[float] = deque(maxlen=9)
PREPARED_MARKET_TIME_TOLERANCE_SECONDS = 2.0


@dataclass(frozen=True)
class PreparedMarket:
    """Read-only identity for the immediately upcoming market.

    The opening price is intentionally absent: BTC five-minute markets use the
    Chainlink price at the next window's open, which is unknowable before that
    instant. A prepared identity can warm metadata and isolated books, but it
    cannot become tradeable until ``activate_prepared`` re-fetches the canonical
    payload and establishes the official price-to-beat.
    """

    market_id: str
    event_id: str
    start_et: datetime
    expiration_et: datetime
    settlement_et: datetime
    up_token_id: str
    down_token_id: str
    fees_enabled: bool
    taker_fee_rate: float


class MarketDiscoveryDepartment:
    def __init__(self, data: MarketData) -> None:
        self.cfg = get_config()
        self.data = data
        self._cycle = 0

    async def discover(self) -> Optional[Market]:
        self._cycle += 1
        if is_simulate():
            return self._synthetic_market()
        return await self._discover_live()

    async def prepare_next(self, current: Market) -> Optional[PreparedMarket]:
        """Resolve the immediately following market without making it active.

        This method is read-only and does not increment the active cycle. It may
        run while ``current`` is still trading because the result has no PTB and
        cannot reach the state manager or execution path.
        """
        if is_simulate():
            return self._synthetic_prepared(current)
        markets = await self._fetch_live_markets()
        if markets is None:
            return None
        candidate = self._select_next_btc_5m(markets, current)
        if candidate is None:
            return None
        return self._prepare_from_payload(
            candidate, expected_start=current.expiration_et)

    async def activate_prepared(self, prepared: PreparedMarket) -> Optional[Market]:
        """Revalidate a standby identity and establish its opening PTB.

        No stored standby payload is trusted at the signing boundary. Live
        activation re-fetches Gamma, verifies all immutable identity fields, and
        only then builds the active ``Market`` from the canonical payload.
        """
        next_cycle = self._cycle + 1
        if is_simulate():
            price = self.data.current_price() or 68000.0
            market = Market(
                market_id=prepared.market_id,
                event_id=prepared.event_id,
                price_to_beat=round(price, 2),
                expiration_et=prepared.expiration_et,
                settlement_et=prepared.settlement_et,
                cycle=next_cycle,
                up_token_id=prepared.up_token_id,
                down_token_id=prepared.down_token_id,
                fees_enabled=prepared.fees_enabled,
                taker_fee_rate=prepared.taker_fee_rate,
            )
            self._cycle = next_cycle
            log.info("[discovery] activated prepared synthetic market %s",
                     market.market_id)
            return market

        markets = await self._fetch_live_markets()
        if markets is None:
            return None
        payload = self._find_prepared_payload(markets, prepared)
        if payload is None:
            log.error("[discovery] prepared market %s disappeared or changed identity",
                      prepared.market_id)
            return None
        refreshed = self._prepare_from_payload(
            payload, expected_start=prepared.start_et)
        if refreshed is None or not self._same_prepared_identity(prepared, refreshed):
            log.error("[discovery] prepared market %s failed handoff identity check",
                      prepared.market_id)
            return None
        market = await self._build_from_payload(payload, cycle=next_cycle)
        if market is None:
            return None
        self._cycle = next_cycle
        log.info("[discovery] atomic standby handoff -> %s", market.market_id)
        return market

    # -- synthetic -----------------------------------------------------------
    def _synthetic_market(self) -> Market:
        price = self.data.current_price() or 68000.0
        secs = self.cfg.cycle.market_seconds
        start = now_et()
        m = Market(
            market_id=f"SIM-{start.strftime('%H%M%S')}-{self._cycle}",
            event_id=f"SIMEVT-{self._cycle}",
            price_to_beat=round(price, 2),
            expiration_et=start + timedelta(seconds=secs),
            settlement_et=start + timedelta(seconds=secs + self.cfg.cycle.resolution_grace),
            cycle=self._cycle,
            up_token_id="SIM-UP", down_token_id="SIM-DOWN",
        )
        log.info("[discovery] synthetic market %s | beat=%.2f | exp=%s",
                 m.market_id, m.price_to_beat, m.expiration_et.strftime("%H:%M:%S"))
        return m

    def _synthetic_prepared(self, current: Market) -> PreparedMarket:
        start = current.expiration_et
        end = start + timedelta(seconds=self.cfg.cycle.market_seconds)
        cycle = self._cycle + 1
        stamp = start.strftime("%H%M%S")
        return PreparedMarket(
            market_id=f"SIM-{stamp}-{cycle}",
            event_id=f"SIMEVT-{cycle}",
            start_et=start,
            expiration_et=end,
            settlement_et=end + timedelta(seconds=self.cfg.cycle.resolution_grace),
            up_token_id="SIM-UP",
            down_token_id="SIM-DOWN",
            # Fees are the hurdle a real strategy has to clear. A zero-fee
            # simulation flatters every result, so mirror the live setting.
            fees_enabled=True,
            taker_fee_rate=float(self.cfg.risk.taker_fee_rate),
        )

    # -- live ----------------------------------------------------------------
    async def _discover_live(self) -> Optional[Market]:
        """Query Gamma API for the active BTC 5-minute up/down market.

        Polymarket runs a recurring `btc-updown-5m-<ts>` series. These markets
        are short-dated and never surface in the default (unordered) page, so we
        sort by endDate ASCENDING — the soonest-ending open markets — and pick
        the currently-active 5-minute BTC window.
        """
        markets = await self._fetch_live_markets()
        if markets is None:
            return None

        candidate = self._select_btc_5m(markets)
        if not candidate:
            log.warning("[discovery] no active BTC 5-minute market found "
                        "(scanned %d markets)", len(markets))
            return None
        return await self._build_from_payload(candidate)

    async def _fetch_live_markets(self) -> Optional[list]:
        from config import UTC
        from http_client import aiohttp_session

        url = f"{self.cfg.feeds.polymarket_gamma_rest}/markets"
        # end_date_min is essential: Polymarket leaves many past markets flagged
        # active/not-closed, and ascending order would surface those stale
        # windows first, filling the page before any live one.
        now_iso = now_et().astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        params = {"active": "true", "closed": "false",
                  "order": "endDate", "ascending": "true", "limit": "100",
                  "end_date_min": now_iso}
        try:
            async with aiohttp_session() as session:
                async with session.get(url, params=params, timeout=10) as response:
                    self._sync_clock(response.headers.get("Date"))
                    markets = await response.json()
        except Exception as exc:  # noqa: BLE001
            log.error("[discovery] live query failed: %r", exc)
            return None
        if not isinstance(markets, list):
            log.error("[discovery] unexpected /markets payload: %s",
                      str(markets)[:200])
            return None
        return markets

    @staticmethod
    def _sync_clock(date_header: Optional[str]) -> None:
        """Anchor internal time after several corroborating HTTPS responses.

        One response can never move the internal clock. A large consistent
        offset is still applied to public-feed validation and market discovery,
        but marks the clock unsafe so live signing remains fail-closed until the
        host clock is corrected. Inconsistent samples apply no correction.
        """
        if not date_header:
            return
        try:
            from email.utils import parsedate_to_datetime
            from datetime import datetime, timedelta, timezone
            from config import get_config, set_clock_offset, set_clock_status
            server = parsedate_to_datetime(date_header)
            if server.tzinfo is None:
                server = server.replace(tzinfo=timezone.utc)
            server += timedelta(seconds=0.5)   # de-bias 1s Date truncation
            offset = (server - datetime.now(timezone.utc)).total_seconds()
            if not math.isfinite(offset):
                raise ValueError("non-finite Date offset")
            feed = get_config().feeds
            needed = max(3, min(9, int(feed.clock_sample_count)))
            _CLOCK_SAMPLES.append(offset)
            samples = list(_CLOCK_SAMPLES)[-needed:]
            if len(samples) < needed:
                set_clock_status(False, f"clock samples {len(samples)}/{needed}")
                return
            median = statistics.median(samples)
            spread = max(samples) - min(samples)
            cap = float(feed.clock_auto_correction_max_sec)
            if spread > float(feed.clock_sample_spread_sec):
                set_clock_offset(0.0)
                set_clock_status(False, f"clock samples disagree by {spread:.3f}s")
                log.error("[discovery] clock samples disagree by %.3fs; LIVE remains blocked",
                          spread)
            elif abs(median) <= cap:
                set_clock_offset(median)
                set_clock_status(True, f"{needed} HTTPS Date samples; spread {spread:.3f}s")
                if abs(median) >= 0.5:
                    log.warning("[discovery] corroborated local clock correction %.3fs",
                                median)
            else:
                # Keep public data aligned to corroborated server time while the
                # independent clock-status gate blocks every live signature.
                set_clock_offset(median)
                set_clock_status(
                    False, f"host clock differs by {median:.3f}s",
                    corroborated=True)
                log.error("[discovery] host clock differs by %.3fs (> %.3fs cap); "
                          "internal feed clock corrected but LIVE remains blocked",
                          median, cap)
        except Exception as exc:  # noqa: BLE001
            log.debug("[discovery] clock sync skipped: %r", exc)

    def _select_btc_5m(self, markets: list) -> Optional[dict]:
        """Pick the currently-OPEN BTC 5-minute up/down market.

        Identified by the canonical `btc-updown-5m-` slug. A window is eligible
        only when it has already opened (`now >= start − discovery_lead`) AND
        not yet closed (`now < end`). Picking the earliest *future-ending*
        window WITHOUT the open check let discovery grab a window many minutes
        away, after which the scheduler idled until 270s-remaining before its
        first signal — the "awaiting first signal … so late" symptom.
        """
        now = now_et()
        lead = timedelta(seconds=self.cfg.cycle.discovery_lead)
        win = timedelta(seconds=self.cfg.cycle.market_seconds)
        best, best_end = None, None
        seen_5m = 0
        latest_end = None       # newest endDate among the 5m series we did see
        skipped_future = 0      # 5m windows that exist but have not opened yet
        for m in markets:
            if not isinstance(m, dict):
                continue
            slug = str(m.get("slug") or "").lower()
            if not slug.startswith("btc-updown-5m-"):
                continue
            seen_5m += 1
            end_dt = self._to_et(m.get("endDate") or m.get("endDateIso")
                                 or m.get("end_date_iso"))
            if end_dt is not None and (latest_end is None or end_dt > latest_end):
                latest_end = end_dt
            if end_dt is None or end_dt <= now:
                continue  # already closed/expired
            start_dt = self._to_et(self._event_start(m)) or (end_dt - win)
            if now < start_dt - lead:
                skipped_future += 1
                continue  # window not open yet — don't lock onto a far-future one
            if best_end is None or end_dt < best_end:
                best, best_end = m, end_dt
        if best is None:
            # Diagnose: series absent (seen_5m==0 -> slug/limit), all already
            # ended (clock-skew symptom), or only not-yet-open windows present.
            tail = ""
            if seen_5m and latest_end is not None:
                tail = (f"; seen but not live (skipped_future={skipped_future}, "
                        f"newest end {latest_end.strftime('%H:%M:%S')} "
                        f"{(now - latest_end).total_seconds():+.0f}s vs now)")
            log.warning("[discovery] no OPEN btc-updown-5m — scanned=%d seen_5m=%d now=%s%s",
                        len(markets), seen_5m, now.strftime("%H:%M:%S"), tail)
        return best

    def _select_next_btc_5m(self, markets: list,
                            current: Market) -> Optional[dict]:
        """Select only the contiguous window immediately after ``current``."""
        expected = float(self.cfg.cycle.market_seconds)
        tolerance = PREPARED_MARKET_TIME_TOLERANCE_SECONDS
        best: Optional[dict] = None
        best_end: Optional[datetime] = None
        for payload in markets:
            if not isinstance(payload, dict):
                continue
            slug = str(payload.get("slug") or "").lower()
            if not slug.startswith("btc-updown-5m-"):
                continue
            end_dt = self._to_et(
                payload.get("endDate") or payload.get("endDateIso")
                or payload.get("end_date_iso"))
            if end_dt is None:
                continue
            delta = (end_dt - current.expiration_et).total_seconds()
            if abs(delta - expected) > tolerance:
                continue
            start_dt = (
                self._to_et(self._event_start(payload))
                or (end_dt - timedelta(seconds=self.cfg.cycle.market_seconds)))
            if abs((start_dt - current.expiration_et).total_seconds()) > tolerance:
                continue
            market_id = str(
                payload.get("conditionId") or payload.get("id")
                or payload.get("slug") or "")
            if not market_id or market_id == current.market_id:
                continue
            if best_end is None or end_dt < best_end:
                best, best_end = payload, end_dt
        return best

    def _prepare_from_payload(
            self, payload: dict,
            *, expected_start: datetime) -> Optional[PreparedMarket]:
        end_dt = self._to_et(
            payload.get("endDate") or payload.get("endDateIso")
            or payload.get("end_date_iso"))
        if end_dt is None:
            return None
        start_dt = (
            self._to_et(self._event_start(payload))
            or (end_dt - timedelta(seconds=self.cfg.cycle.market_seconds)))
        tolerance = PREPARED_MARKET_TIME_TOLERANCE_SECONDS
        if abs((start_dt - expected_start).total_seconds()) > tolerance:
            return None
        up_token, down_token = self._outcome_token_ids(payload)
        if not up_token or not down_token:
            return None
        market_id = str(
            payload.get("conditionId") or payload.get("id")
            or payload.get("slug") or "")
        event_id = str(payload.get("slug") or payload.get("questionID") or "")
        if not market_id or not event_id:
            return None
        fees_enabled, fee_rate = self._fee_terms(payload)
        return PreparedMarket(
            market_id=market_id,
            event_id=event_id,
            start_et=start_dt,
            expiration_et=end_dt,
            settlement_et=end_dt + timedelta(
                seconds=self.cfg.cycle.resolution_grace),
            up_token_id=up_token,
            down_token_id=down_token,
            fees_enabled=fees_enabled,
            taker_fee_rate=fee_rate,
        )

    @staticmethod
    def _find_prepared_payload(
            markets: list, prepared: PreparedMarket) -> Optional[dict]:
        for payload in markets:
            if not isinstance(payload, dict):
                continue
            market_id = str(
                payload.get("conditionId") or payload.get("id")
                or payload.get("slug") or "")
            event_id = str(payload.get("slug") or payload.get("questionID") or "")
            if market_id == prepared.market_id and event_id == prepared.event_id:
                return payload
        return None

    @staticmethod
    def _same_prepared_identity(left: PreparedMarket,
                                right: PreparedMarket) -> bool:
        return bool(
            left.market_id == right.market_id
            and left.event_id == right.event_id
            and left.up_token_id == right.up_token_id
            and left.down_token_id == right.down_token_id
            and abs((left.start_et - right.start_et).total_seconds()) <= 0.5
            and abs((left.expiration_et - right.expiration_et).total_seconds()) <= 0.5
            and left.fees_enabled == right.fees_enabled
            and abs(left.taker_fee_rate - right.taker_fee_rate) <= 1e-12)

    async def _build_from_payload(
            self, m: dict, *, cycle: Optional[int] = None) -> Optional[Market]:
        end_dt = self._to_et(m.get("endDate") or m.get("endDateIso")
                             or m.get("end_date_iso"))
        if end_dt is None:
            log.error("[discovery] SKIP %s — unparseable endDate", m.get("slug"))
            return None
        up_t, down_t = self._outcome_token_ids(m)
        if not up_t or not down_t:
            log.error("[discovery] SKIP %s — missing or ambiguous UP/DOWN CLOB "
                      "token mapping", m.get("slug"))
            return None

        # Price-to-beat: a strike if the market has one, else (for up/down
        # markets, which carry no strike) the BTC price at the window OPEN —
        # the reference these markets resolve against. Never fabricated: if
        # neither can be established we SKIP rather than corrupt predictions.
        start_iso = self._event_start(m)
        end_iso = m.get("endDate") or m.get("endDateIso") or m.get("end_date_iso")

        # BTC 5m up/down markets resolve against Polymarket's Chainlink feed.
        # Never replace that line with a cross-venue Binance/Coinbase candle:
        # after a mid-window restart, the site endpoint can rate-limit and an
        # exchange fallback can be tens/hundreds of dollars away from the actual
        # PTB shown on Polymarket.
        uses_chainlink = self._uses_chainlink(m)
        beat = None
        if uses_chainlink:
            beat = await self._polymarket_window_open_price(start_iso, end_iso)
            if beat is None:
                beat = self._chainlink_window_open_price(start_iso)
        if beat is None:
            beat = self._extract_price_to_beat(m)
        if beat is None and not uses_chainlink:
            beat = await self._window_open_price(start_iso)
        try:
            beat = float(beat) if beat is not None else None
        except (TypeError, ValueError):
            beat = None
        if (beat is None or not math.isfinite(beat)
                or not 1_000.0 <= beat <= 10_000_000.0):
            log.error("[discovery] SKIP %s — could not establish price-to-beat",
                      m.get("slug") or m.get("conditionId"))
            return None
        market_id = str(m.get("conditionId") or m.get("id") or m.get("slug") or "")
        if not market_id:
            log.error("[discovery] SKIP payload — missing market id")
            return None
        fees_enabled, fee_rate = self._fee_terms(m)
        market = Market(
            market_id=market_id,
            event_id=str(m.get("slug") or m.get("questionID") or ""),
            price_to_beat=round(beat, 2),
            expiration_et=end_dt,
            settlement_et=end_dt + timedelta(seconds=self.cfg.cycle.resolution_grace),
            cycle=self._cycle if cycle is None else int(cycle),
            up_token_id=up_t, down_token_id=down_t,
            fees_enabled=fees_enabled, taker_fee_rate=fee_rate,
        )
        log.info("[discovery] live market %s | beat=%.2f | exp=%s",
                 market.market_id, market.price_to_beat, end_dt.strftime("%H:%M:%S"))
        return market

    @staticmethod
    def _outcome_token_ids(payload: dict) -> tuple[str, str]:
        """Return explicit ``(UP, DOWN)`` token ids without trusting array order.

        Gamma aligns ``clobTokenIds`` with ``outcomes``.  Treating index zero as
        UP can buy the opposite contract if the API returns Down/Up or No/Yes.
        Some payloads instead expose token objects, so both official shapes are
        supported.  Ambiguous labels fail closed; a live order must never guess.
        """
        import json

        def decoded(value):
            if isinstance(value, str):
                try:
                    return json.loads(value)
                except (TypeError, ValueError):
                    return []
            return value

        def side_for(label) -> Optional[str]:
            name = str(label or "").strip().lower()
            if name in {"up", "yes", "above", "higher"}:
                return "UP"
            if name in {"down", "no", "below", "lower"}:
                return "DOWN"
            return None

        mapped: dict[str, str] = {}
        conflicts: set[str] = set()

        def assign(side: str, token_id) -> None:
            token = str(token_id)
            existing = mapped.get(side)
            if existing and existing != token:
                conflicts.add(side)
                return
            mapped[side] = token
        raw_tokens = decoded(payload.get("tokens") or [])
        if isinstance(raw_tokens, (list, tuple)):
            for item in raw_tokens:
                if not isinstance(item, dict):
                    continue
                side = side_for(item.get("outcome") or item.get("name")
                                or item.get("label"))
                token_id = (item.get("token_id") or item.get("tokenId")
                            or item.get("asset_id") or item.get("assetId")
                            or item.get("id"))
                if side and token_id not in (None, ""):
                    assign(side, token_id)

        token_ids = decoded(payload.get("clobTokenIds") or [])
        outcomes = decoded(payload.get("outcomes") or [])
        if (isinstance(token_ids, (list, tuple))
                and isinstance(outcomes, (list, tuple))
                and len(token_ids) == len(outcomes)):
            for token_id, label in zip(token_ids, outcomes):
                side = side_for(label)
                if side and token_id not in (None, ""):
                    assign(side, token_id)

        up, down = mapped.get("UP", ""), mapped.get("DOWN", "")
        if conflicts or not up or not down or up == down:
            return "", ""
        return up, down

    def _fee_terms(self, payload: dict) -> tuple[bool, float]:
        """Extract market-specific fee metadata, conservatively.

        Gamma has exposed both camelCase fields and a nested feeSchedule over
        time.  If metadata is missing, the configured crypto-market assumption
        is used; an explicit ``feesEnabled=false`` always wins.
        """
        import json
        enabled_raw = payload.get("feesEnabled", payload.get("fees_enabled"))
        if isinstance(enabled_raw, str):
            enabled_raw = enabled_raw.strip().lower() in ("1", "true", "yes")
        enabled = (self.cfg.risk.assume_fees_enabled
                   if enabled_raw is None else bool(enabled_raw))
        schedule = payload.get("feeSchedule") or payload.get("fee_schedule") or {}
        if isinstance(schedule, str):
            try:
                schedule = json.loads(schedule)
            except (TypeError, ValueError):
                schedule = {}
        candidates = [
            (schedule.get("rate") if isinstance(schedule, dict) else None),
            payload.get("takerFeeRate"), payload.get("taker_fee_rate"),
            payload.get("takerBaseFee"), payload.get("taker_base_fee"),
        ]
        rate = None
        for value in candidates:
            if value not in (None, ""):
                try:
                    rate = float(value)
                    break
                except (TypeError, ValueError):
                    pass
        if rate is None:
            rate = self.cfg.risk.taker_fee_rate
        # A bps-shaped field may arrive as 700 rather than 0.07.
        if rate > 1.0:
            rate /= 10_000.0
        if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
            fallback = float(self.cfg.risk.taker_fee_rate)
            rate = fallback if math.isfinite(fallback) and 0.0 <= fallback <= 1.0 else 0.0
        return enabled, (rate if enabled else 0.0)

    async def _polymarket_window_open_price(self, start_iso: Optional[str],
                                            end_iso: Optional[str]) -> Optional[float]:
        """Window-open BTC/USD from Polymarket's Chainlink-backed UI endpoint."""
        if not start_iso:
            return None
        try:
            from http_client import aiohttp_session
            url = f"{self.cfg.feeds.polymarket_site_rest}/api/crypto/crypto-price"
            params = {"symbol": "BTC", "eventStartTime": start_iso,
                      "variant": "fiveminute"}
            if end_iso:
                params["endDate"] = end_iso
            async with aiohttp_session() as s:
                async with s.get(url, params=params, timeout=10) as r:
                    if r.status >= 400:
                        body = await r.text()
                        raise ConnectionError(f"HTTP {r.status}: {body[:200]}")
                    payload = await r.json()
            return self._open_price_from_crypto_payload(payload)
        except Exception as exc:  # noqa: BLE001
            log.warning("[discovery] Polymarket Chainlink PTB fetch failed: %r", exc)
            return None

    @staticmethod
    def _open_price_from_crypto_payload(payload: dict) -> Optional[float]:
        if not isinstance(payload, dict):
            return None
        val = payload.get("openPrice")
        if val in (None, ""):
            return None
        try:
            price = float(val)
        except (TypeError, ValueError):
            return None
        return price if math.isfinite(price) and price > 0.0 else None

    def _chainlink_window_open_price(self, start_iso: Optional[str]) -> Optional[float]:
        """Canonical fallback for BTC 5m PTB when Polymarket's site endpoint
        is temporarily unavailable.

        Source priority:
          1. local Chainlink tick buffer, but only if it reaches back to open;
          2. the prior BTC 5m market's verified Polymarket crypto close, which is
             the next window's price-to-beat in the rolling market series.
        """
        if not start_iso:
            return None
        from datetime import datetime
        try:
            dt = datetime.fromisoformat(str(start_iso).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None

        own = self.data.chainlink_price_as_of(dt.timestamp())
        if own is not None:
            return own
        return self._previous_btc_5m_close_from_db(dt)

    @staticmethod
    def _previous_btc_5m_close_from_db(start_dt) -> Optional[float]:
        """Read a verified previous BTC 5m oracle close from persistence.

        Polymarket's 5-minute BTC windows roll every 300 seconds even when the
        local test harness compresses cycle timings, so the slug math is fixed.
        Local expiry prices and legacy rows have no trustworthy oracle provenance
        and deliberately fail closed here.
        """
        try:
            from database import get_db
            prev_slug = f"btc-updown-5m-{int(start_dt.timestamp()) - 300}"
            rows = get_db().query(
                "SELECT final_price FROM markets "
                "WHERE event_id = ? AND phase = 'SETTLED' "
                "AND settle_source = 'OFFICIAL' "
                "AND final_price_source = 'POLYMARKET_CRYPTO_CLOSE' "
                "AND final_price IS NOT NULL "
                "ORDER BY settled_et DESC, expiry_et DESC LIMIT 1",
                (prev_slug,),
            )
            if not rows:
                return None
            val = rows[0]["final_price"]
            price = float(val) if val not in (None, "") else None
            return (price if price is not None and math.isfinite(price)
                    and price > 0.0 else None)
        except Exception as exc:  # noqa: BLE001
            log.debug("[discovery] previous BTC 5m close unavailable: %r", exc)
            return None

    @staticmethod
    def _event_start(m: dict) -> Optional[str]:
        if m.get("eventStartTime"):
            return m.get("eventStartTime")
        events = m.get("events")
        if isinstance(events, list) and events:
            first = events[0] if isinstance(events[0], dict) else {}
            if first.get("startTime"):
                return first.get("startTime")
        return m.get("startDate")

    @staticmethod
    def _uses_chainlink(m: dict) -> bool:
        text = " ".join(str(m.get(k) or "") for k in
                        ("resolutionSource", "description", "slug")).lower()
        return "chainlink" in text or "btc-updown-5m-" in text

    async def _window_open_price(self, start_iso: Optional[str]) -> Optional[float]:
        """BTC price at the market's window open (eventStartTime).

        Fallback for markets without a Polymarket/Chainlink open-price endpoint.
        BTC 5m Chainlink markets deliberately do NOT use this path.

        The open price IS the price-to-beat. Source priority:
          1. the bot's OWN live feed at the open  (from the tick buffer: exactly
             the price the bot saw, so PTB is self-consistent with Current BTC)
          2. Binance 1m kline OPEN at that minute (region-matched spot fallback,
             used when the bot started after the window opened)
          3. current live price                   (last resort)
        """
        if not start_iso:
            return self.data.current_price()
        from datetime import datetime
        try:
            dt = datetime.fromisoformat(str(start_iso).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None

        # 1) The bot's own observed price at the window open.
        own = self.data.price_as_of(dt.timestamp())
        if own is not None:
            return own

        # 2) Binance 1m kline open at the window start — from the SAME region/host
        #    as the live current-price feed so DIST carries no cross-exchange basis.
        try:
            from http_client import aiohttp_session
            ts_ms = int(dt.timestamp() * 1000)
            url = f"{self.cfg.feeds.binance_rest}/api/v3/klines"
            params = {"symbol": "BTCUSDT", "interval": "1m",
                      "startTime": ts_ms, "limit": 1}
            async with aiohttp_session() as s:
                async with s.get(url, params=params, timeout=10) as r:
                    klines = await r.json()
            if klines:
                price = float(klines[0][1])   # kline OPEN
                if math.isfinite(price) and price > 0.0:
                    return price
        except Exception as exc:  # noqa: BLE001
            log.warning("[discovery] window-open price fetch failed: %r", exc)
        return self.data.current_price()

    @staticmethod
    def _to_et(raw) -> Optional[datetime]:
        """Parse an ISO timestamp (with optional trailing Z) to ET, or None."""
        if not raw:
            return None
        from config import to_et
        try:
            return to_et(datetime.fromisoformat(str(raw).replace("Z", "+00:00")))
        except (TypeError, ValueError):
            return None

    def _extract_price_to_beat(self, m: dict) -> Optional[float]:
        """Extract the strike from known fields or the question text.

        Returns None if no reliable strike can be found — the caller then SKIPS
        the market rather than fabricating a value (previously fell back to the
        current BTC price, which silently corrupted predictions/settlement).
        """
        import re
        for key in ("strikePrice", "strike", "priceToBeat", "targetPrice"):
            val = m.get(key)
            if val not in (None, "", 0):
                try:
                    num = float(val)
                except (TypeError, ValueError):
                    pass
                else:
                    if math.isfinite(num) and 1_000 <= num <= 10_000_000:
                        return num
        # parse from question text e.g. "... above $68,000 ..." or "... 68000 ..."
        q = str(m.get("question") or m.get("title") or "")
        cand = None
        dollar = re.search(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)", q)
        if dollar:
            cand = dollar.group(1).replace(",", "")
        else:
            plain = re.search(r"\b([0-9]{4,7})\b", q)   # bare integer strike
            if plain:
                cand = plain.group(1)
        if cand:
            try:
                num = float(cand)
                if 1000 <= num <= 10_000_000:           # sanity band for a BTC strike
                    return num
            except (TypeError, ValueError):
                pass
        return None


if __name__ == "__main__":
    import asyncio
    os.environ["QPX_SIMULATE"] = "1"

    async def _demo() -> None:
        data = MarketData()
        data.add_trade(68123.45, 0.1, "buy")
        disc = MarketDiscoveryDepartment(data)
        m = await disc.discover()
        print("discovered:", m)
        print("seconds remaining:", round(m.seconds_remaining()))

    asyncio.run(_demo())
