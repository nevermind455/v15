"""
arbitrage_department.py — Terminal vs Polymarket discrepancy detector for
QUANTUM PRIME X.

For each live BTC 5-minute market it compares the TERMINAL view (what this
engine believes — strike/current BTC anchored to Polymarket's Chainlink-backed
price endpoint when available, time-left from `expiration_et`)
against the POLYMARKET view (the market's canonical definition fetched from the
Gamma API + the live CLOB book), and reports:

    * strike (price-to-beat) match           — flag on ANY difference
    * resolution timestamp match              — flag if > 1s apart
    * time-remaining match                    — flag if > 5s apart
    * resolution source / settlement rules    — flag if they don't agree
    * potential edge + recommended action     — model P(up) vs PM YES/NO price

It then classifies a mismatch as DATA LAG, DIFFERENT MARKET DEFINITION, or
GENUINE MISPRICING, and prints the exact decision block.

IMPORTANT — settlement-source caveat: Polymarket's 5-min BTC markets resolve on
THEIR designated price source at the window boundary. If any fallback source
differs from that source, a "strike mismatch" may be correct data, not an error
— which is why the source/rules check is first-class here and a source
disagreement downgrades any apparent edge to ABSTAIN.

This module performs live HTTP/WS reads and must run on a host with network
egress to gamma-api.polymarket.com / clob.polymarket.com / Binance. In the
offline sandbox those domains are blocked; run `python arbitrage_department.py`
to see the output format exercised on constructed scenarios.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from config import UTC, get_config, to_et
from data_department import MarketData
from logger import get_logger
from state_manager import Market

log = get_logger("system")

# Flagging thresholds (per spec)
STRIKE_TOL = 0.0           # any strike difference is flagged
RESOLUTION_TOL_S = 1.0     # resolution timestamps must agree within 1s
TIME_LEFT_TOL_S = 5.0      # time-remaining must agree within 5s
# Edge gate: how far the model probability must sit from the PM price to call it
# a genuine opportunity rather than noise.
EDGE_MIN = 0.03


@dataclass
class SideView:
    """One venue's understanding of the market."""
    strike: Optional[float]          # price-to-beat
    resolution_utc: Optional[datetime]
    time_left_s: Optional[float]
    yes_price: Optional[float]       # P(UP) the market implies, 0..1
    no_price: Optional[float]
    resolution_source: str           # e.g. "binance" | "polymarket-index" | "unknown"
    current_btc: Optional[float] = None


@dataclass
class ArbReport:
    market_id: str
    terminal: SideView
    polymarket: SideView
    strike_match: bool
    time_match: bool
    resolution_match: bool
    source_match: bool
    classification: str              # DATA LAG | DIFFERENT MARKET DEFINITION |
                                     # GENUINE MISPRICING | ALIGNED
    edge: float                      # signed best edge found (model - price)
    edge_side: str                   # YES | NO | —
    action: str
    confidence: float
    reason: str

    def render(self) -> str:
        t, p = self.terminal, self.polymarket
        def _f(x, fmt="{:,.2f}"):
            return fmt.format(x) if isinstance(x, (int, float)) else "—"
        def _ts(dt):
            return to_et(dt).strftime("%H:%M:%S ET") if dt else "—"
        def _tl(s):
            if s is None:
                return "—"
            m, sec = divmod(int(max(s, 0)), 60)
            return f"{m:02d}:{sec:02d}"
        return "\n".join([
            f"Market:               {self.market_id}",
            f"Terminal Strike:      {_f(t.strike)}",
            f"Polymarket Strike:    {_f(p.strike)}",
            f"Terminal Time Left:   {_tl(t.time_left_s)}",
            f"Polymarket Time Left: {_tl(p.time_left_s)}",
            f"Terminal Resolve:     {_ts(t.resolution_utc)}   (src: {t.resolution_source})",
            f"Polymarket Resolve:   {_ts(p.resolution_utc)}   (src: {p.resolution_source})",
            f"PM YES / NO:          {_f(p.yes_price, '{:.3f}')} / {_f(p.no_price, '{:.3f}')}",
            f"Strike Match (Yes/No):{'  Yes' if self.strike_match else '  No'}",
            f"Time Match (Yes/No):  {'  Yes' if self.time_match else '  No'}",
            f"Potential Edge:       {self.edge:+.3f} on {self.edge_side}",
            f"Recommended Action:   {self.action}",
            f"Confidence:           {self.confidence:.0%}",
            f"Reason:               {self.reason}",
        ])


class ArbitrageDetector:
    def __init__(self, data: MarketData) -> None:
        self.cfg = get_config()
        self.data = data

    # ------------------------------------------------------------------ public
    async def check(self, market: Market, model_p_up: Optional[float] = None) -> ArbReport:
        """Compare the engine's view of `market` against Polymarket's, using the
        model's P(up) (if supplied) to quantify any edge."""
        terminal = self._terminal_view(market)
        polymarket = await self._polymarket_view(market)
        return self._compare(market.market_id, terminal, polymarket, model_p_up)

    # --------------------------------------------------------------- terminal
    def _terminal_view(self, market: Market) -> SideView:
        cur = self.data.current_price()
        res_utc = market.expiration_et.astimezone(UTC)
        # The engine's own implied P(up) is carried in the live PM mid it tracks;
        # for the terminal SIDE we record the BTC-derived current price only.
        return SideView(
            strike=market.price_to_beat,
            resolution_utc=res_utc,
            time_left_s=market.seconds_remaining(),
            yes_price=self.data.pm_up_price,
            no_price=self.data.pm_down_price,
            resolution_source="chainlink" if market.event_id.startswith("btc-updown-5m-")
            else "exchange-fallback",
            current_btc=cur,
        )

    # ------------------------------------------------------------- polymarket
    async def _polymarket_view(self, market: Market) -> SideView:
        payload = await self._fetch_gamma(market.market_id, market.event_id)
        if payload is None:
            return SideView(None, None, None, None, None, "unknown")
        strike = self._extract_strike(payload)
        if strike is None:
            strike = await self._fetch_crypto_open(payload)
        res_utc = self._extract_resolution(payload)
        yes, no = self._extract_yes_no(payload)
        # live book mid overrides stale metadata prices when available
        if self.data.pm_up_price is not None:
            yes = self.data.pm_up_price
            no = self.data.pm_down_price
        time_left = (res_utc - datetime.now(timezone.utc)).total_seconds() if res_utc else None
        return SideView(
            strike=strike, resolution_utc=res_utc, time_left_s=time_left,
            yes_price=yes, no_price=no,
            resolution_source=self._extract_source(payload),
        )

    async def _fetch_gamma(self, market_id: str, event_id: str = "") -> Optional[dict]:
        try:
            from http_client import aiohttp_session
            base = f"{self.cfg.feeds.polymarket_gamma_rest}/markets"
            lookups = []
            if market_id:
                lookups.append({"condition_ids": market_id})
            if event_id:
                lookups.append({"slug": event_id})
            async with aiohttp_session() as s:
                for params in lookups:
                    async with s.get(base, params=params, timeout=10) as r:
                        payload = await r.json()
                    market = payload[0] if isinstance(payload, list) and payload \
                        else (payload if isinstance(payload, dict) else None)
                    if market:
                        return market
        except Exception as exc:  # noqa: BLE001
            log.warning("[arb] gamma fetch failed for %s: %r", market_id, exc)
            return None
        return None

    async def _fetch_crypto_open(self, payload: dict) -> Optional[float]:
        start = payload.get("eventStartTime")
        events = payload.get("events")
        if not start and isinstance(events, list) and events:
            first = events[0] if isinstance(events[0], dict) else {}
            start = first.get("startTime")
        end = payload.get("endDate") or payload.get("endDateIso")
        if not start:
            return None
        try:
            from http_client import aiohttp_session
            url = f"{self.cfg.feeds.polymarket_site_rest}/api/crypto/crypto-price"
            params = {"symbol": "BTC", "eventStartTime": start,
                      "variant": "fiveminute"}
            if end:
                params["endDate"] = end
            async with aiohttp_session() as s:
                async with s.get(url, params=params, timeout=10) as r:
                    data = await r.json()
                    if r.status >= 400:
                        raise ConnectionError(str(data)[:200])
            val = data.get("openPrice") if isinstance(data, dict) else None
            return float(val) if val not in (None, "") else None
        except Exception as exc:  # noqa: BLE001
            log.warning("[arb] crypto open fetch failed: %r", exc)
            return None

    # ---- payload extraction (schema-tolerant, never guesses a number) -------
    @staticmethod
    def _maybe_json(v):
        if isinstance(v, str):
            try:
                return json.loads(v)
            except ValueError:
                return None
        return v

    def _extract_strike(self, p: dict) -> Optional[float]:
        # Polymarket records the window-open price; try explicit fields first,
        # then a price embedded in the question/description text. If none is
        # present we return None and flag it rather than fabricating a strike.
        for key in ("startPrice", "strikePrice", "openPrice", "referencePrice"):
            v = p.get(key)
            if v not in (None, ""):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
        text = f"{p.get('question', '')} {p.get('description', '')}"
        m = re.search(r"\$?\s*([0-9]{4,6}(?:\.[0-9]+)?)", text.replace(",", ""))
        return float(m.group(1)) if m else None

    def _extract_resolution(self, p: dict) -> Optional[datetime]:
        for key in ("endDate", "end_date_iso", "endDateIso", "resolutionTime"):
            v = p.get(key)
            if v:
                try:
                    dt = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
                    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
                except ValueError:
                    continue
        return None

    def _extract_yes_no(self, p: dict):
        outcomes = self._maybe_json(p.get("outcomes"))
        prices = self._maybe_json(p.get("outcomePrices"))
        if outcomes and prices and len(outcomes) == len(prices):
            yes = no = None
            for name, pr in zip(outcomes, prices):
                n = str(name).strip().lower()
                try:
                    val = float(pr)
                except (TypeError, ValueError):
                    continue
                if n in ("up", "yes", "above"):
                    yes = val
                elif n in ("down", "no", "below"):
                    no = val
            return yes, no
        return None, None

    @staticmethod
    def _extract_source(p: dict) -> str:
        text = f"{p.get('description', '')} {p.get('resolutionSource', '')}".lower()
        if "binance" in text:
            return "binance"
        if "coinbase" in text:
            return "coinbase"
        if "chainlink" in text:
            return "chainlink"
        if "pyth" in text:
            return "pyth"
        return p.get("resolutionSource") or "polymarket-index"

    # ------------------------------------------------------------- comparison
    def _compare(self, market_id: str, t: SideView, p: SideView,
                 model_p_up: Optional[float]) -> ArbReport:
        # match tests
        strike_match = (t.strike is not None and p.strike is not None
                        and abs(t.strike - p.strike) <= STRIKE_TOL)
        if p.strike is None:
            strike_match = False
        res_match = (t.resolution_utc is not None and p.resolution_utc is not None
                     and abs((t.resolution_utc - p.resolution_utc).total_seconds())
                     <= RESOLUTION_TOL_S)
        time_match = (t.time_left_s is not None and p.time_left_s is not None
                      and abs(t.time_left_s - p.time_left_s) <= TIME_LEFT_TOL_S)
        source_match = (t.resolution_source == p.resolution_source)

        # edge: model P(up) vs PM YES; P(down) vs PM NO. Use the model's prob if
        # given, else fall back to the terminal's own implied YES (no edge then).
        p_up = model_p_up if model_p_up is not None else (t.yes_price or 0.5)
        yes = p.yes_price if p.yes_price is not None else (t.yes_price or 0.5)
        no = p.no_price if p.no_price is not None else (1 - yes)
        edge_yes = p_up - yes
        edge_no = (1 - p_up) - no
        if abs(edge_yes) >= abs(edge_no):
            edge, edge_side = edge_yes, "YES"
        else:
            edge, edge_side = edge_no, "NO"

        classification, action, confidence, reason = self._classify(
            t, p, strike_match, res_match, time_match, source_match, edge, edge_side)

        return ArbReport(
            market_id=market_id, terminal=t, polymarket=p,
            strike_match=strike_match, time_match=time_match,
            resolution_match=res_match, source_match=source_match,
            classification=classification, edge=edge, edge_side=edge_side,
            action=action, confidence=confidence, reason=reason)

    def _classify(self, t, p, strike_match, res_match, time_match, source_match,
                  edge, edge_side):
        # 1) Can't even see the other side -> abstain.
        if p.strike is None and p.resolution_utc is None:
            return ("DIFFERENT MARKET DEFINITION", "ABSTAIN — no PM match", 0.0,
                    "Polymarket payload missing strike & resolution; market not "
                    "matched or Gamma schema changed — verify field mapping")

        # 2) Resolution clock disagrees materially -> wrong/!=market, not tradeable.
        if not res_match and t.resolution_utc and p.resolution_utc:
            dt = abs((t.resolution_utc - p.resolution_utc).total_seconds())
            if dt > 60:
                return ("DIFFERENT MARKET DEFINITION",
                        "ABSTAIN — matched the wrong market", 0.10,
                        f"resolution timestamps differ by {dt:.0f}s (> 1s tol): the "
                        "Terminal and Polymarket rows are not the same 5-min window")
            return ("DATA LAG", "WAIT — re-sync clocks", 0.30,
                    f"resolution differs by {dt:.1f}s (> 1s tol) but < 1 min — likely "
                    "clock skew / discovery lag; re-anchor server time before trading")

        # 3) Settlement SOURCE disagrees -> any strike/price gap may be legitimate.
        if not source_match:
            return ("DIFFERENT MARKET DEFINITION",
                    "ABSTAIN — settlement source mismatch", 0.15,
                    f"Terminal resolves on '{t.resolution_source}', Polymarket on "
                    f"'{p.resolution_source}'; a strike/price gap here is NOT arb — "
                    "the two venues can legitimately settle differently")

        # 4) Strike disagrees while clock & source agree -> classify by size.
        if not strike_match and t.strike is not None and p.strike is not None:
            d = abs(t.strike - p.strike)
            rel = d / p.strike if p.strike else 0
            if rel > 0.001:   # >0.1% apart on the open price is too much to be lag
                return ("DIFFERENT MARKET DEFINITION",
                        "ABSTAIN — strike anchors differ", 0.20,
                        f"strike differs by ${d:,.2f} ({rel:.2%}); the venues anchored "
                        "the window-open price differently — not a price inefficiency")
            return ("DATA LAG", "WAIT — strike will converge", 0.35,
                    f"strike differs by ${d:,.2f} ({rel:.3%}) with matching clock/"
                    "source — a tick-timing artifact; re-read at next book update")

        # 5) Everything lines up -> the price gap (if any) is a real edge.
        if time_match and abs(edge) >= EDGE_MIN:
            conf = min(0.95, 0.5 + abs(edge) * 3)
            verb = "BUY" if edge > 0 else "FADE"
            return ("GENUINE MISPRICING", f"{verb} {edge_side} ({edge:+.3f})", conf,
                    f"strike/clock/source all agree; model prob diverges from the PM "
                    f"{edge_side} price by {edge:+.3f} — tradeable before expiry")
        if not time_match:
            return ("DATA LAG", "WAIT — time-left out of sync", 0.30,
                    "strike & resolution agree but time-remaining is > 5s apart; "
                    "countdown drift — re-sync before sizing")
        return ("ALIGNED", "NO TRADE — markets agree", 0.60,
                "strike, clock, source and price all within tolerance; no edge")


# ----------------------------------------------------------------------------
# Demonstration (offline): exercises the output format on constructed cases,
# since live Polymarket/Binance endpoints are unreachable from the sandbox.
# ----------------------------------------------------------------------------
def _demo() -> None:
    from datetime import timedelta

    def mk_report(detector, market, t, p, model_p_up):
        return detector._compare(market, t, p, model_p_up)

    det = ArbitrageDetector(MarketData())
    res = datetime.now(timezone.utc) + timedelta(seconds=182)

    print("=" * 64)
    print("CASE A — clean match, model edge vs PM price (GENUINE MISPRICING)")
    print("=" * 64)
    t = SideView(67352.72, res, 182, 0.55, 0.45, "binance", 67380.79)
    p = SideView(67352.72, res, 180, 0.47, 0.53, "binance")
    print(mk_report(det, "0xBTC-5M-A", t, p, model_p_up=0.61).render())

    print("\n" + "=" * 64)
    print("CASE B — resolution clock 9 min off (WRONG MARKET MATCHED)")
    print("=" * 64)
    t = SideView(67352.72, res, 182, 0.55, 0.45, "binance", 67380.79)
    p = SideView(67410.10, res + timedelta(seconds=540), 720, 0.50, 0.50, "binance")
    print(mk_report(det, "0xBTC-5M-B", t, p, model_p_up=0.61).render())

    print("\n" + "=" * 64)
    print("CASE C — strikes differ, same clock & source (DATA LAG vs DEFINITION)")
    print("=" * 64)
    t = SideView(67352.72, res, 182, 0.55, 0.45, "binance", 67380.79)
    p = SideView(67358.40, res, 181, 0.52, 0.48, "binance")
    print(mk_report(det, "0xBTC-5M-C", t, p, model_p_up=0.58).render())

    print("\n" + "=" * 64)
    print("CASE D — settlement source mismatch (NOT ARBITRAGE)")
    print("=" * 64)
    t = SideView(67352.72, res, 182, 0.55, 0.45, "binance", 67380.79)
    p = SideView(67349.10, res, 181, 0.40, 0.60, "chainlink")
    print(mk_report(det, "0xBTC-5M-D", t, p, model_p_up=0.61).render())


if __name__ == "__main__":
    _demo()
