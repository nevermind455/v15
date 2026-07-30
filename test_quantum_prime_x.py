"""
test_quantum_prime_x.py — dependency-free test suite for QUANTUM PRIME X.

Run:  python test_quantum_prime_x.py
Covers every acceptance criterion plus regression tests for each audit fix.
Uses plain asserts + a tiny runner; no pytest required. Sim/compressed-cycle
env is set BEFORE imports so config picks it up.
"""
import os
import tempfile
from functools import wraps
os.environ["QPX_LOG_DIR"] = os.path.join(
    tempfile.gettempdir(), f"qpx_test_logs_{os.getpid()}")
os.environ["QPX_DB_PATH"] = os.path.join(
    tempfile.gettempdir(), f"qpx_test_{os.getpid()}.db")
# must precede project imports (config is read once at first get_config())
os.environ["BOT_MODE"] = "DRY_RUN"
os.environ["QPX_ALLOW_LIVE"] = "0"
os.environ["MIN_EDGE"] = "0.02"
os.environ["MIN_CONFIDENCE"] = "0.55"
os.environ["QPX_CONF_FLOOR"] = "0.50"
os.environ["QPX_EDGE_OPEN"] = "0.06"
for _k, _v in {"QPX_SIMULATE": "1", "QPX_MARKET_SECONDS": "4", "QPX_TRADE_OPEN": "3",
               "QPX_TRADE_CLOSE": "1", "QPX_LOCK": "1", "QPX_GRACE": "1",
               "QPX_SETTLE_LAG": "2", "QPX_SETTLE_POLL": "1", "QPX_TRADE_POLL": "1",
               "QPX_SCALEIN": "0", "QPX_REQUIRE_PREPARED_MARKET": "0",
               "QPX_STARTUP_WARMUP_SEC": "0", "QPX_NEXT_PREP_LEAD_SEC": "4",
               "QPX_NEXT_PREP_POLL_SEC": "0.25"}.items():
    os.environ.setdefault(_k, _v)

import asyncio
import json
import math
import time
from datetime import datetime, timedelta, timezone

from config import now_et, get_config

PASS, FAIL = [], []


def temporary_database_path() -> str:
    """Reserve a unique test database path without the insecure mktemp race."""
    handle = tempfile.NamedTemporaryFile(prefix="qpx-test-", suffix=".db",
                                         delete=False)
    path = handle.name
    handle.close()
    return path


def sync_async_test(func):
    @wraps(func)
    def wrapper():
        return asyncio.run(func())
    return wrapper


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {name}" + (f"  — {detail}" if detail else ""))
    if not cond:
        raise AssertionError(f"{name}: {detail}" if detail else name)


# ---------------------------------------------------------------- unit: safety
def test_safety_locks():
    from safety import guard_real_order, RealOrderBlocked, live_allowed
    from execution_department import ExecutionDepartment
    from data_department import MarketData
    from state_manager import Market
    raised = False
    try:
        guard_real_order("post_order")
    except RealOrderBlocked:
        raised = True
    check("safety: real-order BLOCKED by default", raised and not live_allowed())
    os.environ["QPX_ALLOW_LIVE"] = "1"
    allowed_ok = True
    try:
        guard_real_order("post_order")
    except RealOrderBlocked:
        allowed_ok = False
    os.environ["QPX_ALLOW_LIVE"] = "0"
    check("safety: real-order allowed ONLY with QPX_ALLOW_LIVE=1", allowed_ok)
    ed = ExecutionDepartment(MarketData())
    m = Market("M", "e", 68000, now_et() + timedelta(seconds=60),
               now_et() + timedelta(seconds=65), 1)
    ref = asyncio.run(ed._place(m, "UP", 0.5, 10.0, 20.0))
    check("safety: DRY_RUN uses SIMULATED execution (no live path)",
          bool(ref) and ref.startswith("dry-"), ref)


# ---------------------------------------------------------------- unit: quant
def test_quant():
    from data_department import MarketData
    from quant_department import QuantDepartment
    from state_manager import Market
    import random
    mk = lambda ptb: Market("X", "e", ptb, now_et() + timedelta(seconds=120),
                            now_et() + timedelta(seconds=125), 1)
    p = QuantDepartment(MarketData()).predict(mk(68000))
    check("quant: empty-data finite & UP+DOWN==1",
          math.isfinite(p.p_up) and abs(p.p_up + p.p_down - 1) < 1e-9)
    md = MarketData()
    for _ in range(40):
        md.add_trade(68000.0, 0.1, "buy")
    q = QuantDepartment(md)
    check("quant: PTB=0 no division-by-zero", math.isfinite(q.predict(mk(0.0)).p_up))
    pz = q.predict(mk(68000))
    check("quant: zero-vol numerically stable",
          math.isfinite(pz.p_up) and 0 <= pz.confidence <= 1)
    md_tail = MarketData()
    md_tail.add_chainlink_price(70000.0)
    md_tail.set_pm(0.99, 0.01)
    pt = QuantDepartment(md_tail).predict(mk(68000))
    check("quant: never trade opposite prediction",
          pt.prediction == "UP" and pt.trade_side == pt.prediction,
          f"pred={pt.prediction} side={pt.trade_side} ev_up={pt.ev_up:.3f} ev_down={pt.ev_down:.3f}")
    price, viol = 68000, 0
    md2 = MarketData(); q2 = QuantDepartment(md2)
    for k in range(300):
        price *= (1 + random.gauss(0, 0.001))
        md2.add_trade(round(price, 2), 0.1, "buy" if random.random() > .5 else "sell")
        if k % 15 == 0:
            pp = q2.predict(mk(price + random.uniform(-50, 50)))
            if abs(pp.p_up + pp.p_down - 1) > 1e-9 or math.isnan(pp.p_up) or not (0 <= pp.p_up <= 1):
                viol += 1
    check("quant: UP+DOWN==100% across 20 random states & no NaN", viol == 0, f"violations={viol}")


# ---------------------------------------------------------------- unit: risk
def test_risk():
    from data_department import MarketData
    from quant_department import QuantDepartment
    from risk_department import RiskDepartment
    from state_manager import Market
    import random
    m = Market("X", "e", 68000, now_et() + timedelta(seconds=120),
               now_et() + timedelta(seconds=125), 1)
    md = MarketData()
    for i in range(60):
        md.add_trade(68000 + i, 0.1, "buy")
    md.set_pm(0.5, 0.5)
    d = RiskDepartment(md).evaluate(QuantDepartment(md).predict(m))
    cap = get_config().risk.starting_bankroll * get_config().risk.max_position_fraction
    check("risk: size >= 0", d.size_usd >= 0)
    check("risk: size <= position cap", d.size_usd <= cap + 0.01, f"{d.size_usd} <= {cap}")
    depth = MarketData()
    depth.set_pm_book(
        "UP", [{"price": 0.50, "size": 2000.0}],
        [{"price": 0.51, "size": 10.0}])
    check("risk: BUY liquidity counts executable asks only",
          abs(depth.pm_liquidity_usd("UP") - 5.1) < 1e-9,
          f"liquidity={depth.pm_liquidity_usd('UP')}")
    md2 = MarketData(); price = 68000
    for i in range(60):
        price *= (1 + random.gauss(0, 0.02)); md2.add_trade(round(price, 2), 0.1, "buy")
    md2.set_pm(0.5, 0.5)
    d2 = RiskDepartment(md2).evaluate(QuantDepartment(md2).predict(m))
    check("risk: extreme volatility blocked (no invalid size)",
          (not d2.approved) and d2.size_usd == 0, d2.reason)


# ------------------------------------------------------ unit: execution fill
def test_execution_fill():
    from execution_department import ExecutionDepartment as E
    check("exec: matched -> filled", E._is_filled({"success": True, "status": "matched", "orderID": "1"}))
    check("exec: filled -> filled", E._is_filled({"status": "filled"}))
    check("exec: killed -> NOT filled", not E._is_filled({"success": False, "status": "unmatched"}))
    check("exec: error msg -> NOT filled", not E._is_filled({"errorMsg": "no liquidity"}))
    check("exec: live/resting -> NOT filled", not E._is_filled({"success": True, "status": "live"}))
    check("exec: ambiguous -> NOT filled (fail-closed)", not E._is_filled({"orderID": "x"}))
    check("exec: non-dict -> NOT filled", not E._is_filled(None))
    check("exec: FOK full-fill kill is benign no-fill",
          E._is_fok_no_fill_error(Exception("order couldn't be fully filled. FOK orders are fully filled or killed.")))
    check("exec: FAK no-match kill is benign no-fill",
          E._is_no_fill_error(Exception("no orders found to match with FAK order. FAK orders are partially filled or killed if no match is found.")))
    check("exec: auth/API errors still alert",
          not E._is_fok_no_fill_error(Exception("Unauthorized/Invalid api key")))
    check("exec: response order id extracted",
          E._order_ref_from_response({"orderID": "0xresp"}) == "0xresp")
    check("exec: exception order id extracted",
          E._order_ref_from_exception(Exception("PolyApiException[error_message={'orderID': '0xexc'}]")) == "0xexc")
    partial = E._fill_from_payload(
        {"makingAmount": "4.00", "takingAmount": "6.666666"},
        0.60, 10.0, 16.6667)
    check("exec: FAK partial response records ACTUAL amount, not requested amount",
          partial is not None and abs(partial[1] - 4.0) < 1e-9
          and abs(partial[2] - 6.666666) < 1e-6,
          f"fill={partial}")
    micro = E._fill_from_payload(
        {"makingAmount": "4000000", "takingAmount": "6666666"},
        0.60, 10.0, 16.6667)
    check("exec: base-unit fill amounts normalize safely",
          micro is not None and abs(micro[1] - 4.0) < 1e-9,
          f"fill={micro}")



# --------------------------------------------------------- unit: trade guard
def test_trade_guard():
    from types import SimpleNamespace
    from data_department import MarketData
    from execution_department import ExecutionDepartment
    from risk_department import RiskDecision
    from state_manager import Market, get_state
    from trade_guard import TradeGuard

    state = get_state()
    state.set_latency(0.0)
    state.set_health(True)

    def market(secs, ptb=100.0):
        return Market("GUARD", "e", ptb, now_et() + timedelta(seconds=secs),
                      now_et() + timedelta(seconds=secs + 5), 1,
                      up_token_id="UPTOKEN", down_token_id="DNTOKEN")

    def pred(m, current):
        return SimpleNamespace(market=m, current_btc=current,
                               confidence=0.9, expected_value=0.1)

    def decision(size=10.0, price=0.50):
        return RiskDecision(True, "UP", size, price, "ok")

    def liquid_data(ask_size=100.0):
        md = MarketData()
        md.add_chainlink_price(100.0)
        md.set_pm(0.50, 0.50)
        md.set_pm_book("UP", [{"price": 0.49, "size": 100.0}],
                       [{"price": 0.51, "size": ask_size}])
        return md

    g = TradeGuard(liquid_data(), subscribe=False)
    gap_fail = g.evaluate(pred(market(60), 100.01), decision(), order_kind="entry")
    gap_pass = g.evaluate(pred(market(60), 100.03), decision(), order_kind="entry")
    check("guard: PTB gap uses percent distance pass/fail",
          (not gap_fail.allowed and gap_fail.stage == "GAP" and gap_pass.allowed),
          f"fail={gap_fail.reason} pass={gap_pass.allowed}")

    late_fail = g.evaluate(pred(market(40), 100.03), decision(), order_kind="entry")
    late_pass = g.evaluate(pred(market(40), 100.04), decision(), order_kind="entry")
    normal_close = g.evaluate(pred(market(25), 100.04), decision(), order_kind="entry")
    snipe_allowed = g.evaluate(pred(market(25), 100.04), decision(), order_kind="snipe")
    hard_close = g.evaluate(pred(market(10), 100.04), decision(), order_kind="snipe")
    check("guard: time tiers enforce late/normal/hard close",
          (not late_fail.allowed and late_pass.allowed and normal_close.stage == "TIME"
           and not normal_close.allowed and snipe_allowed.allowed
           and hard_close.stage == "TIME" and not hard_close.allowed),
          f"late={late_fail.reason} normal={normal_close.reason} hard={hard_close.reason}")

    no_book = TradeGuard(MarketData(), subscribe=False).evaluate(
        pred(market(60), 100.03), decision(), order_kind="entry")
    thin = TradeGuard(liquid_data(ask_size=1.0), subscribe=False).evaluate(
        pred(market(60), 100.03), decision(), order_kind="entry")
    lowered = TradeGuard(liquid_data(ask_size=5.0), subscribe=False).evaluate(
        pred(market(60), 100.03), decision(), order_kind="entry")
    check("guard: liquidity blocks no-book and too-thin depth",
          no_book.stage == "LIQ" and thin.stage == "LIQ" and not no_book.allowed and not thin.allowed,
          f"no_book={no_book.reason} thin={thin.reason}")
    check("guard: visible-depth recovery lowers size within depth",
          lowered.allowed and lowered.decision.size_usd < 10.0
          and lowered.decision.size_usd <= (lowered.visible_depth_usd or 0.0),
          f"size={getattr(lowered.decision, 'size_usd', None)} depth={lowered.visible_depth_usd}")

    costly = MarketData()
    costly.add_chainlink_price(100.03)
    costly.set_pm_book("UP", [{"price": 0.58, "size": 100}],
                       [{"price": 0.62, "size": 100}])
    cost_decision = RiskDecision(
        True, "UP", 10.0, 0.57, "midpoint looked profitable",
        p_win=0.60, fee_rate=0.07, net_edge=0.03)
    cost_block = TradeGuard(costly, subscribe=False).evaluate(
        pred(market(60), 100.03), cost_decision, order_kind="entry")
    check("guard: ask+fee negative edge blocked despite profitable midpoint",
          not cost_block.allowed and cost_block.stage == "COST",
          cost_block.reason)

    ed = ExecutionDepartment(liquid_data(ask_size=5.0))
    fresh_price, fresh_notional, fresh_shares, refresh_reason = ed._refresh_live_fak_terms(
        "UP", 0.50, 0.01, 0.01, 0.99, 10.0, 1.0)
    check("exec recovery: retry price stays inside max slippage and lowers size",
          refresh_reason is None and fresh_price <= 0.50 + get_config().risk.max_slippage + 1e-9
          and fresh_notional < 10.0 and fresh_notional <= 0.51 * 5.0 and fresh_shares > 0,
          f"price={fresh_price} notional={fresh_notional} reason={refresh_reason}")

    kill = TradeGuard(liquid_data(), subscribe=False)
    for _ in range(get_config().risk.kill_clob_errors):
        kill.record_clob_error("test CLOB failure")
    blocked = kill.evaluate(pred(market(60), 100.03), decision(), order_kind="entry")
    check("guard: kill switch blocks entries but not settlement",
          blocked.stage == "KILL" and not blocked.allowed and kill.allows_settlement(),
          blocked.reason)
    state.set_latency(0.0)
    state.set_health(True)
# ------------------------------------------------ unit: execution-cost model
def test_execution_cost_model():
    from execution_model import CostParams, ExecutionCostModel
    m = ExecutionCostModel(CostParams(assumed_half_spread=0.01, assumed_top_depth_usd=500.0))
    f = m.simulate_buy(0.55, 50.0)
    check("cost: buy fills above the mid (pays spread)", f.filled and f.fill_price > 0.55,
          f"fill={f.fill_price}")
    check("cost: shares = size / fill_price",
          abs(f.shares - 50.0 / f.fill_price) < 1e-3)
    check("cost: WIN pnl positive, LOSS pnl = -size",
          m.realized_pnl(f, True) > 0 and abs(m.realized_pnl(f, False) + 50.0) < 1e-9)
    # FOK kills an order too big for the book
    big = m.simulate_buy(0.55, 100_000.0)
    check("cost: oversized order -> FOK miss (no fill)", (not big.filled) and big.shares == 0.0,
          big.reason)
    # adverse latency move past the spread also kills the FOK
    adv = m.simulate_buy(0.55, 50.0, adverse_move=0.05)
    check("cost: large adverse move -> FOK miss", not adv.filled, adv.reason)
    # cost drag: net edge must be below gross (costless) edge on a win
    gross = (50.0 / 0.55) - 50.0
    net = m.realized_pnl(f, True)
    check("cost: net < gross on a win (positive cost drag)", net < gross, f"{net} < {gross}")
    from trading_costs import max_price_for_net_edge, net_edge
    cap = max_price_for_net_edge(0.60, 0.02, 0.07)
    check("cost: probability-derived price cap preserves minimum net edge",
          cap is not None and abs(net_edge(0.60, cap, 0.07) - 0.02) < 1e-8,
          f"cap={cap}")
    from trading_costs import fee_usd, notional_for_total_cost
    notional = notional_for_total_cost(100.0, 0.50, 0.07)
    shares = notional / 0.50
    check("cost: fee-inclusive budget never exceeds position cap",
          abs(notional + fee_usd(shares, 0.50, 0.07) - 100.0) < 1e-9,
          f"notional={notional}")


# --------------------------------------------- unit: walk-forward no leakage
def test_walkforward_splits():
    from walkforward import WFConfig, _make_folds, _raw_p
    from historical_dataset import MarketRecord, SIGNAL_KEYS
    recs = list(range(100))  # opaque ordered tokens; only indices/ordering matter
    cfg = WFConfig(min_train=40, calib_size=10, test_size=10)
    folds = _make_folds(recs, cfg)
    check("wf: produces folds", len(folds) > 0, f"{len(folds)} folds")
    ok = True
    for train, calib, test in folds:
        # every train+calib element must be strictly before every test element
        if train and test and max(train + calib) >= min(test):
            ok = False
        if set(test) & set(train + calib):   # no overlap at all
            ok = False
    check("wf: test block strictly future of train+calib (no leakage)", ok)
    # too little data -> no folds (engine reports insufficient, never fabricates)
    check("wf: insufficient data yields no folds", _make_folds(list(range(20)), cfg) == [])
    # _raw_p yields a valid probability from a fully-logged record (prior fallback)
    rec = MarketRecord(market_id="T", event_id="e", expiry_et="", price_to_beat=68000.0,
                       outcome_up=1, signals={k: 0.1 for k in SIGNAL_KEYS},
                       bridge_p=0.52, market_p_up=0.6)
    from config import get_config
    p = _raw_p(rec, None, get_config().quant)
    check("wf: scoring yields valid probability", 0.0 < p < 1.0 and math.isfinite(p), f"p={p}")
    from walkforward import _simulate
    from execution_model import ExecutionCostModel, CostParams
    rec = MarketRecord("WF-OPP", "e", now_et().isoformat(), 68000, 1,
                       signals={k: 0.0 for k in SIGNAL_KEYS},
                       bridge_p=0.90, market_p_up=0.99,
                       sigma=0.0002, seconds_remaining=30)
    out = _simulate(rec, None, 1.0, 0.0, get_config().quant, cfg,
                    ExecutionCostModel(CostParams()))
    check("wf: simulator uses predicted side, not opposite EV side",
          out.side == "UP" and out.ev < 0 and not out.traded,
          f"side={out.side} ev={out.ev:.3f} traded={out.traded}")


# --------------------------------------------- unit: calibration gate
def test_calibration_gate():
    from quant_department import _Calibrator

    regime_flip = []
    for _ in range(20):
        regime_flip.append((0.2, 0.0))
    for _ in range(25):
        regime_flip.append((0.8, 1.0))
    for _ in range(15):
        regime_flip.append((0.2, 1.0))
    for _ in range(15):
        regime_flip.append((0.8, 0.0))
    blend, ident_brier, val_brier, _ = _Calibrator._choose_blend(regime_flip)
    check("calib: stale Platt map rejected by holdout",
          blend == 0.0 and val_brier == ident_brier,
          f"blend={blend} ident={ident_brier:.3f} val={val_brier:.3f}")

    biased = []
    for _ in range(40):
        biased.append((0.65, 0.0))
    for _ in range(10):
        biased.append((0.85, 1.0))
    for _ in range(20):
        biased.append((0.65, 0.0))
    blend, ident_brier, val_brier, _ = _Calibrator._choose_blend(biased)
    check("calib: biased raw stream earns guarded blend",
          blend > 0.0 and val_brier < ident_brier,
          f"blend={blend} ident={ident_brier:.3f} val={val_brier:.3f}")

# --------------------------------------------------- unit: discovery PTB
def test_discovery_ptb():
    from market_discovery_department import MarketDiscoveryDepartment
    from data_department import MarketData
    d = MarketDiscoveryDepartment(MarketData())
    check("disc: strike field extracted", d._extract_price_to_beat({"strikePrice": "68000"}) == 68000.0)
    check("disc: parsed from question text",
          d._extract_price_to_beat({"question": "Will BTC close above $69,500?"}) == 69500.0)
    check("disc: unknown strike -> None (fail-closed, no fabrication)",
          d._extract_price_to_beat({"foo": "bar"}) is None)
    check("disc: no valid number -> None",
          d._extract_price_to_beat({"question": "market #5 today"}) is None)
    check("disc: Polymarket crypto openPrice parsed",
          d._open_price_from_crypto_payload({"openPrice": "65712.6367"}) == 65712.6367)
    check("disc: event start prefers eventStartTime",
          d._event_start({"eventStartTime": "A", "startDate": "B"}) == "A")
    check("disc: event start falls back to nested startTime",
          d._event_start({"events": [{"startTime": "C"}], "startDate": "B"}) == "C")

    class RestartDiscovery(MarketDiscoveryDepartment):
        async def _polymarket_window_open_price(self, start_iso, end_iso):
            return None

        def _chainlink_window_open_price(self, start_iso):
            return None

        async def _window_open_price(self, start_iso):
            return 61256.0

    payload = {
        "conditionId": "0xrestart",
        "slug": "btc-updown-5m-1782392700",
        "eventStartTime": "2026-06-25T13:05:00Z",
        "endDate": "2026-06-25T13:10:00Z",
        "clobTokenIds": ["UP", "DOWN"],
    }
    skipped = asyncio.run(RestartDiscovery(MarketData())._build_from_payload(payload))
    check("disc: BTC 5m skips exchange PTB fallback on Chainlink miss",
          skipped is None)

    md = MarketData()
    ts = time.time()
    md.chainlink_prices.append((ts - 2, 61157.21))
    d2 = MarketDiscoveryDepartment(md)
    start_iso = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    check("disc: Chainlink-only PTB fallback uses canonical buffer",
          d2._chainlink_window_open_price(start_iso) == 61157.21)


# --------------------------------------------------- unit: settlement logic
def test_settlement_logic():
    from settlement_department import SettlementChecker
    from data_department import MarketData
    P = SettlementChecker._parse_official_outcome
    check("settle: resolved Up -> UP",
          P({"umaResolutionStatus": "resolved", "closed": True,
             "outcomePrices": ["1", "0"], "outcomes": ["Up", "Down"]}) == "UP")
    check("settle: resolved Down -> DOWN",
          P({"umaResolutionStatus": "resolved", "outcomePrices": ["0", "1"], "outcomes": ["Up", "Down"]}) == "DOWN")
    check("settle: Yes/No maps to UP",
          P({"resolved": True, "outcomePrices": ["1", "0"], "outcomes": ["Yes", "No"]}) == "UP")
    check("settle: NOT resolved -> None (prevents early evaluation)",
          P({"closed": False, "outcomes": ["Up", "Down"]}) is None)
    check("settle: closed book with prices is NOT resolution proof",
          P({"closed": True, "outcomePrices": ["0.52", "0.48"],
             "outcomes": ["Up", "Down"]}) is None)
    check("settle: explicit 50/50 resolution -> SPLIT",
          P({"resolved": True, "outcomePrices": ["0.5", "0.5"],
             "outcomes": ["Up", "Down"]}) == "SPLIT")
    check("settle: missing data -> None", P({"closed": True}) is None)
    chk = SettlementChecker(MarketData())
    check("settle: WIN pnl = shares - size",
          abs(chk._pnl({"size_usd": 10.0, "shares": 20.0}, "WIN") - 10.0) < 1e-9)
    check("settle: LOSS pnl = -size",
          abs(chk._pnl({"size_usd": 10.0, "shares": 20.0}, "LOSS") + 10.0) < 1e-9)
    check("settle: split payout and fees included in PnL",
          abs(chk._pnl({"size_usd": 9.0, "shares": 20.0, "fees_usd": 0.25},
                       "PUSH") - 0.75) < 1e-9)
    check("settle: BTC 5m slug start parsed",
          chk._start_iso_from_slug("btc-updown-5m-1781646600") == "2026-06-16T21:50:00Z")


# --------------------------------------------------- unit: state guards
def test_state():
    from state_manager import StateManager, Market, Position
    st = StateManager()
    st.set_market(Market("M1", "e", 68000, now_et() + timedelta(seconds=60),
                         now_et() + timedelta(seconds=65), 1))
    check("state: fresh market enterable", st.can_enter())
    st.mark_entered(Position("M1", "UP", 0.5, 10, 20, 1))
    check("state: duplicate entry on same market blocked", not st.can_enter())
    st2 = StateManager()
    st2.set_market(Market("M2", "e", 68000, now_et() - timedelta(seconds=1), now_et(), 2))
    check("state: stale/expired market NOT tradeable", not st2.can_enter())


# --------------------------------------------------- unit: countdown/distance
def test_countdown_distance():
    from state_manager import Market
    from data_department import MarketData
    m = Market("X", "e", 68000, now_et() + timedelta(seconds=60),
               now_et() + timedelta(seconds=65), 1)
    s1 = m.seconds_remaining(); time.sleep(0.4); s2 = m.seconds_remaining()
    check("countdown: seconds_remaining decreases", s2 < s1, f"{s1:.2f}->{s2:.2f}")
    md = MarketData(); md.add_trade(68010, 0.1, "buy"); d1 = md.current_price() - m.price_to_beat
    md.add_trade(68025, 0.1, "buy"); d2 = md.current_price() - m.price_to_beat
    check("distance: updates as BTC price moves", d2 != d1, f"{d1}->{d2}")


# --------------------------------------------------- unit: database
def test_database():
    from database import Database
    db = Database(temporary_database_path())
    db.record_market("T1", phase="DISCOVERED", price_to_beat=68000,
                     expiry_et="2026-01-01T00:00:00+00:00")
    check("db: market write+read", db.get_market("T1") is not None)
    db.update_market("T1", phase="TRADED", side="UP")
    check("db: update persisted", db.get_market("T1")["phase"] == "TRADED")
    check("db: market_already_traded guard", db.market_already_traded("T1"))
    db.record_market("T2", phase="DISCOVERED")
    db.create_order_intent(
        "intent-1", market_id="T2", token_id="tok", side="UP", order_type="FOK",
        requested_price=0.5, requested_notional=10.0, requested_shares=20.0,
        attempts=1, status="UNKNOWN")
    check("db: unresolved live intent blocks duplicate market order",
          db.market_already_traded("T2"))
    db.update_order_intent("intent-1", status="NO_FILL")
    check("db: confirmed no-fill clears intent block",
          not db.market_already_traded("T2"))
    idx = db.query("SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_%'")
    check("db: indexes present (>=5)", len(idx) >= 5, f"{len(idx)} indexes")
    db.close()


# --------------------------------------------------- unit: honest research data
def test_research_data_gate():
    from database import Database
    from research_department import ResearchDepartment
    research = ResearchDepartment()
    research.db = Database(temporary_database_path())
    check("research: missing real history returns no backtest data",
          research.load_price_series(allow_synthetic=False) == [])
    demo = research.load_price_series(allow_synthetic=True)
    check("research: synthetic data requires explicit opt-in",
          len(demo) == 6000)
    research.db.close()


# --------------------------------------- unit: portfolio OFFICIAL-only accounting
def test_portfolio_official_only():
    """Regression (audit 2026-06-25): the portfolio's bankroll/PnL and the risk
    breakers must count OFFICIAL settlements ONLY — legacy SIM/TEST rows are
    quarantined so a stray test/sim settlement can't corrupt live Kelly sizing or
    the daily-loss / consecutive-loss stops."""
    from database import Database
    db = Database(temporary_database_path())
    db.record_settlement(market_id="o1", result="WIN", pnl=5.0, source="OFFICIAL")
    db.record_settlement(market_id="o2", result="LOSS", pnl=-5.0, source="OFFICIAL")
    db.record_settlement(market_id="o2", result="WIN", pnl=5.0, source="OFFICIAL")
    db.record_settlement(market_id="t1", result="LOSS", pnl=-100.0, source="TEST")
    all_rows = db.settled_trades()
    off_rows = db.settled_trades(official_only=True)
    check("portfolio: settled_trades() de-dupes duplicate market/source rows",
          len(all_rows) == 3 and len(off_rows) == 2)
    check("portfolio: official_only=True excludes SIM/TEST rows",
          len(off_rows) == 2 and all(r["source"] == "OFFICIAL" for r in off_rows))
    off_pnl = sum(r["pnl"] for r in off_rows)
    check("portfolio: OFFICIAL pnl excludes the poison TEST -100 loss",
          abs(off_pnl - 10.0) < 1e-9, f"off_pnl={off_pnl}")
    db.close()


# --------------------------------------------------- async: event bus
@sync_async_test
async def test_event_bus():
    import event_bus
    from event_bus import EventBus, EventType
    bus = EventBus(); got = []
    async def h(e): got.append(e.payload["n"])
    bus.subscribe(EventType.TICK_RECEIVED, h)
    for i in range(500):
        await bus.publish(EventType.TICK_RECEIVED, n=i)
    check("bus: 500 events, no drops, ordered", got == list(range(500)))
    b2 = EventBus(); ran = []
    async def bad(e): raise ValueError("x")
    async def good(e): ran.append(1)
    b2.subscribe(EventType.TICK_RECEIVED, bad); b2.subscribe(EventType.TICK_RECEIVED, good)
    await b2.publish(EventType.TICK_RECEIVED, n=1)
    check("bus: handler exception isolated", ran == [1])
    old = event_bus.HANDLER_TIMEOUT; event_bus.HANDLER_TIMEOUT = 0.2
    b3 = EventBus(); done = []
    async def slow(e): await asyncio.sleep(2)
    async def fast(e): done.append(1)
    b3.subscribe(EventType.TICK_RECEIVED, slow); b3.subscribe(EventType.TICK_RECEIVED, fast)
    t0 = time.time(); await b3.publish(EventType.TICK_RECEIVED, n=1); dt = time.time() - t0
    event_bus.HANDLER_TIMEOUT = old
    check("bus: hung handler timed out & others ran", dt < 0.6 and done == [1], f"dt={dt:.2f}s")


# --------------------------------------------------- async: feed resilience
@sync_async_test
async def test_feed_resilience():
    from data_department import DataDepartment, MarketData
    from config import get_clock_offset
    from state_manager import FeedStatus
    dd = DataDepartment(); raised = False
    for raw in ["", "garbage{", '{"q":"0.1"}', '{"p":null,"q":"0.1"}']:
        try:
            await dd._on_binance_trade(raw)
        except Exception:
            raised = True
    check("feed: malformed messages skipped (no raise -> no reconnect)", not raised)
    check("feed: WS queue kept at live-edge size", dd._ws_kwargs()["max_queue"] == 1)

    cb_sub = json.loads(dd._coinbase_sub())
    check("feed: Coinbase heartbeat subscribed",
          "heartbeat" in cb_sub.get("channels", []), str(cb_sub))
    hb_time = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    raised = False
    try:
        await dd._on_coinbase(json.dumps({"type": "heartbeat", "time": hb_time}))
    except Exception:
        raised = True
    check("feed: Coinbase heartbeat skipped without reconnect", not raised)

    class FakeWs:
        def __init__(self):
            self.frames = ["old", "new"]

        async def recv(self):
            if self.frames:
                return self.frames.pop(0)
            await asyncio.sleep(0.01)
            return "late"

    latest = await dd._recv_live_edge(FakeWs(), 0.1, coalesce=True, drain_ms=3.0)
    check("feed: live-edge drain keeps newest queued frame", latest == "new", latest)

    dd.data.set_pm(0.25, 0.75)
    dd.data.pm_down_is_real = True
    dd.set_pm_tokens("UP-TOKEN", "DOWN-TOKEN")
    check("feed: Polymarket token rotation resets stale quote state",
          dd.state.feeds.polymarket == FeedStatus.CONNECTING
          and dd.data.pm_up_price is None and dd.data.pm_down_price is None
          and not dd.data.pm_down_is_real)
    dd.clear_pm_tokens()
    check("feed: Polymarket waits cleanly between markets",
          dd.state.feeds.polymarket == FeedStatus.WAITING and dd._pm_tokens is None)

    # Official market-channel incremental shape. The old parser looked only for
    # a top-level asset_id and silently ignored every price_changes[] entry.
    dd.set_pm_tokens("UP-TOKEN", "DOWN-TOKEN")
    dd._parse_pm(json.dumps({
        "event_type": "book", "asset_id": "UP-TOKEN",
        "bids": [{"price": "0.54", "size": "10"}],
        "asks": [{"price": "0.56", "size": "10"}],
    }))
    dd._parse_pm(json.dumps({
        "event_type": "price_change",
        "price_changes": [
            {"asset_id": "UP-TOKEN", "price": "0.56", "size": "0",
             "side": "SELL", "best_bid": "0.54", "best_ask": "0.60"},
            {"asset_id": "UP-TOKEN", "price": "0.60", "size": "8",
             "side": "SELL", "best_bid": "0.54", "best_ask": "0.60"},
        ],
    }))
    check("feed: official price_change updates/removes CLOB levels",
          dd.data.pm_up_book.best_ask == 0.60
          and all(p != 0.56 for p, _ in dd.data.pm_up_book.asks),
          f"asks={dd.data.pm_up_book.asks}")
    check("feed: incremental best quotes refresh PM probability",
          abs((dd.data.pm_up_price or 0) - 0.57) < 1e-9,
          f"up={dd.data.pm_up_price}")
    dd._parse_pm(json.dumps({
        "event_type": "best_bid_ask", "asset_id": "UP-TOKEN",
        "best_bid": "0.59", "best_ask": "0.61",
    }))
    check("feed: best_bid_ask custom event parsed",
          abs((dd.data.pm_up_price or 0) - 0.60) < 1e-9)
    dd.clear_pm_tokens()

    dd._lat_floor = None; dd._lat_ewma = None
    event_ms = lambda lag: (time.time() + get_clock_offset()) * 1000.0 - lag
    dd._record_latency(event_ms(100.0))
    baseline = dd.state.feeds.latency_ms
    dd._record_latency(event_ms(260.0))
    spike = dd.state.feeds.latency_ms
    dd._record_latency(event_ms(100.0))
    recovered = dd.state.feeds.latency_ms
    check("feed: latency baseline displays as zero", baseline == 0.0, f"baseline={baseline:.3f}")
    check("feed: latency snaps back to zero at live edge",
          spike > 0.0 and recovered == 0.0, f"spike={spike:.1f} recovered={recovered:.1f}")

    md = MarketData(); md.add_trade(68000, 0.1, "buy")
    check("feed: negative price rejected", md.add_trade(-1, 0.1, "buy") is False)
    check("feed: 10x jump rejected", md.add_trade(700000, 0.1, "buy") is False)
    md.add_chainlink_price(65712.64)
    check("feed: Chainlink price preferred for current BTC",
          abs(md.current_price() - 65712.64) < 1e-9)
    check("feed: Chainlink candle close parsed",
          DataDepartment._chainlink_price_from_candles(
              {"candles": [{"close": "65723.81"}]}) == 65723.81)
    live = DataDepartment._chainlink_price_from_live_message(json.dumps({
        "payload": {
            "symbol": "btc/usd",
            "data": [
                {"timestamp": 1781647800000, "value": 65723.81},
                {"timestamp": 1781647801000, "value": 65726.56},
            ],
        }
    }))
    check("feed: Polymarket live Chainlink snapshot parsed",
          live == (65726.56, 1781647801000.0), f"live={live}")
    update = DataDepartment._chainlink_price_from_live_message(json.dumps({
        "type": "update",
        "payload": {"symbol": "btc/usd", "timestamp": 1781647802, "value": "65727.10"},
    }))
    check("feed: Polymarket live Chainlink update parsed",
          update == (65727.10, 1781647802000.0), f"update={update}")
    md2 = MarketData()
    md2.add_chainlink_price(65726.56)
    md2.last_chainlink_ts = time.time() - 11
    md2.last_chainlink_monotonic = time.monotonic() - 11
    check("feed: stale Chainlink age detected",
          md2.is_stale(10) and md2.stale_price_feeds(10) == ["chainlink"])
    md2.add_trade(65727.10, 0.1, "buy")
    check("feed: fresh fallback price prevents global stale_feed",
          not md2.is_stale(10) and "chainlink" in md2.stale_price_feeds(10))

    flow = MarketData()
    flow.add_trade(68000, 1.0, "buy")
    flow.add_trade(68001, 1.0, "buy")
    flow.add_cb_trade(68000, 2.0, "sell")
    buy, sell = flow.trade_flow(5)
    check("feed: order flow aggregates both fresh subscribed venues",
          abs(buy - 2.0) < 1e-9 and abs(sell - 2.0) < 1e-9,
          f"buy={buy} sell={sell}")


# -------------------------------------- async: ambiguous live submission guard
@sync_async_test
async def test_live_submission_idempotency():
    """A timeout after post_order may mean the server accepted the order.

    Use a fake CLOB only: no credentials, network, signing, or real order path.
    """
    import sys
    import types
    from types import SimpleNamespace
    from data_department import MarketData
    from database import Database
    from execution_department import ExecutionDepartment
    from state_manager import Market, get_state

    class AssetType:
        COLLATERAL = "COLLATERAL"

    class BalanceAllowanceParams:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class MarketOrderArgs:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class OrderType:
        FOK = "FOK"
        FAK = "FAK"

    names = ["py_clob_client_v2", "py_clob_client_v2.clob_types",
             "py_clob_client_v2.order_builder",
             "py_clob_client_v2.order_builder.constants"]
    old = {name: sys.modules.get(name) for name in names}
    root = types.ModuleType(names[0])
    clob_types = types.ModuleType(names[1])
    clob_types.AssetType = AssetType
    clob_types.BalanceAllowanceParams = BalanceAllowanceParams
    clob_types.MarketOrderArgs = MarketOrderArgs
    clob_types.OrderType = OrderType
    builder = types.ModuleType(names[2])
    constants = types.ModuleType(names[3])
    constants.BUY = "BUY"
    sys.modules[names[0]] = root
    sys.modules[names[1]] = clob_types
    sys.modules[names[2]] = builder
    sys.modules[names[3]] = constants

    class FakeClob:
        def __init__(self):
            self.posts = 0

        def get_tick_size(self, token):
            return 0.01

        def get_balance_allowance(self, params):
            return {"balance": 100_000_000,
                    "allowances": {"exchange": 100_000_000}}

        def create_market_order(self, args):
            return {"id": "signed-order-ref"}

        def post_order(self, signed, order_type):
            self.posts += 1
            raise TimeoutError("response lost after server accepted request")

    try:
        md = MarketData()
        md.set_pm_book("UP", [{"price": 0.49, "size": 100}],
                       [{"price": 0.51, "size": 100}])
        ed = ExecutionDepartment(md)
        ed.db = Database(temporary_database_path())
        ed._clob = FakeClob()
        ed.cfg = SimpleNamespace(
            pm_signature_type=0,
            feeds=SimpleNamespace(stale_feed_seconds=10.0),
            risk=SimpleNamespace(
                live_min_seconds_left=5.0, min_position_usd=1.0,
                live_order_type="FOK", live_order_attempts=3,
                live_order_retry_delay=0.0, live_call_timeout=1.0,
                max_slippage=0.05),
            require_live_credentials=lambda: [],
        )
        market = Market(
            "AMBIG", "ambiguous-test", 68000,
            now_et() + timedelta(seconds=60), now_et() + timedelta(seconds=65), 1,
            up_token_id="UPTOKEN", down_token_id="DNTOKEN")
        get_state().set_market(market)
        ed.db.record_market("AMBIG", event_id=market.event_id, cycle=1,
                            phase="DISCOVERED")
        first = await ed._place_live(market, "UP", 0.55, 10.0, 18.18)
        intent = ed.db.unresolved_order_intent("AMBIG")
        posts_after_first = ed._clob.posts
        second = await ed._place_live(market, "UP", 0.55, 10.0, 18.18)
        check("exec: ambiguous timeout is never retried",
              first is None and posts_after_first == 1 and ed._clob.posts == 1,
              f"posts={ed._clob.posts}")
        check("exec: ambiguous intent persists UNKNOWN and blocks next submission",
              second is None and intent is not None and intent["status"] == "UNKNOWN"
              and ed.db.market_already_traded("AMBIG"),
              f"status={intent['status'] if intent else None}")
        ed.db.close()
    finally:
        for name, value in old.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


# --------------------------------------------------- async: snipe side guard
@sync_async_test
async def test_snipe_side_guard():
    from types import SimpleNamespace
    from dataclasses import replace
    from data_department import DataDepartment
    from scheduler import Scheduler
    from state_manager import Market

    dd = DataDepartment()
    dd.data.set_pm(0.90, 0.10)  # bridge says DOWN is cheap enough to snipe
    sched = Scheduler(dd, portfolio=None)
    sched.cfg = replace(
        sched.cfg, quant=replace(sched.cfg.quant, snipe_enabled=True))
    sched._running = True
    calls = {"execute": 0, "add": 0}

    pred = SimpleNamespace(bridge_p=0.05, trade_side="UP", expected_value=0.10)

    class FakeQuant:
        def predict(self, market):
            return pred

    class FakeExecution:
        async def execute(self, pred, decision):
            calls["execute"] += 1
            return None

        async def add_to_position(self, pred, decision):
            calls["add"] += 1
            return None

    sched.quant = FakeQuant()
    sched.execution = FakeExecution()
    market = Market("SNIPE-GUARD", "e", 68000,
                    now_et() + timedelta(seconds=20),
                    now_et() + timedelta(seconds=25), 1)
    pos = await sched._snipe(market, None)
    sched._running = False
    check("snipe: never overrides opposite model prediction",
          pos is None and calls["execute"] == 0 and calls["add"] == 0,
          f"execute={calls['execute']} add={calls['add']}")


    from risk_department import RiskDecision
    from trading_costs import net_edge

    dd.data.set_pm_book(
        "UP", [{"price": 0.19, "size": 1000.0}],
        [{"price": 0.20, "size": 1000.0}])
    captured = {}
    pred = SimpleNamespace(
        bridge_p=0.95, trade_side="UP", expected_value=0.10)

    class FakeRisk:
        def evaluate(self, prediction):
            return RiskDecision(
                True, "UP", 20.0, 0.20, "risk passed",
                p_win=0.70, fee_rate=0.0, net_edge=0.50)

        def _kelly(self, p_win, price, fee_rate=0.0):
            captured["kelly"] = (p_win, price, fee_rate)
            return 0.10

    class FakeGuard:
        def evaluate(self, prediction, decision, order_kind="entry"):
            captured["decision"] = decision
            return SimpleNamespace(
                allowed=True, decision=decision, stage="PASS", reason="ok")

    sched.risk = FakeRisk()
    sched.guard = FakeGuard()
    sched._running = True
    market = Market(
        "SNIPE-MATH", "e", 68000,
        now_et() + timedelta(seconds=20),
        now_et() + timedelta(seconds=25), 1,
        fees_enabled=True, taker_fee_rate=0.07)
    await sched._snipe(market, None)
    decision = captured.get("decision")
    expected = net_edge(0.95, 0.20, 0.07)
    check("snipe: executable ask, fee, probability and edge stay consistent",
          decision is not None and decision.price == 0.20
          and decision.p_win == 0.95 and decision.fee_rate == 0.07
          and abs(decision.net_edge - expected) < 1e-12
          and captured.get("kelly") == (0.95, 0.20, 0.07),
          f"decision={decision} kelly={captured.get('kelly')}")
    sched._running = False
# --------------------------------------------------- async: dashboard display-only
@sync_async_test
async def test_dashboard():
    from data_department import DataDepartment
    from portfolio_department import get_portfolio
    from dashboard_department import DashboardDepartment
    from database import get_db
    dd = DataDepartment(); await dd.start(); await asyncio.sleep(0.4)
    dash = DashboardDepartment(dd.data, get_portfolio(), mode="full")
    before = len(get_db().query("SELECT * FROM markets"))
    ok = True
    for mode in ("quant", "full", "compact", "focus", "debug"):
        dash.mode = mode
        try:
            dash.render()
        except Exception as e:
            ok = False; print("    render error", mode, e)
    after = len(get_db().query("SELECT * FROM markets"))
    check("dashboard: renders all 5 modes without error", ok)
    check("dashboard: display-only (no DB writes during render)", before == after)
    await dd.stop()


# --------------------------------------------------- async: integration + restart
@sync_async_test
async def test_integration_and_restart():
    # clean slate against the ISOLATED temp DB (set in main(); never the real DB)
    import database, portfolio_department, state_manager
    for ext in ("", "-wal", "-shm"):
        try:
            os.remove(str(database.DB_PATH) + ext)
        except OSError:
            pass
    database._DB = None; portfolio_department._PORTFOLIO = None; state_manager._STATE = None

    from data_department import DataDepartment
    from portfolio_department import get_portfolio
    from scheduler import Scheduler
    from settlement_department import SettlementChecker
    from database import get_db

    dd = DataDepartment(); await dd.start()
    await asyncio.sleep(0.5)             # let the feed produce its first tick
    p1 = dd.data.current_price(); await asyncio.sleep(1.0); p2 = dd.data.current_price()
    check("feed: BTC price updates continuously", p1 and p2 and p1 != p2, f"{p1}!={p2}")

    # SIM price-proxy settlement was removed (production resolves OFFICIAL only);
    # tests inject a deterministic resolver so the pipeline still settles end-to-end.
    def _test_resolver(m):
        final = round(m["final_price"] if m["final_price"] is not None
                      else (dd.data.current_price() or m["price_to_beat"]), 2)
        return ("UP" if final >= m["price_to_beat"] else "DOWN", final, "TEST")

    port = get_portfolio()
    chk = SettlementChecker(dd.data, port, outcome_provider=_test_resolver); await chk.start()
    sched = Scheduler(dd, port); sched.max_cycles = 3
    await sched.run()
    await asyncio.sleep(8)               # allow independent settlement to catch up
    await chk.stop(); await dd.stop()
    from http_client import close_http_clients
    await close_http_clients()

    db = get_db()
    settled = db.markets_in_phase("SETTLED")
    check("integration: DRY_RUN settles markets end-to-end", len(settled) >= 2, f"{len(settled)} settled")
    ptbs = [r["price_to_beat"] for r in db.query("SELECT price_to_beat FROM markets")]
    check("integration: PTB updates per market (distinct values)", len(set(ptbs)) > 1, f"{ptbs}")
    dupe = db.query("SELECT market_id,COUNT(*) c FROM trades GROUP BY market_id HAVING c>1")
    check("integration: no duplicate trade per market", len(dupe) == 0, f"dupes={len(dupe)}")
    s2 = db.query("SELECT * FROM settlements")
    wins = sum(1 for r in s2 if r["result"] == "WIN")
    pnl = sum(r["pnl"] or 0 for r in s2)
    snap = port.refresh()
    # The test resolver tags settlements 'TEST', so they are quarantined from the
    # OFFICIAL headline (audit fix 2026-06-25) and recorded in the sim bucket.
    # Verify BOTH: the sim bucket matches the raw DB recompute, and the headline
    # excludes them (so SIM/TEST can never pollute live bankroll/risk).
    check("integration: portfolio sim-bucket == raw DB recompute",
          snap.sim_wins == wins and abs(snap.sim_pnl - pnl) < 0.01,
          f"sim wins {snap.sim_wins}/{wins} pnl {snap.sim_pnl}/{round(pnl,2)}")
    check("integration: OFFICIAL headline quarantines TEST settlements",
          snap.trades == 0 and abs(snap.total_pnl) < 1e-9,
          f"headline trades={snap.trades} pnl={snap.total_pnl}")

    # RESTART recovery: simulate a crash leaving a TRADED market expired
    db.record_market("CRASH-1", event_id="e", cycle=99,
                     price_to_beat=round(dd.data.current_price() or 68000, 2),
                     expiry_et=(now_et() - timedelta(seconds=30)).isoformat(),
                     phase="TRADED", side="UP", entry_price=0.5, size_usd=10.0,
                     shares=20.0, prediction="UP")
    chk2 = SettlementChecker(dd.data, port, outcome_provider=_test_resolver)
    for _ in range(4):
        await chk2._sweep(); await asyncio.sleep(0.3)
    row = db.get_market("CRASH-1")
    check("restart: orphaned expired TRADED market recovered & settled",
          row["phase"] == "SETTLED" and row["result"] in ("WIN", "LOSS"),
          f"phase={row['phase']} result={row['result']}")


def main():
    # Isolate the ENTIRE suite to a temp DB so it never touches the real trading
    # database (which accumulates the OFFICIAL outcomes used for calibration and
    # backtests). Must run before the first get_db().
    import database
    _tmp = os.path.join(tempfile.gettempdir(), f"qpx_test_{os.getpid()}.db")
    for _ext in ("", "-wal", "-shm"):
        try:
            os.remove(_tmp + _ext)
        except OSError:
            pass
    database.DB_PATH = _tmp
    print("=" * 64)
    print("QUANTUM PRIME X — TEST SUITE")
    print(f"(isolated DB: {_tmp})")
    print("=" * 64)
    for t in (test_safety_locks, test_quant, test_risk, test_execution_fill,
              test_trade_guard,
              test_execution_cost_model, test_walkforward_splits, test_calibration_gate,
              test_discovery_ptb,
              test_settlement_logic, test_state, test_countdown_distance, test_database,
              test_research_data_gate, test_portfolio_official_only):
        print(f"\n{t.__name__}:")
        t()
    for t in (test_event_bus, test_feed_resilience, test_live_submission_idempotency,
              test_snipe_side_guard,
              test_dashboard, test_integration_and_restart):
        print(f"\n{t.__name__}:")
        t()
    print("\n" + "=" * 64)
    print(f"RESULT: {len(PASS)} PASSED, {len(FAIL)} FAILED")
    if FAIL:
        print("FAILURES:", FAIL)
    print("=" * 64)
    raise SystemExit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
