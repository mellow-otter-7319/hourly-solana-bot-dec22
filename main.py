"""Hourly Solana Trading Bot (Dec 22): Donchian breakout with vol targeting.

Deterministic, long-only, paper-money strategy for agent-fun/bars-replay/v1.
No clock, no randomness, no network, no lookahead: decisions use only closes
from batches already received; orders fill at the next bar under the
harness latency, fee, slippage and price-impact model.

Design:
  * Start 70% invested equal-weight so the bot participates immediately
    instead of sitting in cash while buy-and-hold is fully invested.
  * Every 8 bars, rank symbols by breakout strength: distance of the last
    close from its trailing 24-bar mean, scaled by trailing volatility
    (a z-score). Hold the top 4 names with positive z-scores, sized
    inversely to volatility, total exposure scaled by how many names
    are in an uptrend (breadth): 35% when none, up to 96% when all are.
  * Names whose z-score turns deeply negative are dropped to zero at
    the next rebalance (trend exit), rather than averaged down.
  * A 2%-of-equity no-trade band limits fee churn (10bp fee + 5bp
    slippage per side). Sells go first; buys wait one batch because a
    sell's proceeds cannot fund a buy in the same reply.
  * Weights are capped at 24% of equity, inside the 25% cap.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

INIT_EXPOSURE = 0.70
REBALANCE_EVERY = 12
TOP_N = 4
WEIGHT_CAP = 0.24
BAND_FRACTION = 0.03
MAX_SLIPPAGE_BPS = 500

history = {}
pending_target = None
started = False


def _closes(symbol):
    return [c for c in history[symbol] if c is not None]


def _zscore(symbol, window=24):
    closes = _closes(symbol)
    if len(closes) < 4:
        return 0.0, 0.01
    tail = closes[-window:]
    mean = sum(tail) / len(tail)
    if mean == 0:
        return 0.0, 0.01
    var = sum((c - mean) ** 2 for c in tail) / len(tail)
    vol = math.sqrt(var) / mean
    z = (closes[-1] / mean - 1.0) / max(vol, 0.002)
    return z, max(vol, 0.002)


def _target_weights(symbols):
    stats = {s: _zscore(s) for s in symbols}
    breadth = sum(1 for s in symbols if stats[s][0] > 0) / len(symbols)
    exposure = 0.30 + 0.60 * breadth
    ranked = sorted(symbols, key=lambda s: (-stats[s][0], s))
    chosen = [s for s in ranked[:TOP_N] if stats[s][0] > -0.5]
    if not chosen:
        chosen = ranked[:2]
        exposure = min(exposure, 0.30)
    raw = {s: 1.0 / stats[s][1] for s in chosen}
    total_raw = sum(raw.values())
    weights = {s: 0.0 for s in symbols}
    for s in chosen:
        weights[s] = min(WEIGHT_CAP, exposure * raw[s] / total_raw)
    return weights


def _orders_toward(state, symbols, target, band, min_notional):
    equity = state.equity
    sells, buys = [], []
    cash_left = state.cash
    for s in symbols:
        held = state.positions.get(s)
        current = state.value(s, held.qty) if held else 0
        goal = int(target.get(s, 0.0) * equity)
        if held and current - goal > band:
            qty = held.qty if goal <= 0 else held.qty * (current - goal) // current
            if qty > 0:
                sells.append({"side": "sell", "symbol": s, "qty": qty,
                              "max_slippage_bps": MAX_SLIPPAGE_BPS})
        elif goal - current > band:
            amount = min(goal - current, cash_left, state.weight_room(s))
            if amount > band and amount >= min_notional:
                buys.append({"side": "buy", "symbol": s,
                             "notional_quote_units": amount,
                             "max_slippage_bps": MAX_SLIPPAGE_BPS})
                cash_left -= amount
    return sells, buys


def on_batch(state, batch):
    global pending_target, started
    symbols = [s["symbol"] for s in state.hello["symbols"]]
    bars = {b["symbol"]: b for b in batch["bars"]}
    for s in symbols:
        closes = history.setdefault(s, [])
        if s in bars:
            closes.append(int(bars[s]["c"]))
        else:
            closes.append(closes[-1] if closes else None)
    if state.warming_up:
        return []
    caps = state.hello["caps"]
    min_notional = int(state.hello["fees"]["min_notional_quote_units"])
    band = max(min_notional, int(BAND_FRACTION * state.equity))
    traded_seq = batch["seq"] - state.warmup_bars

    if not started:
        started = True
        target = {s: INIT_EXPOSURE / len(symbols) for s in symbols}
        _, buys = _orders_toward(state, symbols, target, 0, min_notional)
        return buys[: caps["max_orders_per_bar"]]

    if pending_target is not None:
        target, pending_target = pending_target, None
        _, buys = _orders_toward(state, symbols, target, band, min_notional)
        return buys[: caps["max_orders_per_bar"]]

    if traded_seq >= 8 and traded_seq % REBALANCE_EVERY == 0:
        target = _target_weights(symbols)
        sells, buys = _orders_toward(state, symbols, target, band, min_notional)
        if sells:
            pending_target = target
            return sells[: caps["max_orders_per_bar"]]
        return buys[: caps["max_orders_per_bar"]]
    return []


if __name__ == "__main__":
    makefun_bars.run(on_batch)
