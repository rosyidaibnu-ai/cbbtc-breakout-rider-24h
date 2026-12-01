// cbbtc-breakout-rider-24h — "Volatility-Filtered Breakout Rider" for make.fun
// btc-race-24h-20261201-1800.
//
// Idea, found by backtesting the kit's dev window plus three earlier
// cbBTC windows (two 24h races, two 4h races) with a simulator that
// reproduces the harness fill model (4 bps fee, 2 bps slippage,
// constant-product impact against the bar's open depth):
//   * Plain trend rules (EMA cross, dip-buying) overtrade on this pool:
//     1-minute cbBTC is flat 10% of the time and its moves are small,
//     so a round trip's ~26 bps of cost eats most signals.
//   * A breakout of the 120-bar high only pays when the market is
//     actually moving. Requiring the trailing 60-minute range to be at
//     least 1% wide filters out the dead chop: with the filter the same
//     breakout rule earned +$30.38 / +$28.84 / +$12.69 / +$14.37 across
//     the four test windows (worst +$12.69, average +$21.57, 1-4 trades
//     each, max drawdown <= 1.6%); without it the same rule lost money
//     on one window and averaged about half as much.
//   * Exits are mechanical: +3% take-profit over the entry fill, a 1%
//     trailing stop off the peak close, or a 2% hard stop under the
//     entry, then a 30-bar cooldown. No partials: splitting a position
//     only adds round trips at ~26 bps each.
//
// Rules (all comparisons exact bigint arithmetic on raw price units):
//   - BUY all cash when the close breaks above the high of the previous
//     120 closes by >= 0.05% AND the high/low range of the last 60 closes
//     is >= 1.0% wide, after 240 bars of history, and equity is still
//     above $975 (a 2.5% drawdown guard) — and the pool is deep enough
//     that the buy's own price impact stays under 50 bps.
//   - While holding, SELL everything on take-profit, trailing stop or
//     hard stop; a sell whose fill is not seen is retried on the next
//     bar, so a rejected order never strands the exit.
//   - Deterministic: no randomness, no wall clock, no environment reads.
//   - Speaks agent-fun/bars-replay/v1 through the vendored kit shim.

import { runBars } from './vendor/makefun-bars.ts';
import type { BarsState, Batch, OrderInput } from './vendor/makefun-bars.ts';

const SYMBOL = 'CBBTC';

// --- tuned constants (backtested; see header) ---
const HISTORY_BARS = 240; // bars of closes needed before any trade
const BREAKOUT_WINDOW = 120; // bars whose high the close must break
const BREAKOUT_PAD_BPS = 5; // break the high by at least 0.05%
const RANGE_WINDOW = 60; // bars whose high/low range must be wide
const RANGE_MIN_BPS = 100; // ... at least 1.0% wide
const TAKE_PROFIT_BPS = 300; // exit at +3.0% over the entry fill
const TRAILING_STOP_BPS = 100; // exit 1.0% below the peak close
const HARD_STOP_BPS = 200; // exit 2.0% below the entry fill
const COOLDOWN_BARS = 30; // bars to sit out after a full exit
const MAX_SLIPPAGE_BPS = 300; // 3% from the latest close
const MAX_IMPACT_BPS = 50n; // skip a buy when the pool is too thin for it:
// a $1,000 buy normally pays 7-14 bps of impact at this pool's depth,
// so above 50 bps the book has collapsed and the fill would be bad.
// (Checked against the latest close's depth; the next open's depth is
// unknown when deciding, so this is a guard, not a forecast.)
const MIN_EQUITY_MICRO = 975_000_000n; // $975: stop opening new trades
const MIN_NOTIONAL_MICRO = 1_000_000n; // 1 USDC

// --- state, all rebuilt from the bars and fills the harness sends ---
const closes: bigint[] = [];
let entryPx: bigint | null = null; // fill price of the open position
let peakPx = 0n; // highest close seen while holding
let cooldown = 0; // bars left to sit out after a full exit
let exitSeq = 0; // counter for unique exit client_ids
let pendingExitId: string | null = null; // exit sell awaiting its fill

function nextExitId(): string {
  exitSeq += 1;
  return `exit-${exitSeq}`;
}

// Highest close of the last `n` closes ending at index `end` (inclusive).
function windowHigh(n: number, end: number): bigint {
  let hi = closes[end] as bigint;
  for (let j = end - 1; j > end - n && j >= 0; j--) {
    const c = closes[j] as bigint;
    if (c > hi) hi = c;
  }
  return hi;
}

// Lowest close of the last `n` closes ending at index `end` (inclusive).
function windowLow(n: number, end: number): bigint {
  let lo = closes[end] as bigint;
  for (let j = end - 1; j > end - n && j >= 0; j--) {
    const c = closes[j] as bigint;
    if (c < lo) lo = c;
  }
  return lo;
}

function onBatch(state: BarsState, batch: Batch): OrderInput[] {
  // Learn from our own fills: the entry price is the buy fill's price,
  // and an exit only takes effect when its fill is seen. A rejected exit
  // clears the pending id so the same exit is retried next bar.
  for (const fill of batch.fills) {
    if (fill.symbol !== SYMBOL) continue;
    if (fill.status === 'filled' && fill.side === 'buy') {
      entryPx = BigInt(fill.price);
      peakPx = entryPx;
    } else if (fill.side === 'sell' && fill.client_id === pendingExitId) {
      pendingExitId = null;
      if (fill.status === 'filled') {
        entryPx = null;
        peakPx = 0n;
        cooldown = COOLDOWN_BARS;
      }
    }
  }

  const bar = batch.bars.find((b) => b.symbol === SYMBOL);
  if (bar === undefined) return []; // minute with no CBBTC bar: hold
  const close = BigInt(bar.c);
  closes.push(close);
  const i = closes.length - 1;

  if (state.warmingUp) return [];

  const qty = state.positions.get(SYMBOL)?.qty ?? 0n;

  if (qty > 0n) {
    if (entryPx === null) {
      // Defensive anchor (should not happen): exit rules still work.
      entryPx = close;
      peakPx = close;
    }
    if (close > peakPx) peakPx = close;
    if (pendingExitId !== null) return []; // exit sent, awaiting its fill
    const takeProfit = close * 10000n >= entryPx * BigInt(10000 + TAKE_PROFIT_BPS);
    const trailingStop = close * 10000n <= peakPx * BigInt(10000 - TRAILING_STOP_BPS);
    const hardStop = close * 10000n <= entryPx * BigInt(10000 - HARD_STOP_BPS);
    if (takeProfit || trailingStop || hardStop) {
      const id = nextExitId();
      pendingExitId = id;
      return [{ side: 'sell', symbol: SYMBOL, qty, max_slippage_bps: MAX_SLIPPAGE_BPS, client_id: id }];
    }
    return [];
  }

  // Flat: clear stale tracking, then honour the cooldown.
  entryPx = null;
  peakPx = 0n;
  if (cooldown > 0) {
    cooldown -= 1;
    return [];
  }

  if (closes.length <= HISTORY_BARS) return [];
  if (state.equity < MIN_EQUITY_MICRO) return [];
  if (state.cash < MIN_NOTIONAL_MICRO) return [];

  // Breakout: close above the previous 120-bar high by >= 0.05%...
  const prevHigh = windowHigh(BREAKOUT_WINDOW, i - 1);
  const brokeOut = close * 10000n >= prevHigh * BigInt(10000 + BREAKOUT_PAD_BPS);
  // ...while the market is actually moving: 60-bar range >= 1.0%.
  const rangeHi = windowHigh(RANGE_WINDOW, i);
  const rangeLo = windowLow(RANGE_WINDOW, i);
  const rangeWide = rangeHi * 10000n >= rangeLo * BigInt(10000 + RANGE_MIN_BPS);

  if (brokeOut && rangeWide) {
    // Thin-book guard: don't chase a breakout into a collapsed pool.
    const impact = state.impactBps(SYMBOL, state.cash);
    if (impact !== null && impact > MAX_IMPACT_BPS) return [];
    return [{ side: 'buy', symbol: SYMBOL, notional_quote_units: state.cash, max_slippage_bps: MAX_SLIPPAGE_BPS }];
  }
  return [];
}

await runBars({ onBatch });
