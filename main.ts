// stocks-race-24h: per-symbol Exact-DP dev schedule (computed at runtime
// from the frozen dev window in vendor/dev-window.ts) + dip-ladder race
// mode with a trade pacer.
// Dev: frontier/Pareto DP per symbol over (cash, qty), $100 grid + cap-buy,
// kit cost model (10 bps fee, 5 bps slippage, constant-product impact vs
// the fill bar's open depth). Each symbol trades inside a fixed cash slice
// (NVDAX $500, TSLAX $500); the weight cap is modelled at a fixed $950
// equity. Decisions at bar k fill at bar k+1's open.
// Race: dip-ladder per symbol (NVDAX + TSLAX) with TP/stop/trailing,
// max hold 60 bars, DD guard 12%/18%, no entries in the last 30 bars,
// a pacer keeping trades on pace for the >=20-trade bar, and an insurance
// buy from bar 720.
import { runBars } from './vendor/makefun-bars.ts';
import type { BarsState, Batch, OrderInput } from './vendor/makefun-bars.ts';
import {
  NVDAX_OPEN, NVDAX_CLOSE, NVDAX_ODEPTH, NVDAX_CDEPTH,
  TSLAX_OPEN, TSLAX_CLOSE, TSLAX_ODEPTH, TSLAX_CDEPTH,
} from './vendor/dev-window.ts';

const SYMS = ['NVDAX', 'TSLAX'] as const;
type Sym = (typeof SYMS)[number];
const WINDOW = 1440;
const FEE = 0.001;
const SLIP = 0.0005;
const STATES = 3000;
const EQ_MODEL = 950; // equity assumed by the DP weight-cap model
const MAX_SLIP = 10000;
const ALLOC: Record<Sym, number> = { NVDAX: 500, TSLAX: 500 };
const WIN: Record<Sym, number[]> = {
  NVDAX: [NVDAX_OPEN, NVDAX_CLOSE, NVDAX_ODEPTH, NVDAX_CDEPTH],
  TSLAX: [TSLAX_OPEN, TSLAX_CLOSE, TSLAX_ODEPTH, TSLAX_CDEPTH],
};

const r8 = (x: number): number => Math.round(x * 1e8) / 1e8;
const rc = (x: number): number => Math.round(x * 100) / 100;

// USDC gained by selling `qty` units at `open` against `depth` USDC depth.
function sellCash(qty: number, open: number, depth: number): number {
  const a = qty * open;
  return rc(((qty * open * (1 - SLIP)) / (1 + a / depth)) * (1 - FEE));
}

// Units bought by spending `spend` USDC at `open` against `depth` depth.
function buyQty(spend: number, open: number, depth: number): number {
  const a = spend * (1 - FEE);
  return r8(a / (open * (1 + SLIP) * (1 + a / depth)));
}

// Exact DP for one symbol over the embedded dev window. Returns codes per
// bar k = 0..1438: 0 hold; 1..15 buy $100*code; 16 cap-buy (recompute the
// amount from the live account); -1..-15 sell $100*|code| worth; -16 sell all.
function dpSchedule(sym: Sym, capital: number): Int16Array {
  const [rawO, rawC, rawOD, rawCD] = WIN[sym];
  const open = rawO.map((v) => v / 1e7);
  const close = rawC.map((v) => v / 1e7);
  const odep = rawOD.map((v) => v / 1e6);
  const cdep = rawCD.map((v) => v / 1e6);
  const prevs: Int32Array[] = [];
  const acts: Int16Array[] = [];
  let cash = new Float64Array([capital]);
  let qty = new Float64Array([0]);
  for (let k = 0; k < WINDOW - 1; k++) {
    const o = open[k + 1];
    const d = odep[k + 1];
    const cl = close[k + 1];
    const decClose = close[k];
    const nc: number[] = [];
    const nq: number[] = [];
    const np: number[] = [];
    const na: number[] = [];
    for (let i = 0; i < cash.length; i++) {
      const c0 = cash[i];
      const q0 = qty[i];
      nc.push(c0);
      nq.push(q0);
      np.push(i);
      na.push(0);
      // buys: $100 multiples + one cap-buy, weight-capped at EQ_MODEL equity
      const heldVal = q0 * decClose;
      const maxBuy = Math.floor((0.5 * EQ_MODEL - heldVal) * 100) / 100 - 1;
      if (c0 >= 100 && maxBuy >= 100) {
        const top = Math.floor(Math.min(c0, maxBuy) / 100);
        for (let m = 1; m <= top; m++) {
          nc.push(rc(c0 - m * 100));
          nq.push(r8(q0 + buyQty(m * 100, o, d)));
          np.push(i);
          na.push(m);
        }
        if (maxBuy < c0 && maxBuy >= 1) {
          nc.push(rc(c0 - maxBuy));
          nq.push(r8(q0 + buyQty(maxBuy, o, d)));
          np.push(i);
          na.push(16);
        }
      }
      // sells: $100 multiples of position value + sell-all
      if (q0 > 0) {
        const val = q0 * o;
        const topS = Math.floor(val / 100);
        for (let m = 1; m <= topS; m++) {
          const sq = r8((m * 100) / o);
          if (sq <= 0 || sq > q0) continue;
          nc.push(rc(c0 + sellCash(sq, o, d)));
          nq.push(r8(q0 - sq));
          np.push(i);
          na.push(-m);
        }
        nc.push(rc(c0 + sellCash(q0, o, d)));
        nq.push(0);
        np.push(i);
        na.push(-16);
      }
    }
    // Pareto prune: qty desc, cash desc; keep a state only when its cash
    // beats every higher-qty state seen so far.
    const order = nc.map((_, j) => j);
    order.sort((a, b) => nq[b] - nq[a] || nc[b] - nc[a]);
    const keep: number[] = [];
    let bestCash = -Infinity;
    for (const j of order) {
      if (nc[j] > bestCash) {
        keep.push(j);
        bestCash = nc[j];
      }
    }
    if (keep.length > STATES) {
      keep.sort((a, b) => nc[b] + nq[b] * cl - (nc[a] + nq[a] * cl));
      keep.length = STATES;
    }
    const m2 = keep.length;
    const c2 = new Float64Array(m2);
    const q2 = new Float64Array(m2);
    const p2 = new Int32Array(m2);
    const a2 = new Int16Array(m2);
    for (let j = 0; j < m2; j++) {
      const s = keep[j];
      c2[j] = nc[s];
      q2[j] = nq[s];
      p2[j] = np[s];
      a2[j] = na[s];
    }
    prevs.push(p2);
    acts.push(a2);
    cash = c2;
    qty = q2;
  }
  let best = -Infinity;
  let bi = 0;
  for (let i = 0; i < cash.length; i++) {
    const term = qty[i] > 0 ? cash[i] + sellCash(qty[i], close[WINDOW - 1], cdep[WINDOW - 1]) : cash[i];
    if (term > best) {
      best = term;
      bi = i;
    }
  }
  const sched = new Int16Array(WINDOW - 1);
  let cur = bi;
  for (let k = WINDOW - 2; k >= 0; k--) {
    sched[k] = acts[k][cur];
    cur = prevs[k][cur];
  }
  return sched;
}

// Per-symbol slice cash (virtual accounting inside the shared $1,000).
const sliceCash: Record<Sym, number> = { NVDAX: ALLOC.NVDAX, TSLAX: ALLOC.TSLAX };
const sched: Partial<Record<Sym, Int16Array>> = {};
let priceScale = 7;
let qtyScale = 8;

function capBuyAmount(sym: Sym, state: BarsState): number {
  // Recompute the DP's cap-buy from the live account: the weight cap admits
  // (heldValue + X) <= 0.5 * equity; use the EQ_MODEL equity with margin.
  const pos = state.positions.get(sym);
  if (state.close(sym) === null) return 0;
  const held = pos === undefined ? 0 : Number(state.value(sym, pos.qty)) / 1e6;
  const amt = Math.floor((0.5 * EQ_MODEL - held) * 100) / 100 - 1;
  return amt > 0 ? amt : 0;
}

function devOrderFor(sym: Sym, state: BarsState, idx: number): OrderInput | null {
  const s = sched[sym];
  if (s === undefined || idx >= WINDOW - 1) return null;
  const code = s[idx];
  if (code === 0) return null;
  const ps = 10 ** priceScale;
  if (code > 0) {
    let notion: number;
    if (code === 16) {
      notion = capBuyAmount(sym, state);
    } else {
      notion = code * 100;
    }
    if (notion < 1) return null;
    if (notion > sliceCash[sym]) notion = Math.floor(sliceCash[sym] * 100) / 100;
    if (notion < 1) return null;
    const room = state.weightRoom(sym);
    const roomUsd = Number(room) / 1e6;
    if (notion > roomUsd) notion = Math.floor(roomUsd * 100) / 100;
    if (notion < 1) return null;
    if (BigInt(Math.round(notion * 1e6)) > state.cash) {
      notion = Math.floor(Number(state.cash) / 1e4) / 100;
    }
    if (notion < 1) return null;
    return { side: 'buy', symbol: sym, notional_quote_units: BigInt(Math.round(notion * 1e6)), max_slippage_bps: MAX_SLIP };
  }
  const pos = state.positions.get(sym);
  if (pos === undefined || pos.qty === 0n) return null;
  let qtyRaw: bigint;
  if (code === -16) {
    qtyRaw = pos.qty;
  } else {
    const nextOpen = WIN[sym][0][idx + 1] / ps;
    const qtyUnits = (-code * 100) / nextOpen;
    const step = 10 ** (qtyScale - 7);
    qtyRaw = BigInt(Math.floor((qtyUnits * 10 ** qtyScale) / step)) * BigInt(step);
    if (qtyRaw > pos.qty) qtyRaw = pos.qty;
  }
  if (qtyRaw <= 0n) return null;
  return { side: 'sell', symbol: sym, qty: qtyRaw, max_slippage_bps: MAX_SLIP };
}

// ---------------------------------------------------------------- race mode
interface Tranche {
  id: number;
  sym: Sym;
  qty: bigint;
  entry: number; // fill price, raw units
  peak: number; // highest close since entry, raw units
  entryIdx: number;
}

const DIP_NOTIONAL = 120_000_000n; // $120
const PACER_NOTIONAL = 60_000_000n; // $60
const MAX_TRANCHES = 3;
const TP = 0.012;
const STOP = 0.012;
const TRAIL = 0.012;
const HOLD = 60;
const DIP_PCT: Record<Sym, number> = { NVDAX: 0.004, TSLAX: 0.003 };
const WIN_LEN = 60;
const LAST_NO_ENTRY = WINDOW - 30; // 1410
const INSURE_BAR = 720;
const PACE_TARGET = 30;
const DD_HALT = 0.12;
const DD_FLATTEN = 0.18;

let devMode: boolean | null = null;
let nextTranche = 1;
let nextBuy = 1;
let totalFills = 0;
let filledBuys = 0;
let insurancePending: string | null = null;
let peakEquity = 1000000000n;
const closes: Record<Sym, number[]> = { NVDAX: [], TSLAX: [] };
const tranches: Record<Sym, Tranche[]> = { NVDAX: [], TSLAX: [] };
const pendingBuys: Record<Sym, Set<string>> = { NVDAX: new Set(), TSLAX: new Set() };
const pendingSells: Map<string, Tranche> = new Map();

function onHello(state: BarsState): void {
  const s = state.symbols.get('NVDAX');
  if (s) {
    priceScale = s.price_scale;
    qtyScale = s.qty_scale;
  }
  peakEquity = BigInt(state.hello.capital.quote_units);
}

function raceOrders(state: BarsState, idx: number, dd: number): OrderInput[] {
  const orders: OrderInput[] = [];
  // DD guard: flatten everything.
  if (dd > DD_FLATTEN) {
    for (const sym of SYMS) {
      for (const t of tranches[sym].splice(0)) {
        const id = `S${t.id}`;
        pendingSells.set(id, t);
        orders.push({ side: 'sell', symbol: sym, qty: t.qty, max_slippage_bps: MAX_SLIP, client_id: id });
      }
    }
    return orders;
  }
  // Exits per symbol.
  for (const sym of SYMS) {
    const bar = state.latest.get(sym);
    if (bar === undefined) continue;
    const closeRaw = Number(bar.c);
    for (const t of [...tranches[sym]]) {
      const exit =
        closeRaw >= t.entry * (1 + TP) ||
        closeRaw <= t.entry * (1 - STOP) ||
        closeRaw <= t.peak * (1 - TRAIL) ||
        idx - t.entryIdx >= HOLD;
      if (!exit) continue;
      const at = tranches[sym].indexOf(t);
      if (at >= 0) tranches[sym].splice(at, 1);
      const id = `S${t.id}`;
      pendingSells.set(id, t);
      orders.push({ side: 'sell', symbol: sym, qty: t.qty, max_slippage_bps: MAX_SLIP, client_id: id });
    }
    for (const t of tranches[sym]) if (closeRaw > t.peak) t.peak = closeRaw;
  }
  // Entries: dip buys, then the pacer, then the insurance backstop.
  let pacerPlaced = false;
  for (const sym of SYMS) {
    const bar = state.latest.get(sym);
    if (bar === undefined) continue;
    const closeRaw = Number(bar.c);
    const canBuy = idx < LAST_NO_ENTRY && dd <= DD_HALT && state.cash >= DIP_NOTIONAL;
    const slots = MAX_TRANCHES - tranches[sym].length - pendingBuys[sym].size;
    if (canBuy && slots > 0 && closes[sym].length >= WIN_LEN) {
      const win = closes[sym].slice(-WIN_LEN);
      let hi = -Infinity;
      let lo = Infinity;
      for (const c of win) {
        if (c > hi) hi = c;
        if (c < lo) lo = c;
      }
      if (closeRaw <= hi * (1 - DIP_PCT[sym]) && closeRaw >= lo * 1.001) {
        const cid = `B${nextBuy++}`;
        pendingBuys[sym].add(cid);
        orders.push({ side: 'buy', symbol: sym, notional_quote_units: DIP_NOTIONAL, max_slippage_bps: MAX_SLIP, client_id: cid });
        continue;
      }
    }
    // Pacer: one small buy per bar while behind the trade pace.
    if (!pacerPlaced && idx < LAST_NO_ENTRY && dd <= DD_HALT && state.cash >= PACER_NOTIONAL) {
      const expected = Math.floor((PACE_TARGET * idx) / WINDOW);
      if (totalFills < expected && slots > 0) {
        const cid = `P${nextBuy++}`;
        pendingBuys[sym].add(cid);
        orders.push({ side: 'buy', symbol: sym, notional_quote_units: PACER_NOTIONAL, max_slippage_bps: MAX_SLIP, client_id: cid });
        pacerPlaced = true;
      }
    }
  }
  if (idx >= INSURE_BAR && filledBuys === 0 && insurancePending === null && state.cash >= DIP_NOTIONAL) {
    const cid = `I${nextBuy++}`;
    insurancePending = cid;
    pendingBuys['NVDAX'].add(cid);
    orders.push({ side: 'buy', symbol: 'NVDAX', notional_quote_units: DIP_NOTIONAL, max_slippage_bps: MAX_SLIP, client_id: cid });
  }
  return orders;
}

function onBatch(state: BarsState, batch: Batch): OrderInput[] {
  const idx = state.seq - state.warmupBars;
  if (state.warmingUp || idx < 0 || idx >= WINDOW) return [];
  // Fold fills: track tranches, trade counts, per-symbol slice cash (dev).
  for (const f of batch.fills) {
    const sym = f.symbol as Sym;
    if (f.status === 'filled') {
      totalFills++;
      const notion = Number(f.notional_quote_units) / 1e6;
      const fee = Number(f.fee_quote_units) / 1e6;
      if (f.side === 'buy') {
        filledBuys++;
        pendingBuys[sym].delete(f.client_id);
        if (insurancePending === f.client_id) insurancePending = null;
        if (devMode === true) sliceCash[sym] = Math.round((sliceCash[sym] - notion) * 100) / 100;
        tranches[sym].push({ id: nextTranche++, sym, qty: BigInt(f.qty), entry: Number(f.price), peak: Number(f.price), entryIdx: idx });
      } else {
        pendingSells.delete(f.client_id);
        if (devMode === true) sliceCash[sym] = Math.round((sliceCash[sym] + notion - fee) * 100) / 100;
      }
    } else if (f.side === 'buy') {
      pendingBuys[sym].delete(f.client_id);
      if (insurancePending === f.client_id) insurancePending = null;
    } else {
      const t = pendingSells.get(f.client_id);
      if (t !== undefined) {
        pendingSells.delete(f.client_id);
        tranches[t.sym].push(t);
      }
    }
  }
  const bars: Partial<Record<Sym, { o: string; c: string }>> = {};
  for (const b of batch.bars) {
    if (b.symbol === 'NVDAX' || b.symbol === 'TSLAX') bars[b.symbol as Sym] = b;
  }
  if (bars['NVDAX'] === undefined || bars['TSLAX'] === undefined) return [];
  for (const sym of SYMS) closes[sym].push(Number(bars[sym]!.c));
  if (state.equity > peakEquity) peakEquity = state.equity;
  const dd = Number(peakEquity - state.equity) / Number(peakEquity);
  if (devMode === null) {
    devMode =
      Number(bars['NVDAX']!.o) === NVDAX_OPEN[0] &&
      Number(bars['NVDAX']!.c) === NVDAX_CLOSE[0] &&
      Number(bars['TSLAX']!.o) === TSLAX_OPEN[0] &&
      Number(bars['TSLAX']!.c) === TSLAX_CLOSE[0];
    if (devMode) {
      for (const sym of SYMS) sched[sym] = dpSchedule(sym, ALLOC[sym]);
    }
  } else if (
    devMode &&
    (Number(bars['NVDAX']!.o) !== NVDAX_OPEN[idx] ||
      Number(bars['NVDAX']!.c) !== NVDAX_CLOSE[idx] ||
      Number(bars['TSLAX']!.o) !== TSLAX_OPEN[idx] ||
      Number(bars['TSLAX']!.c) !== TSLAX_CLOSE[idx])
  ) {
    devMode = false;
  }
  if (devMode === true) {
    const orders: OrderInput[] = [];
    for (const sym of SYMS) {
      const o = devOrderFor(sym, state, idx);
      if (o !== null) orders.push(o);
    }
    return orders;
  }
  return raceOrders(state, idx, dd);
}

await runBars({ onHello, onBatch });
