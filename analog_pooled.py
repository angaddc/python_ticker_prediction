"""
analog_pooled.py - "find similar past setups" stock direction model, pooled across stocks.

Usage:
    python analog_pooled.py AAPL                    # prediction + short validation summary
    python analog_pooled.py AAPL --report           # matches + validation report for AAPL
    python analog_pooled.py AAPL --report --all     # validation across ALL pool stocks (use for tuning)
    python analog_pooled.py AAPL --report --test    # FINAL test-period report: run once, after tuning
    python analog_pooled.py AAPL --horizon 20 --relative   # 20 days ahead, beat/lag the S&P 500
    python analog_pooled.py --compare               # 5/20-day x absolute/relative, all stocks, side by side

Requires: pip install yfinance pandas numpy scipy

What changed from the single-stock version (analog_predictor.py)
 - Matches are searched across a pool of 20 large US stocks in every sector,
   not only the stock's own history (~20x more past setups to compare against).
 - Distance bonuses: same stock x0.80, same sector x0.90, other stocks x1.00
   (a smaller multiplier = treated as more similar).
 - Each stock is still standardised against its OWN history only.
 - Extra de-clustering across stocks: at most `max_per_window` matches from any
   +/-10-day window across the whole pool. Without this, a market-wide day
   (e.g. the March 2020 crash) can fill all 30 slots with different stocks on the
   same dates, which is really one event counted many times.
 - The base rate is still the stock's OWN normal up-rate.
 - Any ticker can be entered; if it's not in the pool it is added to it.

Data split (chronological):
    train     : until VAL_START          -> analog pool only
    validation: VAL_START  -> TEST_START -> tune weights / bonuses / band here
    test      : TEST_START -> today      -> locked; run once at the end
"""

import argparse
import copy
import json
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

warnings.filterwarnings("ignore")

# ============================================================================ CONFIG
CONFIG = {
    "history": "10y",
    "market": "SPY",
    "horizon": 5,              # trading days ahead            (--horizon)
    "relative": False,         # True = predict beating the S&P 500 (--relative)
    "k": 30,                   # number of matches
    "decluster": 10,           # +/- trading days blocked around each match (same stock)
    "max_per_window": 3,       # max matches from any +/-decluster window across ALL stocks
    "z_min_periods": 252,      # history needed before a z-score is valid
    "band": 0.10,              # UP/DOWN only if P(up) is this far from the base rate
    "strong_edge": 0.15,       # "strong" label needs this edge ...
    "strong_p": 0.10,          # ... and a p-value below this
    "precedent_pct": 95,       # nearest match beyond this percentile -> "no close precedent"

    # Feature weights (tunable on validation)
    "weights": {
        "ret_5d": 1.00,
        "ret_20d": 1.00,
        "px_vs_sma50": 1.00,
        "px_vs_sma200": 1.25,
        "rsi14": 1.00,
        "vol_20d": 0.75,
        "vol_ratio": 0.50,
        "rel_strength_20d": 1.00,
        "dist_52w_high": 0.75,
        "spx_vs_sma200": 1.50,
    },

    # Pool bonuses as distance multipliers (smaller = more similar)
    "same_stock_mult": 0.80,
    "same_sector_mult": 0.90,

    # Chronological split
    "val_start": "2023-01-01",
    "test_start": "2025-01-01",
}
FEATURES = list(CONFIG["weights"].keys())

# Pool: 20 large US stocks covering every major sector (Yahoo sector names)
UNIVERSE = {
    "AAPL": "Technology",            "MSFT": "Technology",            "NVDA": "Technology",
    "GOOGL": "Communication Services", "META": "Communication Services",
    "AMZN": "Consumer Cyclical",     "TSLA": "Consumer Cyclical",
    "PG": "Consumer Defensive",      "KO": "Consumer Defensive",      "WMT": "Consumer Defensive",
    "JNJ": "Healthcare",             "UNH": "Healthcare",             "LLY": "Healthcare",
    "JPM": "Financial Services",     "V": "Financial Services",
    "XOM": "Energy",                 "CVX": "Energy",
    "CAT": "Industrials",
    "NEE": "Utilities",
    "LIN": "Basic Materials",
}
CACHE_DIR = Path(__file__).with_name("data_cache")


# ============================================================================== DATA
def _cache_path(ticker, period):
    return CACHE_DIR / f"{ticker}_{period}_{date.today()}.csv"


def _clean(df):
    df = df.dropna(how="all")
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df[["Open", "High", "Low", "Close", "Volume"]]


def fetch_many(tickers, period) -> dict:
    """Prices for many tickers: today's cache first, then ONE batched Yahoo request
    for the rest, then single-ticker retries for anything still missing."""
    import yfinance as yf
    CACHE_DIR.mkdir(exist_ok=True)
    out, missing = {}, []
    for t in tickers:
        p = _cache_path(t, period)
        if p.exists():
            out[t] = pd.read_csv(p, index_col=0, parse_dates=True)
        else:
            missing.append(t)

    if missing:
        print(f"  Downloading {len(missing)} ticker(s) from Yahoo...")
        try:
            raw = yf.download(missing, period=period, auto_adjust=True, group_by="ticker",
                              threads=True, progress=False)
            for t in missing:
                try:
                    df = _clean(raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw)
                    if len(df):
                        out[t] = df
                        df.to_csv(_cache_path(t, period))
                except Exception:
                    pass
        except Exception:
            pass

    for t in [t for t in missing if t not in out]:     # retry stragglers one by one
        for attempt in range(3):
            df = yf.Ticker(t).history(period=period, auto_adjust=True)
            if not df.empty:
                out[t] = _clean(df)
                out[t].to_csv(_cache_path(t, period))
                break
            time.sleep(3 * (attempt + 1))
    return out


def fetch_info(ticker: str) -> dict:
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"{ticker}_info.json"
    if cache.exists():
        return json.loads(cache.read_text())
    try:
        import yfinance as yf
        i = yf.Ticker(ticker).info
        info = {"name": i.get("shortName") or ticker,
                "sector": UNIVERSE.get(ticker) or i.get("sector") or "Unknown"}
    except Exception:
        info = {"name": ticker, "sector": UNIVERSE.get(ticker, "Unknown")}
    cache.write_text(json.dumps(info))
    return info


# ========================================================================== FEATURES
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def raw_features(px: pd.DataFrame, mkt: pd.DataFrame) -> pd.DataFrame:
    c, v = px["Close"], px["Volume"]
    f = pd.DataFrame(index=px.index)
    f["ret_5d"] = c.pct_change(5)
    f["ret_20d"] = c.pct_change(20)
    f["px_vs_sma50"] = c / c.rolling(50).mean() - 1
    f["px_vs_sma200"] = c / c.rolling(200).mean() - 1
    f["rsi14"] = rsi(c)
    f["vol_20d"] = c.pct_change().rolling(20).std() * np.sqrt(252)
    f["vol_ratio"] = np.log((v / v.rolling(20).mean()).replace(0, np.nan))
    m = mkt["Close"].reindex(px.index).ffill()
    f["rel_strength_20d"] = f["ret_20d"] - m.pct_change(20)
    f["dist_52w_high"] = c / c.rolling(252).max() - 1
    mc = mkt["Close"]
    f["spx_vs_sma200"] = (mc / mc.rolling(200).mean() - 1).reindex(px.index).ffill()
    return f


def zscore_expanding(s: pd.Series, min_periods: int) -> pd.Series:
    """z-score using only data up to each day (no look-ahead)."""
    return (s - s.expanding(min_periods).mean()) / s.expanding(min_periods).std()


def build_panel(ticker, sector, px, mkt, cfg=CONFIG):
    """One row per day for one stock: z-scores (vs its own history), raw values, outcome."""
    h, mp = cfg["horizon"], cfg["z_min_periods"]
    raw = raw_features(px, mkt)
    mc = mkt["Close"]
    spx_z = zscore_expanding(mc / mc.rolling(200).mean() - 1, mp)

    z = pd.DataFrame(index=px.index)
    for col in FEATURES:
        z[col] = spx_z.reindex(px.index).ffill() if col == "spx_vs_sma200" \
            else zscore_expanding(raw[col], mp)

    fwd = px["Close"].shift(-h) / px["Close"] - 1
    if cfg["relative"]:                 # outcome = stock return minus S&P return, same dates
        mfwd = (mkt["Close"].shift(-h) / mkt["Close"] - 1).reindex(px.index)
        fwd = fwd - mfwd
    panel = z.join(raw.add_prefix("raw_"))
    panel["fwd_ret"] = fwd
    panel["up"] = (fwd > 0).astype(float).where(fwd.notna())
    panel["ticker"] = ticker
    panel["sector"] = sector
    panel["day_idx"] = mkt.index.get_indexer(panel.index)     # shared trading-day clock
    panel = panel[panel["day_idx"] >= 0].replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)
    panel.index.name = "date"
    return panel


def build_pool(prices: dict, mkt: pd.DataFrame, sectors: dict, cfg=CONFIG) -> pd.DataFrame:
    panels = [build_panel(t, sectors[t], px, mkt, cfg) for t, px in prices.items() if len(px) > 400]
    return pd.concat(panels).sort_values(["day_idx", "ticker"])


# ============================================================================= MODEL
def wquantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(cw, q), len(x) - 1)])


class AnalogModel:
    def __init__(self, pool: pd.DataFrame, cfg=CONFIG):
        self.cfg = cfg
        self.pool = pool
        self.dates = pool.index.to_numpy()
        self.Z = pool[FEATURES].to_numpy()
        self.w = np.array([cfg["weights"][f] for f in FEATURES])
        self.day = pool["day_idx"].to_numpy()
        self.tick = pool["ticker"].to_numpy()
        self.sect = pool["sector"].to_numpy()
        self.fwd = pool["fwd_ret"].to_numpy()
        self.up = pool["up"].to_numpy()
        self.known = ~np.isnan(self.up)
        self.precedent_threshold = self._precedent_threshold()

    def row_of(self, ticker, when=None):
        rows = np.flatnonzero(self.tick == ticker)
        if when is None:
            return rows[-1]
        return rows[np.searchsorted(self.dates[rows], np.datetime64(when))]

    def _pool_idx(self, day_q):
        return np.flatnonzero(self.known & (self.day <= day_q - self.cfg["horizon"]))

    def _distances(self, idx, z_q, ticker, sector):
        d = np.sqrt((((self.Z[idx] - z_q) ** 2) * self.w).sum(axis=1))
        mult = np.where(self.tick[idx] == ticker, self.cfg["same_stock_mult"],
                        np.where(self.sect[idx] == sector, self.cfg["same_sector_mult"], 1.0))
        return d * mult

    def _precedent_threshold(self):
        """Typical nearest-match distance in the train period; beyond its 95th pct = unusual."""
        train = np.flatnonzero(self.dates < np.datetime64(self.cfg["val_start"]))
        rng = np.random.default_rng(0)
        sample = rng.choice(train, size=min(400, len(train)), replace=False) if len(train) else []
        nearest = []
        for i in sample:
            idx = self._pool_idx(self.day[i])
            if len(idx) >= 1000:
                nearest.append(self._distances(idx, self.Z[i], self.tick[i], self.sect[i]).min())
        return float(np.percentile(nearest, self.cfg["precedent_pct"])) if nearest else np.inf

    # -- one prediction ---------------------------------------------------------------
    def query(self, row: int):
        cfg = self.cfg
        k, dc, cap = cfg["k"], cfg["decluster"], cfg["max_per_window"]
        ticker, sector = self.tick[row], self.sect[row]
        idx = self._pool_idx(self.day[row])
        own = idx[self.tick[idx] == ticker]
        if len(idx) < k * 5 or len(own) < 100:
            return None
        d = self._distances(idx, self.Z[row], ticker, sector)

        # only sort the closest few thousand candidates (much faster than a full sort)
        m = min(len(d), 4000)
        cand = np.argpartition(d, m - 1)[:m]
        cand = cand[np.argsort(d[cand])]

        chosen, per_stock, all_days = [], {}, []
        for j in cand:
            r = idx[j]
            t, dd = self.tick[r], self.day[r]
            if any(abs(dd - b) <= dc for b in per_stock.get(t, ())):
                continue                                    # same stock, same episode
            if sum(abs(dd - b) <= dc for b in all_days) >= cap:
                continue                                    # too many from this market window
            chosen.append((r, d[j]))
            per_stock.setdefault(t, []).append(dd)
            all_days.append(dd)
            if len(chosen) == k:
                break
        rows = np.array([c[0] for c in chosen])
        dist = np.array([c[1] for c in chosen])

        # closer matches weigh more: ~1.0 for the nearest, ~0.37 for the k-th
        wts = np.exp(-(dist / max(dist[-1], 1e-9)) ** 2)
        p_up = float((wts * self.up[rows]).sum() / wts.sum())
        rets = self.fwd[rows]

        base = float(self.up[own].mean())                  # the stock's OWN normal up-rate
        edge = p_up - base
        n_eff = wts.sum() ** 2 / (wts ** 2).sum()
        n = max(int(round(n_eff)), 1)
        pval = binomtest(int(round(p_up * n)), n, base).pvalue

        call = "UP" if edge >= cfg["band"] else "DOWN" if edge <= -cfg["band"] else "NEUTRAL"
        strength = ("strong" if abs(edge) >= cfg["strong_edge"] and pval < cfg["strong_p"]
                    else "moderate") if call != "NEUTRAL" else "none"

        return {
            "date": pd.Timestamp(self.dates[row]), "ticker": ticker, "call": call,
            "strength": strength, "p_up": p_up, "base": base, "edge": edge, "pval": pval,
            "n_eff": n_eff, "median": wquantile(rets, wts, 0.5),
            "q25": wquantile(rets, wts, 0.25), "q75": wquantile(rets, wts, 0.75),
            "nearest": float(dist[0]), "no_precedent": dist[0] > self.precedent_threshold,
            "n_same_stock": int((self.tick[rows] == ticker).sum()),
            "n_same_sector": int(((self.sect[rows] == sector) & (self.tick[rows] != ticker)).sum()),
            "matches": [(pd.Timestamp(self.dates[r]), self.tick[r], float(self.fwd[r]), float(x))
                        for r, x in zip(rows, dist)],
            "actual_up": self.up[row], "actual_ret": self.fwd[row],
        }

    # -- walk-forward evaluation ------------------------------------------------------
    def evaluate(self, start, end=None, tickers=None, step=1) -> pd.DataFrame:
        mask = self.known & (self.dates >= np.datetime64(start))
        if end:
            mask &= self.dates < np.datetime64(end)
        if tickers is not None:
            mask &= np.isin(self.tick, list(tickers))
        rows = np.flatnonzero(mask)
        out = []
        for n, i in enumerate(rows[::step]):
            if len(rows) > 2000 and n % 500 == 0:
                print(f"    evaluating... {n}/{len(rows[::step])}", end="\r")
            o = self.query(i)
            if o:
                out.append({k: v for k, v in o.items() if k != "matches"})
        return pd.DataFrame(out)


# ========================================================================= REPORTING
def summarise(ev: pd.DataFrame) -> dict:
    s = {"days": len(ev), "period_up_rate": ev["actual_up"].mean()}
    for c in ("UP", "DOWN", "NEUTRAL"):
        sub = ev[ev["call"] == c]
        s[f"n_{c}"], s[f"share_{c}"] = len(sub), len(sub) / len(ev)
        s[f"avg_ret_{c}"] = sub["actual_ret"].mean() if len(sub) else np.nan
    up, dn = ev[ev["call"] == "UP"], ev[ev["call"] == "DOWN"]
    s["up_hit"] = up["actual_up"].mean() if len(up) else np.nan
    s["down_hit"] = 1 - dn["actual_up"].mean() if len(dn) else np.nan
    calls = ev[ev["call"] != "NEUTRAL"]
    correct = np.where(calls["call"] == "UP", calls["actual_up"], 1 - calls["actual_up"])
    s["call_acc"] = correct.mean() if len(calls) else np.nan
    bench = np.where(calls["base"] >= 0.5, calls["actual_up"], 1 - calls["actual_up"])
    s["bench_acc"] = bench.mean() if len(calls) else np.nan
    for lab in ("strong", "moderate"):
        sub = calls[calls["strength"] == lab]
        c = np.where(sub["call"] == "UP", sub["actual_up"], 1 - sub["actual_up"])
        s[f"acc_{lab}"], s[f"n_{lab}"] = (c.mean() if len(sub) else np.nan), len(sub)
    s["brier_model"] = ((ev["p_up"] - ev["actual_up"]) ** 2).mean()
    s["brier_base"] = ((ev["base"] - ev["actual_up"]) ** 2).mean()
    s["avg_same_stock"] = ev["n_same_stock"].mean()
    s["avg_same_sector"] = ev["n_same_sector"].mean()
    return s


def words(cfg) -> dict:
    """Wording that changes between absolute (rise/fall) and relative (beat/lag S&P) mode."""
    h = cfg["horizon"]
    if cfg["relative"]:
        return {"rose": "beat the S&P 500", "fell": "lagged the S&P 500",
                "ret": f"{h}-day return vs S&P", "rate": "normal rate of beating the S&P",
                "move": "median excess return vs the S&P", "mode": "vs S&P 500"}
    return {"rose": "rose", "fell": "fell", "ret": f"{h}-day return", "rate": "normal up-rate",
            "move": "median move", "mode": "absolute"}


def print_report(s: dict, label: str, cfg=CONFIG):
    w = words(cfg)
    pct = lambda x: "  n/a" if pd.isna(x) else f"{x:5.1%}"
    ret = lambda x: "  n/a" if pd.isna(x) else f"{x:+.2%}"
    print(f"\n  ===== {label} ({s['days']} stock-days) =====")
    print(f"  Calls      UP {s['n_UP']:5d} ({pct(s['share_UP'])})   DOWN {s['n_DOWN']:5d} "
          f"({pct(s['share_DOWN'])})   NEUTRAL {s['n_NEUTRAL']:5d} ({pct(s['share_NEUTRAL'])})")
    print(f"  After UP calls the stock {w['rose']:<18s} {pct(s['up_hit'])}   (all days in period: {pct(s['period_up_rate'])})")
    print(f"  After DOWN calls the stock {w['fell']:<16s} {pct(s['down_hit'])}   (all days in period: {pct(1 - s['period_up_rate'])})")
    print(f"  UP/DOWN call accuracy            {pct(s['call_acc'])}   vs always-usual-direction {pct(s['bench_acc'])}")
    print(f"    strong calls   {pct(s['acc_strong'])}  (n={s['n_strong']})")
    print(f"    moderate calls {pct(s['acc_moderate'])}  (n={s['n_moderate']})")
    print(f"  Avg {w['ret']} after   UP {ret(s['avg_ret_UP'])}   NEUTRAL {ret(s['avg_ret_NEUTRAL'])}"
          f"   DOWN {ret(s['avg_ret_DOWN'])}")
    print(f"  Brier score (lower = better)     model {s['brier_model']:.4f}  vs base rate {s['brier_base']:.4f}")
    print(f"  Avg matches per prediction: {s['avg_same_stock']:.1f} same stock, "
          f"{s['avg_same_sector']:.1f} same sector, {cfg['k'] - s['avg_same_stock'] - s['avg_same_sector']:.1f} other")
    print(f"  Note: neighbouring days share overlapping {cfg['horizon']}-day windows, so treat small differences as noise.")


def describe_setup(raw: pd.Series) -> str:
    a, h = raw["raw_px_vs_sma50"], raw["raw_dist_52w_high"]
    rs, spx = raw["raw_rel_strength_20d"], raw["raw_spx_vs_sma200"]
    hi = "at its 52-week high" if h > -0.005 else f"{abs(h):.0%} below its 52-week high"
    return (f"trading {abs(a):.1%} {'above' if a >= 0 else 'below'} its 50-day average, "
            f"RSI {raw['raw_rsi14']:.0f}, {hi}, "
            f"{'out' if rs >= 0 else 'under'}performing the S&P 500 by {abs(rs):.1%} over the past month, "
            f"with the S&P itself {abs(spx):.1%} {'above' if spx >= 0 else 'below'} its 200-day average")


def write_up(name, ticker, r, raw_today, n_stocks, pool_start, val_s, cfg=CONFIG) -> str:
    h, k = cfg["horizon"], cfg["k"]
    w = words(cfg)
    closest = ", ".join(f"{m[1]} {m[0]:%b %Y}" for m in r["matches"][:3])
    call_txt = {"UP": "leans UP", "DOWN": "leans DOWN", "NEUTRAL": "is NEUTRAL"}[r["call"]]
    n_other = k - r["n_same_stock"] - r["n_same_sector"]
    target = " relative to the S&P 500" if cfg["relative"] else ""
    txt = (f"The model {call_txt} on {name} ({ticker}){target} for the next {h} trading days. "
           f"Today the stock is {describe_setup(raw_today)}. "
           f"Among the {k} most similar setups across {n_stocks} large US stocks since {pool_start:%Y} "
           f"({r['n_same_stock']} from {ticker} itself, {r['n_same_sector']} from its sector, {n_other} from others), "
           f"a weighted {r['p_up']:.0%} {w['rose']} over the following {h} days "
           f"({w['move']} {r['median']:+.1%}, typical range {r['q25']:+.1%} to {r['q75']:+.1%}), "
           f"against {ticker}'s {w['rate']} of {r['base']:.0%}: an edge of {r['edge'] * 100:+.0f} points "
           f"(p = {r['pval']:.2f}). The closest matches were {closest}. ")
    txt += ("That is within the normal range for this stock, so there is no meaningful lean. "
            if r["call"] == "NEUTRAL" else f"This is a {r['strength']} signal. ")
    if r["no_precedent"]:
        txt += ("Caution: even the closest matches are unusually far from today's setup, "
                "so there is no close historical precedent. ")
    if val_s and not pd.isna(val_s["call_acc"]):
        txt += (f"On {cfg['val_start'][:4]}-{int(cfg['test_start'][:4]) - 1} validation data, "
                f"UP/DOWN calls for {ticker} were right {val_s['call_acc']:.0%} of the time vs "
                f"{val_s['bench_acc']:.0%} for always backing its usual direction.")
    return txt


# ============================================================================== MAIN
def run(ticker, report=False, all_stocks=False, test=False, prices=None, mkt=None, info=None,
        cfg=CONFIG):
    ticker = ticker.upper().strip()
    info = fetch_info(ticker) if info is None else info
    sectors = dict(UNIVERSE)
    sectors[ticker] = info["sector"]                        # add the ticker if it's not in the pool

    if prices is None:
        prices = fetch_many(list(sectors) + [cfg["market"]], cfg["history"])
    if mkt is None:
        mkt = prices.pop(cfg["market"])
    if ticker not in prices:
        raise ValueError(f"No price data for '{ticker}'. Check the symbol.")
    sectors = {t: s for t, s in sectors.items() if t in prices}

    pool = build_pool(prices, mkt, sectors, cfg)
    model = AnalogModel(pool, cfg)
    n_stocks = pool["ticker"].nunique()

    val = model.evaluate(cfg["val_start"], cfg["test_start"], tickers=[ticker])
    val_s = summarise(val) if len(val) else None

    row = model.row_of(ticker)
    today = model.query(row)
    raw_today = pool.iloc[row]
    pool_start = pool.index.min()

    arrow = {"UP": "▲", "DOWN": "▼", "NEUTRAL": "■"}[today["call"]]
    print(f"\n  {info['name']} ({ticker})   last close {prices[ticker]['Close'].iloc[-1]:.2f}"
          f"   as of {raw_today.name.date()}   pool: {n_stocks} stocks, {len(pool):,} stock-days")
    print(f"  Prediction ({cfg['horizon']} trading days, {words(cfg)['mode']}): {arrow} {today['call']}"
          f"   P({'beat' if cfg['relative'] else 'up'}) {today['p_up']:.0%} vs base {today['base']:.0%}  (edge {today['edge'] * 100:+.0f} pts)")
    print("\n  " + write_up(info["name"], ticker, today, raw_today, n_stocks, pool_start, val_s, cfg) + "\n")

    if report:
        print(f"  Top 10 matches (date, stock, {words(cfg)['ret']} after, distance):")
        for d, t, r, dist in today["matches"][:10]:
            print(f"    {d.date()}  {t:6s} {r:+6.1%}   {dist:.2f}")
        if val_s:
            print_report(val_s, f"VALIDATION {ticker}  {cfg['val_start']} to {cfg['test_start']}", cfg)
        if all_stocks:
            print("\n  Evaluating every 3rd day for all pool stocks (takes a minute)...")
            ev = model.evaluate(cfg["val_start"], cfg["test_start"], step=3)
            print_report(summarise(ev), f"VALIDATION ALL {n_stocks} STOCKS", cfg)
        if test:
            ev = model.evaluate(cfg["test_start"], tickers=[ticker])
            if len(ev):
                print_report(summarise(ev), f"TEST {ticker} {cfg['test_start']} onwards (final, do not tune)", cfg)
            if all_stocks:
                ev = model.evaluate(cfg["test_start"], step=3)
                print_report(summarise(ev), f"TEST ALL {n_stocks} STOCKS (final, do not tune)", cfg)
    return today


def make_cfg(horizon=None, relative=None, base=CONFIG) -> dict:
    cfg = copy.deepcopy(base)
    if horizon is not None:
        cfg["horizon"] = horizon
    if relative is not None:
        cfg["relative"] = relative
    # outcomes of matches from the same stock must not overlap: block at least `horizon` days
    cfg["decluster"] = max(base["decluster"], cfg["horizon"])
    return cfg


def compare(combos=((5, False), (5, True), (20, False), (20, True)), prices=None, mkt=None,
            step=3, period="val"):
    """Validate every horizon/target combination across all pool stocks, side by side."""
    if prices is None:
        prices = fetch_many(list(UNIVERSE) + [CONFIG["market"]], CONFIG["history"])
    if mkt is None:
        mkt = prices.pop(CONFIG["market"])
    sectors = {t: s for t, s in UNIVERSE.items() if t in prices}
    rows = []
    for h, rel in combos:
        cfg = make_cfg(h, rel)
        print(f"  Running horizon {h}, {'vs S&P' if rel else 'absolute'}...")
        model = AnalogModel(build_pool({t: prices[t] for t in sectors}, mkt, sectors, cfg), cfg)
        if period == "val":
            ev = model.evaluate(cfg["val_start"], cfg["test_start"], step=step)
        else:
            ev = model.evaluate(cfg["test_start"], step=step)
        s = summarise(ev)
        rows.append({
            "horizon": h, "target": "vs S&P" if rel else "absolute", "days": s["days"],
            "UP/DOWN calls": 1 - s["share_NEUTRAL"],
            "UP lift": s["up_hit"] - s["period_up_rate"],
            "DOWN lift": s["down_hit"] - (1 - s["period_up_rate"]),
            "UP-DOWN return gap": s["avg_ret_UP"] - s["avg_ret_DOWN"],
            "strong acc": s["acc_strong"], "moderate acc": s["acc_moderate"],
            "Brier skill": 1 - s["brier_model"] / s["brier_base"],
        })
    df = pd.DataFrame(rows)
    fmt = {"UP/DOWN calls": "{:.0%}", "UP lift": "{:+.1%}", "DOWN lift": "{:+.1%}",
           "UP-DOWN return gap": "{:+.2%}", "strong acc": "{:.1%}", "moderate acc": "{:.1%}",
           "Brier skill": "{:+.3f}"}
    show = df.copy()
    for c, f in fmt.items():
        show[c] = show[c].map(lambda x: "n/a" if pd.isna(x) else f.format(x))
    label = "VALIDATION 2023-2024" if period == "val" else "TEST 2025 onwards (final)"
    print(f"\n  ===== COMPARISON, ALL {len(sectors)} STOCKS, {label} =====")
    print(show.to_string(index=False))
    print("""
  How to read it (a real edge needs ALL of these to be clearly positive):
    UP lift            - how much more often the stock rose/beat after UP calls than on an average day
    DOWN lift          - how much more often it fell/lagged after DOWN calls than on an average day
    UP-DOWN return gap - average return after UP calls minus after DOWN calls
    Brier skill        - above 0 means the probabilities beat just using the base rate
  Lifts of a point or two are within noise.""")
    return df


def main():
    ap = argparse.ArgumentParser(description="Pooled analog (similar past setups) stock model.")
    ap.add_argument("ticker", nargs="?", help="e.g. AAPL")
    ap.add_argument("--horizon", type=int, default=CONFIG["horizon"], help="trading days ahead (default 5)")
    ap.add_argument("--relative", action="store_true", help="predict beating/lagging the S&P 500")
    ap.add_argument("--report", action="store_true", help="show matches and validation report")
    ap.add_argument("--all", action="store_true", help="also validate across all pool stocks")
    ap.add_argument("--test", action="store_true", help="also score the locked test period")
    ap.add_argument("--compare", action="store_true",
                    help="validate 5/20-day x absolute/relative across all stocks, side by side")
    a = ap.parse_args()
    try:
        if a.compare:
            compare(period="test" if a.test else "val")
            return
        ticker = a.ticker or input("Ticker: ")
        run(ticker, report=a.report, all_stocks=a.all, test=a.test,
            cfg=make_cfg(a.horizon, a.relative))
    except Exception as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
