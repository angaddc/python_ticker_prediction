"""
analog_predictor.py - "find similar past setups" stock direction model (single stock).

Usage:
    python analog_predictor.py AAPL                  # prediction + short validation summary
    python analog_predictor.py AAPL --report         # detailed validation report (use while tuning)
    python analog_predictor.py AAPL --report --test  # FINAL test-set report: run once, after tuning

Requires: pip install yfinance pandas numpy scipy

Method (all settings live in CONFIG below):
 1. Download 10 years of daily prices for the stock and SPY (S&P 500 ETF).
 2. Describe every day with 10 features (momentum, trend, RSI, volatility, volume,
    relative strength, 52-week range, S&P vs its 200-day average).
 3. Standardise each feature as a z-score against THIS stock's own history,
    using only data up to that day (expanding window).
 4. For the day being predicted, find past days with the smallest weighted
    distance; keep 30 matches, at most one per +/-10 trading-day window.
 5. Weight closer matches more, and compare the share that rose over the next
    5 days with the stock's normal up-rate (base rate).
 6. UP / DOWN if that share is 10+ points above / below the base rate, else NEUTRAL.

Data split (chronological):
    warm-up   : first ~1-2 years, only used to build the 200-day / 52-week features
    train     : until VAL_START          -> analog pool only
    validation: VAL_START  -> TEST_START -> tune weights / bonuses / band here
    test      : TEST_START -> today      -> locked; run once at the end
For any prediction day, matches come only from days at least `horizon` trading
days earlier, so every match's outcome was already known at the time.
"""

import argparse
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
    "horizon": 5,              # trading days ahead
    "k": 30,                   # number of matches
    "decluster": 10,           # +/- trading days blocked around each match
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

    # Pool bonuses as distance multipliers (only matter once several stocks are pooled)
    "same_stock_mult": 0.80,
    "same_sector_mult": 0.90,

    # Chronological split
    "val_start": "2023-01-01",
    "test_start": "2025-01-01",
}
FEATURES = list(CONFIG["weights"].keys())
CACHE_DIR = Path(__file__).with_name("data_cache")


# ============================================================================== DATA
def fetch_prices(ticker: str, period: str) -> pd.DataFrame:
    """Download daily prices with retries; cache to disk for the day to limit Yahoo calls."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"{ticker}_{period}_{date.today()}.csv"
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    import yfinance as yf
    for attempt in range(3):
        df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
        if not df.empty:
            df.index = df.index.tz_localize(None).normalize()
            df = df[["Open", "High", "Low", "Close", "Volume"]]
            df.to_csv(cache)
            return df
        time.sleep(3 * (attempt + 1))
    raise ValueError(f"No price data for '{ticker}' after 3 tries. "
                     "Check the symbol, or wait a few minutes if Yahoo is rate-limiting.")


def fetch_info(ticker: str) -> dict:
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"{ticker}_info.json"
    if cache.exists():
        return json.loads(cache.read_text())
    try:
        import yfinance as yf
        i = yf.Ticker(ticker).info
        info = {"name": i.get("shortName") or ticker, "sector": i.get("sector") or "Unknown"}
    except Exception:
        info = {"name": ticker, "sector": "Unknown"}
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
    f["vol_ratio"] = np.log(v / v.rolling(20).mean())          # log tames volume spikes
    m = mkt["Close"].reindex(px.index).ffill()
    f["rel_strength_20d"] = f["ret_20d"] - m.pct_change(20)
    f["dist_52w_high"] = c / c.rolling(252).max() - 1
    mc = mkt["Close"]
    f["spx_vs_sma200"] = (mc / mc.rolling(200).mean() - 1).reindex(px.index).ffill()
    return f


def zscore_expanding(s: pd.Series, min_periods: int) -> pd.Series:
    """z-score using only data up to each day (no look-ahead)."""
    mean = s.expanding(min_periods).mean()
    std = s.expanding(min_periods).std()
    return (s - mean) / std


def build_panel(ticker: str, sector: str, px: pd.DataFrame, mkt: pd.DataFrame, cfg=CONFIG):
    """One row per day: z-scored features, raw features, forward return, outcome."""
    h, mp = cfg["horizon"], cfg["z_min_periods"]
    raw = raw_features(px, mkt)

    z = pd.DataFrame(index=px.index)
    for col in FEATURES:
        if col == "spx_vs_sma200":      # standardised against the S&P's own history
            mc = mkt["Close"]
            mraw = mc / mc.rolling(200).mean() - 1
            z[col] = zscore_expanding(mraw, mp).reindex(px.index).ffill()
        else:                           # standardised against THIS stock's own history
            z[col] = zscore_expanding(raw[col], mp)

    fwd = px["Close"].shift(-h) / px["Close"] - 1
    panel = z.join(raw.add_prefix("raw_"))
    panel["fwd_ret"] = fwd
    panel["up"] = (fwd > 0).astype(float).where(fwd.notna())
    panel["ticker"] = ticker
    panel["sector"] = sector
    panel["day_idx"] = mkt.index.get_indexer(panel.index)    # common trading-day clock
    panel = panel[(panel["day_idx"] >= 0)].dropna(subset=FEATURES)
    panel.index.name = "date"
    return panel


# ============================================================================= MODEL
def wquantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(cw, q), len(x) - 1)])


class AnalogModel:
    def __init__(self, panel: pd.DataFrame, cfg=CONFIG):
        self.cfg = cfg
        self.panel = panel
        self.dates = panel.index.to_numpy()
        self.Z = panel[FEATURES].to_numpy()
        self.w = np.array([cfg["weights"][f] for f in FEATURES])
        self.day = panel["day_idx"].to_numpy()
        self.tick = panel["ticker"].to_numpy()
        self.sect = panel["sector"].to_numpy()
        self.fwd = panel["fwd_ret"].to_numpy()
        self.up = panel["up"].to_numpy()
        self.known = ~np.isnan(self.up)
        self.precedent_threshold = self._precedent_threshold()

    # -- distances to every eligible past day -----------------------------------------
    def _pool(self, day_q):
        return np.flatnonzero(self.known & (self.day <= day_q - self.cfg["horizon"]))

    def _distances(self, idx, z_q, ticker, sector):
        d = np.sqrt((((self.Z[idx] - z_q) ** 2) * self.w).sum(axis=1))
        mult = np.where(self.tick[idx] == ticker, self.cfg["same_stock_mult"],
                        np.where(self.sect[idx] == sector, self.cfg["same_sector_mult"], 1.0))
        return d * mult

    def _precedent_threshold(self):
        """Typical nearest-match distance in the train period; beyond its 95th pct = unusual."""
        train = np.flatnonzero(self.dates < np.datetime64(self.cfg["val_start"]))
        nearest = []
        for i in train[::5]:
            idx = self._pool(self.day[i])
            if len(idx) >= 250:
                nearest.append(self._distances(idx, self.Z[i], self.tick[i], self.sect[i]).min())
        return float(np.percentile(nearest, self.cfg["precedent_pct"])) if nearest else np.inf

    # -- one prediction ---------------------------------------------------------------
    def query(self, row: int) -> dict | None:
        cfg = self.cfg
        k, dc = cfg["k"], cfg["decluster"]
        ticker, sector = self.tick[row], self.sect[row]
        idx = self._pool(self.day[row])
        if len(idx) < k * 5:
            return None
        d = self._distances(idx, self.Z[row], ticker, sector)
        order = np.argsort(d)

        # pick the k closest, at most one per +/-dc trading-day window (per stock)
        chosen, blocked = [], {}
        for j in order:
            r = idx[j]
            t, dd = self.tick[r], self.day[r]
            if any(abs(dd - b) <= dc for b in blocked.get(t, ())):
                continue
            chosen.append((r, d[j]))
            blocked.setdefault(t, []).append(dd)
            if len(chosen) == k:
                break
        rows = np.array([c[0] for c in chosen])
        dist = np.array([c[1] for c in chosen])

        # closer matches weigh more: ~1.0 for the nearest, ~0.37 for the k-th
        wts = np.exp(-(dist / max(dist[-1], 1e-9)) ** 2)
        p_up = float((wts * self.up[rows]).sum() / wts.sum())
        rets = self.fwd[rows]

        own = idx[self.tick[idx] == ticker]
        base = float(self.up[own].mean())
        edge = p_up - base
        n_eff = wts.sum() ** 2 / (wts ** 2).sum()
        n = max(int(round(n_eff)), 1)
        pval = binomtest(int(round(p_up * n)), n, base).pvalue

        if edge >= cfg["band"]:
            call = "UP"
        elif edge <= -cfg["band"]:
            call = "DOWN"
        else:
            call = "NEUTRAL"
        strength = ("strong" if abs(edge) >= cfg["strong_edge"] and pval < cfg["strong_p"]
                    else "moderate") if call != "NEUTRAL" else "none"

        return {
            "date": pd.Timestamp(self.dates[row]), "call": call, "strength": strength,
            "p_up": p_up, "base": base, "edge": edge, "pval": pval, "n_eff": n_eff,
            "median": wquantile(rets, wts, 0.5),
            "q25": wquantile(rets, wts, 0.25), "q75": wquantile(rets, wts, 0.75),
            "nearest": float(dist[0]), "no_precedent": dist[0] > self.precedent_threshold,
            "matches": [(pd.Timestamp(self.dates[r]), self.tick[r], float(self.fwd[r]), float(x))
                        for r, x in zip(rows, dist)],
            "actual_up": self.up[row], "actual_ret": self.fwd[row],
        }

    # -- walk-forward evaluation over a date range ------------------------------------
    def evaluate(self, start, end=None) -> pd.DataFrame:
        mask = self.known & (self.dates >= np.datetime64(start))
        if end:
            mask &= self.dates < np.datetime64(end)
        out = [self.query(i) for i in np.flatnonzero(mask)]
        out = [o for o in out if o]
        return pd.DataFrame([{k: v for k, v in o.items() if k != "matches"} for o in out])


# ========================================================================= REPORTING
def summarise(ev: pd.DataFrame) -> dict:
    s = {"days": len(ev), "period_up_rate": ev["actual_up"].mean()}
    for c in ("UP", "DOWN", "NEUTRAL"):
        sub = ev[ev["call"] == c]
        s[f"n_{c}"] = len(sub)
        s[f"share_{c}"] = len(sub) / len(ev)
        s[f"avg_ret_{c}"] = sub["actual_ret"].mean() if len(sub) else np.nan
    up, dn = ev[ev["call"] == "UP"], ev[ev["call"] == "DOWN"]
    s["up_hit"] = up["actual_up"].mean() if len(up) else np.nan            # rose after UP
    s["down_hit"] = 1 - dn["actual_up"].mean() if len(dn) else np.nan      # fell after DOWN
    calls = ev[ev["call"] != "NEUTRAL"]
    correct = np.where(calls["call"] == "UP", calls["actual_up"], 1 - calls["actual_up"])
    s["call_acc"] = correct.mean() if len(calls) else np.nan
    # benchmark on the same days: always call the stock's usual direction
    bench = np.where(calls["base"] >= 0.5, calls["actual_up"], 1 - calls["actual_up"])
    s["bench_acc"] = bench.mean() if len(calls) else np.nan
    for lab in ("strong", "moderate"):
        sub = calls[calls["strength"] == lab]
        c = np.where(sub["call"] == "UP", sub["actual_up"], 1 - sub["actual_up"])
        s[f"acc_{lab}"], s[f"n_{lab}"] = (c.mean() if len(sub) else np.nan), len(sub)
    s["brier_model"] = ((ev["p_up"] - ev["actual_up"]) ** 2).mean()
    s["brier_base"] = ((ev["base"] - ev["actual_up"]) ** 2).mean()
    return s


def print_report(s: dict, label: str):
    pct = lambda x: "  n/a" if pd.isna(x) else f"{x:5.1%}"
    print(f"\n  ===== {label} ({s['days']} days) =====")
    print(f"  Calls      UP {s['n_UP']:4d} ({pct(s['share_UP'])})   DOWN {s['n_DOWN']:4d} "
          f"({pct(s['share_DOWN'])})   NEUTRAL {s['n_NEUTRAL']:4d} ({pct(s['share_NEUTRAL'])})")
    print(f"  After UP calls the stock rose    {pct(s['up_hit'])}   (all days in period: {pct(s['period_up_rate'])})")
    print(f"  After DOWN calls the stock fell  {pct(s['down_hit'])}   (all days in period: {pct(1 - s['period_up_rate'])})")
    print(f"  UP/DOWN call accuracy            {pct(s['call_acc'])}   vs always-usual-direction {pct(s['bench_acc'])}")
    print(f"    strong calls   {pct(s['acc_strong'])}  (n={s['n_strong']})")
    print(f"    moderate calls {pct(s['acc_moderate'])}  (n={s['n_moderate']})")
    print(f"  Avg 5-day return after   UP {s['avg_ret_UP']:+.2%}   NEUTRAL {s['avg_ret_NEUTRAL']:+.2%}"
          f"   DOWN {s['avg_ret_DOWN']:+.2%}" if s["days"] else "")
    print(f"  Brier score (lower = better)     model {s['brier_model']:.4f}  vs base rate {s['brier_base']:.4f}")
    print("  Note: consecutive days share overlapping 5-day windows, so treat small differences as noise.")


def describe_setup(raw: pd.Series) -> str:
    a = raw["raw_px_vs_sma50"]
    h = raw["raw_dist_52w_high"]
    rs = raw["raw_rel_strength_20d"]
    spx = raw["raw_spx_vs_sma200"]
    hi = "at its 52-week high" if h > -0.005 else f"{abs(h):.0%} below its 52-week high"
    return (f"trading {abs(a):.1%} {'above' if a >= 0 else 'below'} its 50-day average, "
            f"RSI {raw['raw_rsi14']:.0f}, {hi}, "
            f"{'out' if rs >= 0 else 'under'}performing the S&P 500 by {abs(rs):.1%} over the past month, "
            f"with the S&P itself {abs(spx):.1%} {'above' if spx >= 0 else 'below'} its 200-day average")


def write_up(name, ticker, r, raw_today, pool_start, val_s, cfg=CONFIG) -> str:
    h, k = cfg["horizon"], cfg["k"]
    closest = ", ".join(m[0].strftime("%b %Y") for m in r["matches"][:3])
    call_txt = {"UP": "leans UP", "DOWN": "leans DOWN", "NEUTRAL": "is NEUTRAL"}[r["call"]]
    txt = (f"The model {call_txt} on {name} ({ticker}) for the next {h} trading days. "
           f"Today the stock is {describe_setup(raw_today)}. "
           f"Among the {k} most similar setups in its own history since {pool_start:%Y}, "
           f"a weighted {r['p_up']:.0%} rose over the following {h} days "
           f"(median move {r['median']:+.1%}, typical range {r['q25']:+.1%} to {r['q75']:+.1%}), "
           f"against its normal up-rate of {r['base']:.0%}: an edge of {r['edge'] * 100:+.0f} points "
           f"(p = {r['pval']:.2f}). The closest matches were {closest}. ")
    if r["call"] == "NEUTRAL":
        txt += "That is within the normal range for this stock, so there is no meaningful lean. "
    else:
        txt += f"This is a {r['strength']} signal. "
    if r["no_precedent"]:
        txt += ("Caution: even the closest matches are unusually far from today's setup, "
                "so there is no close historical precedent. ")
    if val_s and not pd.isna(val_s["call_acc"]):
        txt += (f"On {cfg['val_start'][:4]}-{int(cfg['test_start'][:4]) - 1} validation data, "
                f"UP/DOWN calls were right {val_s['call_acc']:.0%} of the time vs "
                f"{val_s['bench_acc']:.0%} for always backing the stock's usual direction.")
    return txt


# ============================================================================== MAIN
def run(ticker, report=False, test=False, px=None, mkt=None, info=None, cfg=CONFIG):
    ticker = ticker.upper().strip()
    px = fetch_prices(ticker, cfg["history"]) if px is None else px
    mkt = fetch_prices(cfg["market"], cfg["history"]) if mkt is None else mkt
    info = fetch_info(ticker) if info is None else info

    panel = build_panel(ticker, info["sector"], px, mkt, cfg)
    model = AnalogModel(panel, cfg)

    val = model.evaluate(cfg["val_start"], cfg["test_start"])
    val_s = summarise(val) if len(val) else None

    today = model.query(len(panel) - 1)
    raw_today = panel.iloc[-1]
    pool_start = panel.index[0]

    arrow = {"UP": "▲", "DOWN": "▼", "NEUTRAL": "■"}[today["call"]]
    print(f"\n  {info['name']} ({ticker})   last close {px['Close'].iloc[-1]:.2f}   as of {panel.index[-1].date()}")
    print(f"  Prediction ({cfg['horizon']} trading days): {arrow} {today['call']}"
          f"   P(up) {today['p_up']:.0%} vs base {today['base']:.0%}  (edge {today['edge'] * 100:+.0f} pts)")
    print("\n  " + write_up(info["name"], ticker, today, raw_today, pool_start, val_s, cfg) + "\n")

    if report:
        print("  Top 10 matches (date, 5-day return after, distance):")
        for d, t, ret, dist in today["matches"][:10]:
            print(f"    {d.date()}  {t:6s} {ret:+6.1%}   {dist:.2f}")
        if val_s:
            print_report(val_s, f"VALIDATION {cfg['val_start']} to {cfg['test_start']}")
        if test:
            ev = model.evaluate(cfg["test_start"])
            if len(ev):
                print_report(summarise(ev), f"TEST {cfg['test_start']} onwards (final, do not tune on this)")
    return today


def main():
    ap = argparse.ArgumentParser(description="Analog (similar past setups) stock direction model.")
    ap.add_argument("ticker", nargs="?", help="e.g. AAPL")
    ap.add_argument("--report", action="store_true", help="show matches and validation report")
    ap.add_argument("--test", action="store_true", help="also score the locked test period")
    a = ap.parse_args()
    ticker = a.ticker or input("Ticker: ")
    try:
        run(ticker, report=a.report, test=a.test)
    except Exception as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
