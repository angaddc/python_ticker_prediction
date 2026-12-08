"""
stock_predictor.py - single-ticker up/down prediction from live Yahoo Finance prices.

Usage:
    python stock_predictor.py            # prompts for a ticker
    python stock_predictor.py AAPL       # or pass it directly
    python stock_predictor.py AAPL --horizon 10

Requires: pip install yfinance scikit-learn pandas numpy

How it works
------------
1. Downloads ~5 years of daily prices for the ticker (plus SPY as a market reference).
2. Builds a small set of technical "pattern" features: momentum, trend vs moving
   averages, RSI, MACD, volatility, volume surge, relative strength vs the market.
3. Labels each historical day 1 if the price was higher `horizon` trading days later.
4. Trains a gradient-boosted tree model and checks it walk-forward (train on the past,
   test on the next unseen block, roll forward) so the reported accuracy is honest.
5. Fits on all history, predicts on today's features, and writes a one-paragraph
   explanation from the signals that pushed the prediction most.
"""


import argparse
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore")

HORIZON_DEFAULT = 5          # trading days ahead to predict (5 = about one week)
HISTORY = "5y"
MARKET = "SPY"

FEATURE_LABELS = {
    "ret_5d": "1-week momentum",
    "ret_20d": "1-month momentum",
    "ret_60d": "3-month momentum",
    "px_vs_sma20": "price vs 20-day average",
    "px_vs_sma50": "price vs 50-day average",
    "px_vs_sma200": "price vs 200-day average",
    "rsi14": "RSI (14-day)",
    "macd_hist": "MACD histogram",
    "vol_20d": "20-day volatility",
    "vol_ratio": "volume vs 20-day average",
    "rel_strength_20d": "1-month performance vs S&P 500",
    "dist_52w_high": "distance from 52-week high",
}


# ----------------------------------------------------------------------------- data
def fetch_prices(ticker: str, period: str = HISTORY) -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No price data returned for '{ticker}'. Check the symbol.")
    df.index = df.index.tz_localize(None)
    return df[["Open", "High", "Low", "Close", "Volume"]]


def fetch_name(ticker: str) -> str:
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).info
        return info.get("shortName") or info.get("longName") or ticker
    except Exception:
        return ticker


# ------------------------------------------------------------------------- features
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build_features(px: pd.DataFrame, mkt: pd.DataFrame) -> pd.DataFrame:
    c, v = px["Close"], px["Volume"]
    f = pd.DataFrame(index=px.index)

    f["ret_5d"] = c.pct_change(5)
    f["ret_20d"] = c.pct_change(20)
    f["ret_60d"] = c.pct_change(60)
    f["px_vs_sma20"] = c / c.rolling(20).mean() - 1
    f["px_vs_sma50"] = c / c.rolling(50).mean() - 1
    f["px_vs_sma200"] = c / c.rolling(200).mean() - 1
    f["rsi14"] = rsi(c)
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9).mean()) / c   # scaled by price
    f["vol_20d"] = c.pct_change().rolling(20).std() * np.sqrt(252)
    f["vol_ratio"] = v / v.rolling(20).mean()
    mkt_ret20 = mkt["Close"].reindex(px.index).ffill().pct_change(20)
    f["rel_strength_20d"] = f["ret_20d"] - mkt_ret20
    f["dist_52w_high"] = c / c.rolling(252, min_periods=60).max() - 1
    return f


def build_target(close: pd.Series, horizon: int) -> pd.Series:
    fwd = close.shift(-horizon) / close - 1
    return (fwd > 0).astype(float).where(fwd.notna())


# ---------------------------------------------------------------------------- model
def make_model():
    # Shallow, heavily regularised trees: stock patterns are noisy, so keep it simple.
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200,
        min_samples_leaf=40, l2_regularization=1.0, random_state=42,
    )


def walk_forward_accuracy(X: pd.DataFrame, y: pd.Series, horizon: int, splits: int = 5):
    """Train on the past, test on the next unseen block. A `horizon`-day gap avoids
    leaking future prices into training labels."""
    tss = TimeSeriesSplit(n_splits=splits, gap=horizon)
    hits, n, base_hits = 0, 0, 0
    for tr, te in tss.split(X):
        m = make_model().fit(X.iloc[tr], y.iloc[tr])
        pred = m.predict(X.iloc[te])
        hits += (pred == y.iloc[te]).sum()
        # naive baseline: always predict whatever was more common in training
        base_hits += (y.iloc[te] == round(y.iloc[tr].mean())).sum()
        n += len(te)
    return hits / n, base_hits / n


def driver_contributions(model, X: pd.DataFrame, x_now: pd.DataFrame) -> pd.Series:
    """How much each feature moves today's probability: swap today's value for the
    historical median and measure the change. Positive = pushes towards 'up'."""
    p_now = model.predict_proba(x_now)[0, 1]
    med = X.median()
    out = {}
    for col in X.columns:
        x_alt = x_now.copy()
        x_alt[col] = med[col]
        out[col] = p_now - model.predict_proba(x_alt)[0, 1]
    return pd.Series(out).sort_values(key=np.abs, ascending=False)


# ------------------------------------------------------------------------ write-up
def describe(col: str, val: float) -> str:
    if col == "rsi14":
        tag = "overbought" if val > 70 else "oversold" if val < 30 else "neutral"
        return f"RSI at {val:.0f} ({tag})"
    if col == "vol_20d":
        return f"annualised volatility of {val:.0%}"
    if col == "vol_ratio":
        return f"volume running at {val:.1f}x its 20-day average"
    if col == "macd_hist":
        return f"MACD {'above' if val > 0 else 'below'} its signal line"
    if col == "dist_52w_high":
        return f"price {abs(val):.1%} below its 52-week high" if val < -0.001 else "price at its 52-week high"
    if col.startswith("px_vs_sma"):
        days = col.replace("px_vs_sma", "")
        return f"price {abs(val):.1%} {'above' if val > 0 else 'below'} its {days}-day average"
    if col == "rel_strength_20d":
        return f"{'out' if val > 0 else 'under'}performing the S&P 500 by {abs(val):.1%} over the past month"
    if col.startswith("ret_"):
        return f"{FEATURE_LABELS[col]} of {val:+.1%}"
    return f"{FEATURE_LABELS.get(col, col)} = {val:.3f}"


def write_up(name, ticker, direction, prob, horizon, acc, base, drivers, x_now) -> str:
    support = [c for c in drivers.index if np.sign(drivers[c]) == (1 if direction == "UP" else -1)][:3]
    against = [c for c in drivers.index if np.sign(drivers[c]) == (-1 if direction == "UP" else 1)][:1]
    conf = abs(prob - 0.5)
    strength = "a weak" if conf < 0.05 else "a moderate" if conf < 0.12 else "a fairly strong"

    s_txt = "; ".join(describe(c, x_now[c].iloc[0]) for c in support) or "no single dominant signal"
    para = (
        f"The model leans {direction} for {name} ({ticker}) over the next {horizon} trading days, "
        f"with {strength} signal ({max(prob, 1 - prob):.0%} probability). "
        f"The patterns pushing hardest in that direction are: {s_txt}. "
    )
    if against:
        c = against[0]
        para += f"Working the other way is {describe(c, x_now[c].iloc[0])}. "
    edge = acc - base
    para += (
        f"In walk-forward testing on past data this model was right {acc:.0%} of the time "
        f"versus {base:.0%} for simply guessing the more common outcome"
        + (f", an edge of {edge:+.0%}." if edge > 0.005 else ", so it shows no real edge on this stock.")
        + " Treat it as one input, not a trading signal."
    )
    return para


# ----------------------------------------------------------------------------- main
def predict(ticker: str, horizon: int = HORIZON_DEFAULT, px=None, mkt=None, name=None) -> dict:
    ticker = ticker.upper().strip()
    px = fetch_prices(ticker) if px is None else px
    mkt = fetch_prices(MARKET) if mkt is None else mkt
    name = name or fetch_name(ticker)

    feats = build_features(px, mkt)
    target = build_target(px["Close"], horizon)
    data = feats.join(target.rename("y")).dropna(subset=list(feats.columns))
    train = data.dropna(subset=["y"])
    X, y = train[feats.columns], train["y"]
    if len(X) < 300:
        raise ValueError(f"Not enough history for {ticker} ({len(X)} usable days).")

    acc, base = walk_forward_accuracy(X, y, horizon)
    model = make_model().fit(X, y)

    x_now = data[feats.columns].iloc[[-1]]
    prob_up = model.predict_proba(x_now)[0, 1]
    direction = "UP" if prob_up >= 0.5 else "DOWN"
    drivers = driver_contributions(model, X, x_now)

    return {
        "ticker": ticker, "name": name, "as_of": x_now.index[0].date(),
        "last_close": float(px["Close"].iloc[-1]), "horizon": horizon,
        "direction": direction, "prob_up": prob_up,
        "backtest_acc": acc, "baseline_acc": base,
        "summary": write_up(name, ticker, direction, prob_up, horizon, acc, base, drivers, x_now),
    }


def print_result(r: dict) -> None:
    arrow = "▲" if r["direction"] == "UP" else "▼"
    print()
    print(f"  {r['name']} ({r['ticker']})   last close {r['last_close']:.2f}   as of {r['as_of']}")
    print(f"  Prediction ({r['horizon']} trading days): {arrow} {r['direction']}   "
          f"P(up) = {r['prob_up']:.0%}")
    print(f"  Backtest accuracy {r['backtest_acc']:.0%}  vs  baseline {r['baseline_acc']:.0%}")
    print()
    print("  " + r["summary"])
    print()


def main():
    ap = argparse.ArgumentParser(description="Predict short-term stock direction.")
    ap.add_argument("ticker", nargs="?", help="e.g. AAPL")
    ap.add_argument("--horizon", type=int, default=HORIZON_DEFAULT, help="trading days ahead")
    args = ap.parse_args()
    ticker = args.ticker or input("Ticker: ")
    try:
        print_result(predict(ticker, args.horizon))
    except Exception as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()