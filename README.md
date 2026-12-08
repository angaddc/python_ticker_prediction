# Can past chart patterns predict where a stock goes next?

A Python experiment that downloads real stock prices, looks for moments in history that resemble today, and asks: *did the stock go up or down afterwards?* Then it checks, honestly, whether that actually works.

**The short answer: it doesn't.** And this README explains why that's still a useful result.

> ⚠️ This is a learning project, not financial advice. Nothing here should be used to make investment decisions.

---

## The idea in one paragraph

Weather forecasters sometimes use the *analog method*: find past days whose conditions looked like today's, and see what the weather did next. This project tries the same thing with stocks. For any stock, it describes today's "setup" (is the price rising? is it far above its usual level? is trading unusually busy? is the overall market healthy?), searches 10 years of history across 20 large companies for the 30 most similar setups, and checks how often the stock went up afterwards. If similar setups usually went up, the model says **UP**. If they usually went down, **DOWN**. If there's no clear pattern, **NEUTRAL**.

```mermaid
flowchart LR
    A[Download 10 years<br/>of daily prices] --> B[Describe each day<br/>with 10 measurements]
    B --> C[Find the 30 past days<br/>most similar to today]
    C --> D[What happened<br/>after those days?]
    D --> E{Clearly better or worse<br/>than a normal week?}
    E -->|better| F[UP]
    E -->|worse| G[DOWN]
    E -->|no clear difference| H[NEUTRAL]
```

---

## How it works (plain English)

**1. Measuring each day.** Every trading day is described with 10 numbers:

| Measurement | What it tells you |
|---|---|
| 1-week and 1-month price change | Is the stock on a run, or falling? |
| Price vs its 50-day and 200-day average | Is it above or below its usual trend? |
| RSI (Relative Strength Index) | Has it been rising or falling unusually hard lately? |
| Volatility | Has the price been calm or jumpy? |
| Trading volume vs normal | Are unusually many people buying or selling? |
| Performance vs the S&P 500 | Is it beating or lagging the overall market? |
| Distance from its 52-week high | Is it near its peak or well below it? |
| S&P 500 vs its 200-day average | Is the overall market in good shape? |

**2. Making stocks comparable.** A 3% daily move is normal for Tesla but unusual for Coca-Cola. So each measurement is converted into "how unusual is this *for this particular stock*", using only that stock's own past.

**3. Finding similar moments.** The model searches about 40,000 past stock-days (20 companies × 10 years) for the 30 closest matches to today. Some rules keep this fair:
- Matches from the **same stock** count as slightly more similar, then the **same sector**, then everything else.
- Only **one match per stock per 2-week window**, and **at most 3 matches from any 2-week window** across all stocks, so that one big event (like the March 2020 crash) can't be counted 30 times.
- Closer matches get more say in the result.

**4. Comparing to "normal".** Apple went up in about 58% of weeks over this period, simply because the market has generally risen. So "60% of similar setups went up" isn't impressive for Apple. The model only says UP or DOWN if similar setups did **at least 10 percentage points better or worse than that stock's normal rate**.

**5. Testing honestly.** The data is split by time:

| Period | Used for |
|---|---|
| 2016–2022 | History the model searches through |
| 2023–2024 | **Validation:** testing ideas and settings |
| 2025–2026 | **Test:** kept locked, never looked at |

When testing a day in 2023, the model can only use information that existed before that day, as if it were really running back then.

---

## The results

### Version 1: a machine-learning model (Apple only)

A standard machine-learning model trained on the same kind of measurements.

**Result:** right **51%** of the time. Just guessing "up" every week was right **56%** of the time. The model was worse than the simplest possible guess.

### Version 2: similar past setups (Apple's own history)

| Check | Result | Normal rate | Verdict |
|---|---|---|---|
| After UP calls, Apple rose | 61.9% | 60.8% | No real difference |
| After DOWN calls, Apple fell | 38.6% | 39.2% | Slightly worse than random |
| Average 5-day return after UP / DOWN calls | +0.69% / **+0.94%** | — | Backwards: "DOWN" weeks did *better* |

**Problem:** Apple's 10-year history didn't contain enough truly similar moments to learn from.

### Version 3: similar past setups, pooled across 20 stocks

To fix that, the search was widened to 20 large companies across every sector (Apple, Microsoft, Nvidia, Alphabet, Meta, Amazon, Tesla, Procter & Gamble, Coca-Cola, Walmart, Johnson & Johnson, UnitedHealth, Eli Lilly, JPMorgan, Visa, Exxon, Chevron, Caterpillar, NextEra Energy, Linde). That gave about 3,300 test predictions in 2023–2024.

| Check | Result | Normal rate | Verdict |
|---|---|---|---|
| After UP calls, the stock rose | 58.0% | 57.5% | No real difference |
| After DOWN calls, the stock fell | 40.4% | 42.5% | Slightly worse than random |
| Average 5-day return after UP / NEUTRAL / DOWN | +0.56% / +0.71% / +0.76% | — | No useful pattern |

### Version 3b: different questions

Maybe 5 days is too short, and maybe "up or down" is the wrong question, since a single stock's move is mostly just the whole market moving. So four versions were tested: 5 or 20 days ahead, and "will it rise?" vs "will it beat the S&P 500?"

| Days ahead | Question | UP calls vs normal | DOWN calls vs normal | Return after UP minus after DOWN |
|---|---|---|---|---|
| 5 | Will it rise? | +0.5 pts | −2.1 pts | −0.20% |
| 5 | Will it beat the S&P? | −3.0 pts | −4.2 pts | −0.43% |
| 20 | Will it rise? | −6.0 pts | −0.1 pts | −1.36% |
| 20 | Will it beat the S&P? | −4.5 pts | −2.3 pts | −1.47% |

For the model to be useful, every number in the last three columns would need to be clearly positive. **All of them were zero or negative.** In the 20-day versions, the model was consistently pointing the *wrong* way.

---

## What went wrong?

**1. Simple chart patterns in big stocks are already "used up".** Apple, Microsoft and the like are the most-watched, most-traded stocks in the world. Thousands of professional traders and computer programs look at exactly these signals (momentum, moving averages, RSI) every second. If a pattern reliably predicted a rise, people would buy as soon as it appeared, and the advantage would disappear. This idea is known as *market efficiency*, and these results are what it predicts.

**2. The past didn't behave like the future.** The model learned mostly from 2018–2022, which included the COVID crash and the 2022 bear market. In those years, stocks that had shot up quickly often fell back. In 2023–2024, stocks like Nvidia and Meta shot up and *kept going*. The model applied lessons from one kind of market to a very different one, which is why some versions ended up pointing the wrong way.

**3. Short-term moves are mostly noise.** Over a week, a stock's price is pushed around by news, earnings, interest rates and general mood, none of which show up in a price chart.

**4. Small edges are hard to see.** Even if a tiny real pattern exists, overlapping time windows and stocks moving together mean there's far less independent evidence than the number of predictions suggests.

### Why the test period was never used

The 2025–2026 data was kept locked on purpose. Once no version worked on the validation period, there was nothing worth testing. Using it anyway, or tweaking settings until validation looked good, would only produce a misleading result. It stays untouched for future ideas.

---

## What this project *does* show

- **How to test a prediction idea honestly:** time-based splits, no peeking at the future, and always comparing against a simple "normal rate" baseline. Many stock-prediction tutorials online skip these steps and report accuracy that wouldn't survive real use.
- **A negative result is still a result.** "This popular idea doesn't work, and here's the evidence" is useful to know before risking money on it.

## What's next

- **Predicting how much a stock will move rather than which direction.** Unlike direction, volatility is genuinely predictable: calm periods tend to follow calm periods. That's the next version.
- **Using information the chart doesn't contain,** such as earnings results and analyst forecasts.

---

## Running it yourself

You need Python 3.10+.

```bash
pip install -r requirements.txt

# Version 1: machine-learning model
python ml_predictor.py AAPL

# Version 2: similar setups, one stock's own history
python analog_predictor.py AAPL --report

# Version 3: similar setups, pooled across 20 stocks
python analog_pooled.py AAPL --report           # prediction + validation for one stock
python analog_pooled.py AAPL --report --all     # validation across all 20 stocks
python analog_pooled.py AAPL --horizon 20 --relative   # 20 days ahead, vs the S&P 500
python analog_pooled.py --compare               # the four-way comparison table above
```

Any ticker works; stocks outside the 20 are added to the pool automatically. Prices come from Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance) and are cached in `data_cache/` for the day. If you see *"possibly delisted; no price data found"*, Yahoo is temporarily limiting requests: wait 15–20 minutes and try again.

### Files

| File | What it is |
|---|---|
| `ml_predictor.py` | Version 1: machine-learning model, one stock |
| `analog_predictor.py` | Version 2: similar past setups, one stock's own history |
| `analog_pooled.py` | Version 3: similar past setups, pooled across 20 stocks, with horizon/relative options and the comparison mode |
| `requirements.txt` | Python packages needed |

All settings (feature weights, number of matches, the NEUTRAL band, the stock pool, date splits) are in the `CONFIG` and `UNIVERSE` blocks at the top of `analog_pooled.py`.

---

*Results above are from validation runs on data up to 7 December 2026. Re-running later will give slightly different numbers as new data arrives.*
