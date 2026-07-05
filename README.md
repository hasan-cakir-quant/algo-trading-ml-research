# Algo Trading

A personal research workspace for **quantitative and machine-learning driven trading**
strategies on US equities and ETFs, built on top of
[Interactive Brokers](https://www.interactivebrokers.com/).

It pairs a small, reusable Python library (**`hcustom`**) with a collection of Jupyter
notebooks covering the full research loop: data collection → feature engineering →
model training & backtesting → pairs-trading studies → a live signal-generation pipeline.

> ⚠️ **Disclaimer** — This project is for **research and educational purposes only**.
> Nothing here is financial advice. Trading financial instruments carries substantial
> risk of loss. Use at your own risk.

---

## Highlights

- **Custom indicators** — a Fixed-Range Volume Profile (POC / Value Area / VAH / VAL)
  and swing Pivot High/Low detection.
- **Feature engineering** — resample intraday bars to a higher time frame, then derive
  per-bucket Volume Profile, VWAP, Chaikin Money Flow, volatility, returns, and
  autoregressive lag features.
- **ML signal models** — logistic-regression (and tree/boosting) classifiers with
  standard / power / custom rolling time-series scaling, walk-forward evaluation, and a
  probability-threshold cumulative-return backtest.
- **Deep learning** — LSTM experiments for sequence-based return prediction.
- **Pairs-trading research** — correlation studies on leveraged/inverse ETF pairs
  (e.g. QQQ↔TQQQ/SQQQ, VOO↔SSO/SH), including "double" models that combine both
  symbols' features.
- **Live pipeline** — pulls fresh IBKR data, scores each symbol against its saved
  model, and emails triggered signals.

---

## Architecture

The project follows a linear research-to-production flow. Reusable logic lives in the
**`hcustom`** library; notebooks and `live.py` orchestrate it. Data and model artifacts
(dashed stores) are git-ignored and regenerated locally.

```mermaid
flowchart TB
    subgraph SRC["📡 Data Source"]
        IBKR["Interactive Brokers<br/>TWS / IB Gateway"]
    end

    subgraph S1["1 · Data Collection"]
        DL["ibkr-historical-data-downloader<br/>ibkr-native-api-data-fetcher"]
        HD[["Historical CSVs<br/>(git-ignored)"]]
    end

    subgraph S2["2 · Feature Engineering & Modeling"]
        IND["hcustom_indicator<br/>volume_profile · pivot_high_low"]
        WR["hcustom_ml.data_wrangling<br/>resample · POC / VWAP / CMF · lags"]
        SCAL["hcustom_helper.custom_scaler<br/>rolling time-series scaling"]
        ML["hcustom_ml.ml_helper<br/>logistic regression · walk-forward backtest"]
        NB["Research notebooks<br/>classification · LSTM · pairs"]
        MODELS[["Trained models<br/>LiveModels/*.pkl (git-ignored)"]]
    end

    subgraph S3["3 · Live Signal Pipeline"]
        RUN["ml-tests/live.py<br/>load models → score symbols"]
        MAIL["hcustom_helper.email_helper<br/>Gmail SMTP"]
        ALERT["📧 Signal alert"]
    end

    IBKR -->|"hcustom_data"| DL --> HD
    HD --> IND --> WR --> SCAL --> ML --> NB --> MODELS
    MODELS --> RUN
    IBKR -. fresh bars .-> RUN
    RUN --> MAIL --> ALERT
```

---

## Repository structure

```
.
├── custom-libs/                                  # Installable Python package: "hcustom"
│   ├── setup.py
│   ├── hcustom_data/                             # Market-data access
│   │   ├── ibkr_historical_data.py               #   IBKR historical bars (ib_insync)
│   │   └── data_read.py                          #   CSV reader helper
│   ├── hcustom_indicator/                        # Technical indicators
│   │   ├── fixed_range_volume_profile.py         #   Volume Profile / POC / Value Area
│   │   └── pivot_high_low.py                     #   swing pivot detection
│   ├── hcustom_ml/                               # ML feature engineering & modeling
│   │   ├── data_wrangling.py                     #   resampling, POC/CMF/volatility, lagging
│   │   └── ml_helper.py                          #   logistic regression + cumulative-return backtest
│   └── hcustom_helper/                           # Utilities
│       ├── custom_scaler.py                      #   rolling time-series scaler
│       └── email_helper.py                       #   Gmail notification sender
│
│   # ── Research notebooks (repo root) ──
├── ibkr-historical-data-downloader.ipynb         # Bulk historical download (ib_insync)
├── ibkr-native-api-data-fetcher.ipynb            # Historical data via the native IB TWS API
├── logistic-regression-signal-research.ipynb     # Core Volume-Profile + logistic-regression research
├── intraday-direction-classification.ipynb       # Intraday → daily direction (LogReg + Gradient Boosting)
├── sma-features-direction-classifier.ipynb       # SMA-based features → price-direction classifier
├── volume-profile-intraday-aggregation.ipynb     # Volume Profile aggregation on intraday bars
├── price-feature-exploration.ipynb               # Quick price/feature exploration
├── lstm-return-prediction.ipynb                  # LSTM return prediction
│
├── lstm-test/
│   └── lstm-signal-model-investigation.ipynb     # LSTM architecture / training deep-dive
│
├── ml-tests/                                      # Model training / evaluation / live scoring
│   ├── classification-model-investigation.ipynb       # Step-by-step signal-model build & export
│   ├── classification-walk-forward-all-symbols.ipynb  # Walk-forward eval across all symbols
│   ├── per-symbol-model-training.ipynb                 # Train & persist the best model per symbol
│   ├── walk-forward-signal-export.ipynb               # Walk-forward signal generation/export
│   ├── live-signal-scoring.ipynb                      # Notebook version of the live scorer
│   ├── live.py                                        # Live signal runner (loads models, emails alerts)
│   └── notes.md                                       # Workflow notes
│
├── pair-ml/                                       # Pairs-trading correlation research
│   └── pair-investigation-*.ipynb                #   one notebook per ETF pair
│
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## The `hcustom` library

The reusable code lives in `custom-libs/` and installs as the `hcustom` package.

| Module | Purpose |
| --- | --- |
| `hcustom_data.ibkr_historical_data` | Connect to IB Gateway/TWS and fetch historical bars via `ib_insync`. |
| `hcustom_data.data_read` | Read a price-history CSV into a date-indexed DataFrame. |
| `hcustom_indicator.fixed_range_volume_profile` | Compute the Volume Profile, POC, and Value Area (VAH/VAL). |
| `hcustom_indicator.pivot_high_low` | Detect swing pivot highs/lows. |
| `hcustom_ml.data_wrangling` | Resample to a higher time frame; build POC/VWAP/CMF/volatility/return features and lagged columns. |
| `hcustom_ml.ml_helper` | Train a logistic-regression signal model and run a cumulative-return backtest. |
| `hcustom_helper.custom_scaler` | `CustomTimeSeriesScaler` — per-column log / rolling z-score transforms. |
| `hcustom_helper.email_helper` | Send an HTML signal notification via Gmail SMTP. |

Every module carries docstrings, and every notebook is annotated with markdown
sections and inline comments explaining the strategy logic.

---

## Getting started

1. **Clone & create an environment**

   ```bash
   git clone <your-repo-url>
   cd "Algo Trading"
   python -m venv .venv
   # Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   pip install -e custom-libs          # installs the hcustom package (editable)
   ```

2. **Interactive Brokers** — the data and live notebooks need a running
   [TWS or IB Gateway](https://www.interactivebrokers.com/en/trading/tws.php) with the
   API enabled. Defaults: host `127.0.0.1`, paper port `7497` (TWS) / `4001` (Gateway).

3. **Historical data** — price CSVs and trained models are **not** shipped with the repo
   (see below). Use `ibkr-historical-data-downloader.ipynb` or
   `ibkr-native-api-data-fetcher.ipynb` to build your own data set, then point the
   notebooks' path variables at it.

4. **Live signals** — `ml-tests/live.py` loads per-symbol models from a `LiveModels/`
   folder and emails triggered signals. Configure Gmail credentials first (see the
   Security note).

---

## Data & models are not included

To keep the repository lightweight and reproducible from source, these are git-ignored
and **excluded** from the public repo:

- Historical market data (`*.csv`)
- Trained models & scalers (`*.pkl`, `LiveModels/`)
- Result/report spreadsheets (`*.xlsx`)

Regenerate them by running the data-download and model-training notebooks. The notebooks
reference data with **relative** paths (e.g. `..\HistoricalDataLongerPeriod\...`), so
recreate a matching folder layout or adjust the path variables to your own.

---

## Security note

No secrets are committed. The Gmail notifier
(`custom-libs/hcustom_helper/email_helper.py`) ships with **empty** credential
placeholders — supply your own **Gmail App Password** at runtime, ideally via
environment variables, and never commit real credentials. Recipient emails and
machine-specific absolute paths have been genericized throughout the repo.

---

## License

Released under the [MIT License](LICENSE) — free to use, modify, and distribute with
attribution. See the `LICENSE` file for the full text.
