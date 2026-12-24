# The app: training and prediction without the command line

`regimekit ui` starts a local web app for one user. It runs on your own computer, listens on `localhost`
only and sends no usage statistics. It offers the same computations as the command line: every number comes
from `FinanceProject`.

!!! warning
    Forecasts are model output, not investment advice. Data from Yahoo! Finance, Stooq, Tiingo, FRED and CBOE is
    subject to the providers' terms of use (see [Data providers and ToS](providers.md)).

## Install, start, stop

regimekit needs Python 3.13. The extra `ui` adds the app, `providers` the market-data sources:

```bash
uv venv --python 3.13
uv pip install "regimekit[ui,providers]"
regimekit ui
```

The browser opens at `http://localhost:8501`. Options:

```bash
regimekit ui --workspace D:\regimekit --port 8600
```

To stop the app, press **Quit** in the sidebar, or press Ctrl+C in the terminal. A running training or
prediction is stopped with it. Closing only the browser tab leaves the app running.

## The app folder

The default is `regimekit` in your home directory (`--workspace` changes it):

| Folder | Content |
|---|---|
| `models/` | saved models, one `<name>.rkmodel` folder each; the command line can use them |
| `data/` | uploaded CSV files, the provider cache, the files of models trained on CSV data (`data/models/<name>/`), job logs |
| `predictions/` | predictions you chose to save |

## API keys

FRED, Stooq and Tiingo read their keys from the environment variables `FRED_API_KEY`, `STOOQ_API_KEY` and
`TIINGO_API_KEY`. Set them before you start the app; the app never asks for them, stores them or logs them. The
sidebar shows which ones are set. In PowerShell:

```powershell
$env:FRED_API_KEY = "your key"      # this window only
setx FRED_API_KEY "your key"        # permanently; open a new window afterwards
regimekit ui
```

## Training

Training Mode has two pages. Fields marked `*` are required; everything else has a default.

1. **Model and data.** Number of regimes, return distribution (`gbm`, `student_t`, `ou`, `merton`), duration
   distribution (`negbin`, `geometric`, `lognormal`, `gamma`), starting values per regime (pre-filled, one value
   per regime separated by commas), price source, ticker symbols, start and end date, optional covariates and
   the forecast horizon.
2. **Technical settings.** Engine, optimizer, iterations, tolerances, restarts, seed, priors, forecast, backtest
   and trading-rule settings.

**Train model** (at the bottom of both pages) checks the entries and starts the fit in a separate process. You
see the log and the elapsed time, and can cancel. Only one job runs at a time; the sidebar shows it, with a
*Cancel job* button, also after you reload the page.

The results are computed on the training data (in sample): log-likelihood, AIC, BIC, ICL, convergence,
regimes, transition probabilities, parameters, data quality and charts. **Run backtest** refits the model
walk-forward and reports out-of-sample scores, PIT coverage, the trading rule and its equity curve; this takes
much longer than the fit.

**Save this model?** Give it a name and press *Yes, save*. An existing model is only replaced after you confirm.

### Settings the pages do not offer

Load a YAML configuration (see [Configuration reference](config.md)) under *Load or download the configuration*.
The fields are filled from it; all other settings are kept and used. You can download the current configuration
as YAML. Families without a form (for example mixtures or autoregressive emissions) and sources other than a
provider are rejected.

### Your own CSV files

Choose the price source `csv` and upload one file per symbol, named after it (`IDX.csv` for the symbol `IDX`):

```text
time,close,adj_close
2021-01-04,3000.0,3000.0
```

`adj_close` is needed only when *Adjusted prices* is ticked. A covariate from `csv` is one file named after its
series id, with the columns `time,value`. Dates are ISO format (`YYYY-MM-DD`).

## Prediction

**Get predictions** lists the saved models. Select one, several or all, then press **Start inference**. Nothing
else has to be entered: each model reads the latest data for its own tickers and covariates, decodes the current
regime and simulates the forecast with the settings it was saved with.

*Optional settings* override the horizon, the number of simulated paths and the last date of the data, and take
newer CSV files for models trained on CSV data (a file replaces the one of the same name for every selected
model that reads it).

For each model you get the current regime and its probability, the regime probabilities over the horizon and
the quantiles of the cumulative log-return; with several models also a comparison table. A model that fails is
reported and does not stop the others. A warning says when the preparation of the current data differs from the
one the model was trained with.

Nothing is stored unless you press **Save predictions** (into `predictions/<timestamp>/<model>/`, parquet, JSON
and CSV) or **Download (zip)**.

With the same data and seed the numbers are those of `regimekit forecast`:

```bash
regimekit forecast <app folder>/data/models/<name>/config.yaml --model <app folder>/models/<name>.rkmodel
```

(for a model trained on CSV data; a bundle's `config.resolved.yaml` works for provider data).

## Common errors

| Message | What to do |
|---|---|
| `the app needs the extra ui` | install `regimekit[ui,providers]` |
| `ProviderError ... API key` | set the environment variable named in the message and restart the app |
| `ProviderError`, no data | check the ticker symbol, the dates and your network |
| `upload the file(s) X.csv` | upload a CSV file for that symbol or series |
| `DataError`, too few observations | choose an earlier start date or a shorter first training window |
| `the optimizer did not converge` | raise the maximum iterations or the restarts |
| `another job is still running` | wait for it or press Cancel |
| port already in use | start with `--port 8600` |
