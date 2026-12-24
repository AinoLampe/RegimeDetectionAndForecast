# regimekit

Market-regime detection and probabilistic return forecasting: the finance application built on
[`hsmmkit`](https://pypi.org/project/hsmmkit/), a domain-neutral JAX library for hidden semi-Markov models.

`regimekit` adds what is specific to markets: the `trading` clock, the log-returns transform, market-data providers
(Yahoo!, Stooq, FRED, CBOE, Tiingo, local csv) with a parquet cache and snapshot replay, the GBM emission, trading
strategies and finance metrics, and the `fetch` command. Models, engines, estimators, inference, evaluation and
the model bundle come from `hsmmkit`.

```console
$ uv add regimekit            # pulls hsmmkit>=0.5,<0.6
$ regimekit validate-config config.yaml
$ regimekit fetch config.yaml && regimekit fit config.yaml
```

## The app

Training and prediction without the command line (a local web app, see `docs/guide/ui.md`):

```console
$ uv add "regimekit[ui,providers]"
$ regimekit ui
```

Forecasts are model output, not investment advice.

See `CLAUDE.md` for the working rules of this repository and `docs/` for the finance guide.
