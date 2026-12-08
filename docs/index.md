# regimekit

Market-regime detection and probabilistic return forecasting: the finance application built on the
domain-neutral [`hsmmkit`](https://pypi.org/project/hsmmkit/) hidden-semi-Markov-model library.

`regimekit` adds the `trading` clock, the log-returns transform, market-data providers with a parquet cache and
snapshot replay, the GBM family, trading strategies and finance metrics, and the `fetch` command. Every generic
topic (model and engine mathematics, estimators, durations, topology, evaluation) is documented in the `hsmmkit`
docs.

Start with the [Install](guide/install.md) and [Quickstart](guide/quickstart.md) pages and the
[Examples](guide/examples.md); the [Architecture decisions](adr/index.md) explain why things are built the way they
are.
