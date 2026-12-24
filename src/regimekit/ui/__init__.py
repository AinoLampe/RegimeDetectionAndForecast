"""The local web app of `regimekit` (ST-81, ADR-0029): extra `ui`, started with `regimekit ui`.

`workspace`, `form`, `store`, `jobs` and `worker` do not import Streamlit; only `app` and the `*_page`
modules do. The app calls the public API (`FinanceProject`, `FinanceConfig`) and holds no model code.
"""
