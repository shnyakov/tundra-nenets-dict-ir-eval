# Tundra Nenets Online Dictionary — Retrieval & Failure Diagnostics Evaluation Bundle

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25839590.svg)](https://doi.org/10.5281/zenodo.25839590)

Minimal PII-free, aggregate evaluation dataset and statistical analysis code accompanying the research study:
**"Failure Diagnostics and Hybrid Bilingual Retrieval with Controlled Abstention in a Low-Resource Online Dictionary"**
*(P. Y. Shnyakov, E. S. Kokanova, A. S. Epimakhova; Northern (Arctic) Federal University).*

- **Archived version (`v1.0.0`):** https://doi.org/10.5281/zenodo.25839590
- **Concept DOI (all versions):** https://doi.org/10.5281/zenodo.25838001
- **GitHub repository:** https://github.com/shnyakov/tundra-nenets-dict-ir-eval

## Contents
- `data/` — aggregate JSON results backing evaluation tables and figures:
  - `stats_v2.json`, `_числа_статьи.json` — diagnostics, Wilson CIs, consent comparison, editorial audit (`V_H`; editor usernames pseudonymized as `editor_01`–`editor_06`).
  - `stats_v4.json`, `stats_v4_audit.json` — development sample (`n = 300`), negation re-evaluation, category stats (raw query/entry strings redacted).
  - `eval_v45_addendum.json`, `eval_v52_revision.json` — clustered DiD, Horvitz–Thompson (`mMiniLM-L12`), Fisher language tests.
  - `eval_v53_bm25_giella.json`, `eval_v54_clean.json`, `_giella_stats_v54.json` — external *GiellaLT* (`lang-yrk`) orthographic recoding coverage and BM25 comparisons.
  - `iaa_linguist_40.json`, `iaa_linguist_35.json`, `eval_v55_ling35.json` — blind within-team verification aggregates, unified `m = 42` McNemar–Holm registry, paired bootstrap (`ΔU`, `ΔAURC@40%`).
  - `bench_rss_isolated_v4.json` — isolated CPU latency (`p95`) and peak RSS benchmarks.
  - `bge_m3_vs_minilm_e5_20261229_summary.json` — zero-shot offline encoder check (`n = 200` NN–RU raw lemmas, `n = 150` RU–RU synonyms) with 95% Wilson CIs.
  - `autocomplete_replay.json` — read-only local replay on synthetic normalization queries after autocomplete update.
  - `confirmed_bm25_giella_11_2026-12-30.json`, `eval_v597_11conf.json` — aggregate metrics and anonymized grades (`0/1/2`) for 11 primary-author confirmed ratings closing ungraded `BM25 (lemma)` and `BM25 (GiellaLT)` gaps on `K = 60` and `n = 79`.
- `scripts/` — statistical aggregation and hypothesis-testing code (`_расчёт_v45_дополнения.py`, `_расчёт_v52_ревизия.py`, `_расчёт_v55_ling35.py`, `_расчёт_v597_11conf.py`).

## Privacy & IP Exclusions
- **Aggregate-only:** raw user queries, dictionary entry/example text pairs, session IDs, user accounts, IP addresses, and personal data are excluded (in compliance with Russian Federal Law No. 152-FZ and CARE principles).
- **Pseudonymized metadata:** editor accounts and annotator identifiers are replaced with neutral labels (`editor_01`–`editor_06`, `linguist_coauthor`, `first_author`).
- **No internal morphological analyzer source code** is redistributed here; it is treated as a black-box component pending separate publication.
- Full dictionary headword/example exports are omitted pending separate licensing confirmation.

## License
- Data summaries (`data/`): **CC-BY-4.0**
- Scripts (`scripts/`): **MIT**
