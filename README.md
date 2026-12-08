# Identifying Counter-Strike 2 players by movement features

Code, feature specification, data registry and result tables for the article

> Kuzhii, Yu., & Furgala, Yu. (2026). *Identifying Counter-Strike 2 Players by
> Movement Features: Robustness to Match, Time and Hardware Changes.*
> Electronics and Information Technologies, 36 (under review).

The repository is published for peer review. Code comments and some table
headers are in Ukrainian; this README and the feature specification are in
English.

## What is here

| Path | Contents |
|---|---|
| `docs/FEATURES.md` | Specification of all 108 per-round features: families, definitions, units, constants, the 49 movement features and the 6 shooting and aiming features |
| `scripts/` | Full analysis pipeline (see below) |
| `collection/` | Collecting match lists from HLTV and verifying downloaded demo files against the registry |
| `data/registry/` | Registry of 128 professional tournament demo recordings (the article uses 123 of them) (HLTV match URL, map, date, patch, size, SHA-256), players and player-series sessions |
| `data/roster.csv`, `data/roles_manual.csv` | Player roles |
| `results/tables/` | Tables of the article, as produced by the pipeline (T1–T19) |
| `results/figures/` | Figures |
| `results/numbers*.json` | Every number quoted in the text, produced by the pipeline |
| `results/dataset/` | Cohort and coverage of the dataset |
| `results/threshold/` | First-bullet accuracy versus speed (Fig. 1) |
| `results/run_id.txt` | Run identifier, code version and feature-code hash of the published run |

## Pipeline

`scripts/run.py` is the single entry point; every stage is idempotent.

```
python scripts/run.py registry    # demo / player / session registry
python scripts/run.py featurize   # tick tables -> per-round features and events
python scripts/run.py dataset     # features + registry -> dataset and cohort
python scripts/run.py analyze     # analysis protocols
python scripts/build_tables.py    # article tables
python scripts/build_figures.py   # article figures
```

| Stage | Script |
|---|---|
| Demo parsing (demoparser2) to tick tables | `extract_ticks.py`, `parse_all.py` |
| Per-round features | `features.py` |
| Stop / peak event detector and event features | `events.py` |
| Signal validation, button calibration | `validate_signals.py`, `calibrate_buttons.py` |
| Identification (LDA with shrinkage, random forest), verification, ICC, learning curves | `analyze.py` |
| Cross-series and cross-match evaluation | `cross_match.py`, `acc_ci.py` |
| Feature-family ablation, random-subset comparison | `ablate_channel.py`, `review_checks.py` |
| Sample size justification | `sample_size.py` |
| First-bullet accuracy threshold | `movement_threshold.py` |
| Amateur experiment (Part II–III) | `probe_pair.py`, `build_probe_tables.py` |

Train and test data always come from different series (`StratifiedGroupKFold` /
`GroupKFold` grouped by series or match).

## Data

Demo recordings are not redistributed: they are published by HLTV.org. Every
recording used is listed in `data/registry/demos.csv` with its HLTV match URL
and SHA-256, so a downloaded file can be checked against the registry with
`collection/verify_restore.py`. HLTV may remove old demo recordings over time.

Steam IDs and nicknames in the registry belong to professional players and are
part of the public match records.

**Amateur experiment.** The two amateur participants (P1, P2) consented to the
use of their games. As stated in the article, their nicknames, account and
match identifiers and the venues are not published, so their recordings,
features and identities are not in this repository; the published tables
`T12`–`T15` use only the pseudonyms P1/P2, games G01–G15 and venues
"home / club A / club B". The scripts expect a private module
`scripts/probe_people.py`; `scripts/probe_people_example.py` shows its shape.
Lobby opponents from those games are likewise excluded from the registry.

## Environment

Python 3.9; see `requirements.txt` for exact versions.

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```
