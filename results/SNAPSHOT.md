# Numeric snapshots

Run `python tools/verify_snapshot.py` from the source root to verify the
CSV hashes (LF line endings), fold arithmetic and cohort separation.

## Published and harmonized results

* `historical/v1.0.0/` preserves the primary tables from tag v1.0.0,
  commit f10b067c7b1a27bb67a6e667dea8d55737b5aba6. The displayed values
  retain the original rounding. The run index in historical/selection.csv
  uses the current complete-run selector restricted to the original run IDs.
* `harmonized/selection.csv` identifies 180 runs at
  60fe8292ac54bffa1d6a898b21434ef93322e746. Seven replacement runs and
  their 35 scores have separate tables. Compare run IDs to identify
  replacements. Changes in display precision alone do not imply a new fit.
  FD uses binary F1, FC and FLI macro F1, FL MAE in percent of line length.
  See [source export](paper/main/PROVENANCE.md) and
  [split limitations](../config/paper/splits/SPLIT_LIMITATION.md).

## Supplementary controls

The paired series comprises N3 (FLI raw), N3B (FLI standardized),
N6 FC and FL (window-wise MinMax versus standardized). The 180 scores
use frozen ML role assignments. The earlier 30 FLI scores at 50 ms
are archived separately. Never combine these cohorts. The raw FLI arm
differs from the MinMax arm in FC and FL.

Here MAE is a fraction of line length. Multiply by 100 for percentage
points. F1 is macro averaged. Summaries use sample SD over five folds.
The paired fold ID identifies the matching ML fold. source_fold is the
original run index within the split. Split hashes cover the compact JSON
array of sorted train, validation and test episode lists in that order.
Metric and prediction digests refer to the original CSV and Parquet
files in private storage. Recomputed scores use stored predictions and
labels, with an absolute tolerance of 2e-8 for numeric differences.
These are aggregate records. For new runs use the
[replay protocol](../docs/SUPPLEMENTARY_REPLAY.md).
