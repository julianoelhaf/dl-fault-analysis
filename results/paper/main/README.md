# Main benchmark results (Tables 4-7)

Use tag `v1.0.0` for the published tables. The current tables include seven repeat runs. See [`PROVENANCE.md`](PROVENANCE.md) for exactly what is
raw vs. derived, the deduplication rule applied, coverage, and known gaps
(Table 3's parameter counts and the FL appendix's R^2/P90 columns are not
recoverable from this export).

- `raw/` -- the W&B export and offline repeats (`configs.jsonl`, `summaries.jsonl`,
  `runs.csv`, `history/`), with scalar history for W&B runs only.
- `table_y_<target>_main.{csv,tex}` / `table_y_<target>_appendix.{csv,tex}`
  -- derived tables (mean +/- std over 5 folds), regenerable from `raw/`
  with `src/dl_fault_analysis/evaluation/make_tables_wandb.py`
  (`WANDB_EXPORT_DIR=results/paper/main/raw`, no W&B account needed).

`y_fault_present` = Table 4 (FD), `y_fault_class` = Table 5 (FC),
`y_fault_line` = Table 6 (FLI), `y_fault_location` = Table 7 (FL).
