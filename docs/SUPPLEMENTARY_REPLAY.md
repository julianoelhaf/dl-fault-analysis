# Replaying supplementary preprocessing

These checks run separately from the paper defaults. Freeze the label file,
task mask, global row order and channel order before comparing models.

```python
from dl_fault_analysis.validation.frozen import frozen_folds, check_test_windows
from dl_fault_analysis.data.supplementary import window_transform

# rows contains the original window indices after task filtering.
episodes = sample_ids[rows]
roles = frozen_folds(split_path, episodes, expected_sha256=split_digest)[fold]
train, val, test = roles
check_test_windows(rows[test], targets[test], reference_rows, reference_targets)

transform = window_transform(
    "std", timesteps=windows.shape[1], archive=scaler_path,
    expected_sha256=scaler_digest, rows=rows, episodes=episodes,
    roles=roles, stats_dtype=operand_dtype,
)
sample = transform(windows[rows[test[0]]])
```

Use independent digests for the split and scaler. Split JSON uses keys 0 to 4
and lists train_groups, val_groups and test_groups. Split digests normalize
CRLF to LF. The scaler digest covers the exact NPZ bytes. Its train, val and
test indices refer to the filtered population. Its rows array maps back to
global indices. Mean and scale are float64 vectors in time-major order over
48 channels. The role checks establish which rows the archive declares.
Verifying the origin of the statistics also requires the producer evidence.

Set operand_dtype from the original transformation code. With float32 data,
scikit-learn 1.7.2 subtracts and divides by float64 statistics in place.
Versions 1.9.0 and 1.10.0 first cast those operands to float32. Both return float32
but can differ numerically. Use "float64" and "float32", respectively.
For N3B, N6-FC-std and N6-FL-std use `stats_dtype="float32"`.
The corresponding training controls estimate statistics on training rows
in blocks of 512 columns. They retain float64 statistics in `scale.npz`
and explicitly round the operands to float32 before subtraction and division.
The control receipt records this operand precision and the installed versions.
For the archived numerical environment install `.[control-replay]` on Python
3.12 with the required GridWaveforms wheel. This pins scikit-learn 1.9.0
and NumPy 2.4.6. Other versions may differ in the estimation of statistics.

If source precision is unknown, leave numerical identity unresolved.

For unscaled or per-window min-max controls use
`window_transform("raw", timesteps=T)` or `window_transform("mm", timesteps=T)`.
Apply each transform once to the original window, before any other scaling.

## Paired FLI scores (version 1)

Use `dl_fault_analysis.validation.paired.paired_fli(left, right, reference,
model=model_name, ms=10)` for the one-onset-window protocol. Each side
maps integer fold numbers to pairs of output directory and YAML configuration
path. Supply independent reference roles keyed by stringified fold number.
Confirm source versions and preprocessing variants before assigning sides.

The audit checks the recorded training settings, split membership and counts,
line encoding, event types and onset times (absolute difference below 1 us).
It recomputes macro F1 from the saved labels and predictions and records
prediction file hashes. The signed difference is right minus left. Means
and sample standard deviations across folds require all five pairs.
Retain these summaries separately from the original publication tables.

## Repeated windows and location targets

For FC, FLI or FL with one or more windows per episode, call
`dl_fault_analysis.validation.windows.audit_windows` separately for each run.

```python
record = audit_windows(
    output_dir, task="FL", fold=j, reference=reference[str(j)],
    labels=task_labels, targets=location_percent,
)
```

Select the task population from an independent label file in original order.
The saved idx_test values index that filtered population. FC uses all windows
and eleven class IDs. FLI uses onset windows and four line IDs. FL uses onset
windows and reference locations in percent, while the original saved FL values
and the returned MAE use fractions. Multiply the MAE by 100 for reporting as
percent of line length. Use the same frozen reference and label file on both
sides of a comparison. Check model, preprocessing and training settings
separately. Save returned digests alongside the configuration and source
version. Aggregate only after confirming complete, unique five-fold coverage.

## Training controls

Use the installed `dl_fault_analysis.scripts.run_dl_experiment` entry point.
The regular command without a control retains the original CV and per-window
min-max transformation. The supplementary profiles select fixed optimizer
settings, one fold, seed 42, batch size 256, 500 epochs at most and patience
15. Hyperparameter tuning and online tracking are disabled. The targets are
selected by profile. Model names take the suffix `_classifier` for FLI and FC
or `_regressor` for FL, preceded by `inceptiontime`, `gru` or `cnn_lstm`.

| Profiles | Task | Baseline | Comparison |
|---|---|---|---|
| N3, N3B | FLI | raw | standardized |
| N6-FC-mm, N6-FC-std | FC | min-max | standardized |
| N6-FL-mm, N6-FL-std | FL | min-max | standardized |

Before running any controls, check the installed DL wheel from the project root.

```sh
python tools/verify_release.py --control-splits ../ml-fault-analysis/src/ml_fault_analysis/config/paper/splits > control-check.json
```

This checks the three file digests and all five folds at 10 and 50 ms.
The check uses real episode IDs with synthetic window multiplicities.
Verify ordered rows and labels separately against the input windows.

Supply the directory containing the three frozen episode JSON files from
`ml-fault-analysis/src/ml_fault_analysis/config/paper/splits`. The loader
checks each expected digest. FLI uses the matched ML roles at both durations.
FC and FL use their respective archived roles. The common reference split
is a separate protocol. Point the dataset directory at the parent of the
PROTECT-90 materialized windows with recorded timestamps.

```sh
python -m dl_fault_analysis.scripts.run_dl_experiment \
  +control=N3B +control_fold=0 +control_splits=/path/to/splits \
  dataset.dataset_directory=/path/to/windows model.model_name=gru_classifier \
  window_extraction.window_length=0.05 +control_check=true
```

This checks inputs and fold coverage without training. For an intentional
training run set `+control_check=false`. Select one fold from 0 to 4 and
a duration of 0.01 or 0.05 seconds. Standardized runs materialize the task
population in float32 and use 512-column blocks. The largest FC input uses
about 12 GiB before loader and runtime overhead. Allow for worker copies
on platforms using process spawning. Only the training partition supplies
the scaler statistics. Raw and already standardized values bypass the
dataset's min-max transform.

Outputs are separated under `outputs/controls`. Use control.yaml for the
effective settings, including the fixed rates applied after Hydra composition.
The single-fold CSV is retained for compatibility. A verified.json receipt
requires agreement between the saved predictions, split and metrics. Keep
the scaler archive, configuration and source revision with the run.

## Generating tables and figures

After all 180 fold runs are available in a single tree, use an unused output path.

```sh
python -m dl_fault_analysis.scripts.control_report --runs outputs/controls --output reports/new
```

Alternatively use `--audit audit.json --pairs pairs.json` for independent
version 1 audit records and the three original 10 ms FLI summaries returned
by paired_fli (raw on the left). The audit object contains version 1 and
a records list for the other 150 folds, with task, model, mode, ms, fold,
score, metric, label_hash, hashes (config, split, metrics, prediction, runner,
data), and empty failed and missing lists. Archive mode consumes previously
checked evidence. Preserve the underlying files for an independent recheck.

The output includes per-fold and aggregate CSVs, a LaTeX table fragment,
a vector PDF, a PNG and SHA-256 digests. Points and table entries are means
over five folds. Whiskers and table spreads show sample SD. F1 is higher-is-better
and MAE is lower-is-better. Delta means standardized minus the task baseline.
Plot ranges are shared across durations within each task.
