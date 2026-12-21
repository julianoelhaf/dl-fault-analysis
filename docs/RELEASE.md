# Verify a release locally

Use a fresh Python 3.12 environment and a clean source tree. Replace DIST
with the directory containing the verified GridWaveforms wheel. For a local check, use the
prepared release wheel alongside the source archive. Verify the file
digest against an independently supplied checksum. Keep each project's
build output in its own directory.

```bash
python -m pip install build
python -m build
python -m pip install DIST/gridwaveforms-0.3.0rc8-py3-none-any.whl dist/*.whl
python -m pip check
python tools/verify_release.py > release-check.json
python -m pip freeze --all > environment.txt
```

These commands use a POSIX shell. On Windows pass the exact wheel filename.
The verifier compares installed source and resource files against this tree,
normalizing CRLF to LF. It checks the citation version, GridWaveforms version
and reference folds. It requires no recordings, credentials or training.
Keep both output files with the wheel checksums and data manifest. Review
environment exports for local paths and private URLs before sharing.

Use PROTECT-90 v1.0.0 (DOI 10.5281/zenodo.21109169). The optional
`protect90-v1` split fixes the roles of 9,022 episodes across tasks and
window lengths. Retain the original protocols for historical experiments.
Matching episode roles alone does not establish identical input rows or
preprocessing.

## Validate the source distribution

Extract the source archive into a new directory. From its root, run
the following checks with the matching wheel installed.

~~~bash
python tools/verify_snapshot.py
python tools/verify_release.py
python -m dl_fault_analysis.scripts.run_dl_experiment --cfg job
~~~

The source distribution contains the tables and audit tools. The wheel
contains executable code and Hydra configurations. The checks above
require no training. The optional control check uses the archived ML
assignments supplied with the companion project:

~~~bash
python tools/verify_release.py --control-splits /path/to/ml-fault-analysis/src/ml_fault_analysis/config/paper/splits
~~~

The release workflow expects the verified wheel as an asset of the
GridWaveforms GitHub release `v0.3.0rc8`. Its URL and SHA-256 digest are
pinned in [requirements-github.txt](../requirements-github.txt).
Before releasing this package, check that the asset is downloadable and
matches the digest. If the asset changes, repeat the local installation and
data checks before updating the pin. The GitHub workflow installs this wheel
first, then resolves the remaining dependencies and the contract extra.

## Citation and result versions

Cite the software version used alongside the paper and the dataset.
The article DOI and the PROTECT-90 DOI identify different records.
The [snapshot inventory](../results/SNAPSHOT.md) separates the published
tables, seven replacement runs and supplementary controls. Use the
unrounded means in the harmonized selection for numerical comparisons.
The optional frozen assignments cannot recover all original EPSR folds.

## Experiment identity

Record the task population, window length, architecture, normalization,
training seed, split protocol, optimizer, batch size, stopping rule, CUDA
and device details. Keep resolved Hydra settings, folds, checkpoints,
predictions and fold metrics together. Compare ordered test rows, targets
and probabilities before comparing reductions. The current evaluation
weights a partial batch by its sample count. An unweighted average of
batch losses can differ even with identical predictions.

The global runner defaults to the legacy split procedure. Archived
supplementary comparisons can use verified assignment files as described
in [supplementary replay](SUPPLEMENTARY_REPLAY.md). These files do not
establish the exact episode mapping of every published experiment.
See [split provenance](../config/paper/splits/SPLIT_LIMITATION.md).
The source archive includes the curated paper results for offline checks.
Raw waveforms and trained checkpoints are separate inputs.

To inspect the installed configuration without starting a run, use
`python -m dl_fault_analysis.scripts.run_dl_experiment --cfg job`.
See [reproducibility notes](REPRODUCIBILITY.md) for experiment commands.
