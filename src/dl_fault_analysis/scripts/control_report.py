"""Generate paired supplementary tables and vector figures from reviewed evidence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

_MODELS = {"inceptiontime": "InceptionTime", "gru": "GRU", "cnn_lstm": "CNN-LSTM"}
_BASE = {"FC": "mm", "FLI": "raw", "FL": "mm"}


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid evidence digest")


def summarize(records):
    """Require one pair per fold, 3 architectures, 2 widths and 3 tasks."""
    rows = []
    labels = {}
    for record in records:
        task, ms, j = (record[k] for k in ("task", "ms", "fold"))
        if task not in _BASE or type(j) is not int or j not in range(5) or ms not in (10, 50):
            raise ValueError("Invalid task, fold or window length")
        model = record["model"]
        suffix = "_regressor" if task == "FL" else "_classifier"
        if model not in [key + suffix for key in _MODELS]:
            raise ValueError("Unexpected model")
        mode = record["mode"]
        if mode not in ("std", _BASE[task]) or record["failed"] or record["missing"]:
            raise ValueError("Unverified control")
        score = record["score"]
        # Native receipts say f1_macro, archived pairs macro_f1. Both are macro F1.
        metrics = ("mae_fraction",) if task == "FL" else ("f1_macro", "macro_f1")
        if (record["metric"] not in metrics or not np.isfinite(score) or score < 0
                or (task != "FL" and score > 1)):
            raise ValueError("Invalid score")
        _digest(record["hashes"]["prediction"])
        if "label_hash" in record:
            _digest(record["label_hash"])
            if labels.setdefault(ms, record["label_hash"]) != record["label_hash"]:
                raise ValueError("Mixed label files")
        rows.append((task, ms, model.removesuffix(suffix), j, mode, score * (100 if task == "FL" else 1)))
    data = pd.DataFrame(rows, columns=["task", "ms", "model", "fold", "mode", "score"])
    keys = ["task", "ms", "model", "fold"]
    if len(data) != 180 or data.duplicated(keys + ["mode"]).any():
        raise ValueError("Expected 180 unique verified folds")
    pairs = data.pivot(index=keys, columns="mode", values="score").reset_index()
    pairs["baseline"] = pairs.pop("mm").fillna(pairs.pop("raw"))
    pairs["delta"] = pairs["std"] - pairs.baseline
    pairs["baseline_mode"] = pairs.task.map(_BASE)
    pairs["unit"] = np.where(pairs.task == "FL", "MAE_pct", "macro_F1")
    summary = pairs.groupby(keys[:3] + ["baseline_mode", "unit"])[
        ["baseline", "std", "delta"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    return pairs, summary.reset_index()


def load_records(audit, paired):
    if audit["version"] != 1:
        raise ValueError("Unsupported audit version")
    records = list(audit["records"])
    for r in records:
        if not r.get("label_hash"):
            raise ValueError("Missing label hash")
        for key in ("config", "split", "metrics", "prediction", "runner", "data"):
            _digest(r["hashes"][key])
    for group in paired:
        if group["version"] != 1 or not group["complete"] or group["ms"] != 10:
            raise ValueError("Expected complete 10 ms FLI pairs")
        for pair in group["pairs"]:
            for side, mode in (("left", "raw"), ("right", "std")):
                records.append(dict(task="FLI", model=group["model"], ms=10, mode=mode,
                                    fold=pair["fold"], score=pair[side], metric="macro_f1",
                                    hashes={"prediction": pair[side + "_sha256"]},
                                    failed=[], missing=[]))
    return records


def _render(table, output):
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    titles = {"FC": "Fault classification", "FLI": "Line identification", "FL": "Fault location"}
    with mpl.rc_context({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42}):
        fig = Figure(figsize=(8, 6), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(3, 2, sharex="row", sharey=True)
        for i, task in enumerate(titles):
            for col, ms in enumerate((10, 50)):
                ax = axes[i, col]
                frame = table[(table.task == task) & (table.ms == ms)].set_index("model").loc[list(_MODELS)]
                ys = np.arange(2, -1, -1)
                for name, shift, color, marker in (("baseline", .105, "#954316", "s"),
                                                   ("std", -.105, "#006569", "o")):
                    label = ("Raw" if task == "FLI" else "Min-max") if name == "baseline" else "Standardized"
                    ax.errorbar(frame[name + "_mean"], ys + shift, xerr=frame[name + "_std"],
                                fmt=marker, color=color, markersize=4, capsize=2, lw=1, label=label)
                ax.set_yticks(ys, list(_MODELS.values()))
                ax.set_ylim(-1.25, 2.5)
                ax.set_title(f"{titles[task]}   /   {ms} ms", loc="left", fontsize=10)
                ax.set_xlabel("MAE (% of line length)" if task == "FL" else "Macro F1")
                ax.grid(axis="x", color=".86", linewidth=.5)
                ax.spines[["top", "right"]].set_visible(False)
                ax.legend(loc="lower center", ncol=2, fontsize=8, frameon=False, handletextpad=.1)
        fig.savefig(output / "controls.pdf")
        fig.savefig(output / "controls.png", dpi=170)
    lines = [r"\begin{tabular}{llrrr}", r"\hline",
             r"Task & Model & ms & Baseline & Standardized \\", r"\hline"]
    for row in table.itertuples():
        digits = 3 if row.task == "FL" else 5
        a, b = [f"{v:.{digits}f} $\\pm$ {s:.{digits}f}" for v, s in
                [(row.baseline_mean, row.baseline_std), (row.std_mean, row.std_std)]]
        lines.append(f"{row.task} & {_MODELS[row.model]} & {row.ms} & {a} & {b}" + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    (output / "controls.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def native_records(folder):
    """Read output directories with complete receipts, checking saved artifacts."""
    records = []
    code = set()
    for path in sorted(folder.rglob("verified.json")):
        record = json.loads(path.read_bytes())
        j = record["fold"]
        if record["version"] != 1 or type(j) is not int or j not in range(5):
            raise ValueError("Invalid control receipt")
        files = {"config": "control.yaml", "metadata": "control.json",
                 "prediction": f"preds/fold{j}.parquet", "metrics": "cv5_fold_metrics.csv",
                 "split": f"splits/fold{j}_splits.json"}
        if record["mode"] == "std":
            files["scale"] = "scale.npz"
        for key, name in files.items():
            if sha256((path.parent / name).read_bytes()).hexdigest() != record["hashes"][key]:
                raise ValueError(f"Changed control artifact: {name}")
        code.add(tuple(record["hashes"][k] for k in ("runner", "data", "controls")))
        meta = json.loads((path.parent / "control.json").read_bytes())
        if meta["fold"] != j or meta["mode"] != record["mode"]:
            raise ValueError("Wrong preprocessing or fold")
        _digest(record["label_hash"])
        metrics = pd.read_csv(path.parent / files["metrics"])
        col = "test/mae" if record["task"] == "FL" else "test/f1_macro"
        if (len(metrics) != 1 or metrics.fold.iloc[0] != j
                or not np.isclose(metrics[col].iloc[0], record["score"], atol=1e-6, rtol=0)):
            raise ValueError("Inconsistent fold score")
        records.append(record)
    if len(code) != 1:
        raise ValueError("Expected one implementation version")
    return records


def generate(audit_path, pairs_path, output, runs=None):
    if runs is not None:
        if audit_path or pairs_path:
            raise ValueError("Choose native or archived inputs")
        records = native_records(runs)
        sources = {"records": json.dumps(records, sort_keys=True).encode()}
    elif audit_path and pairs_path:
        sources = {"audit": audit_path.read_bytes(), "pairs": pairs_path.read_bytes()}
        records = load_records(json.loads(sources["audit"]), json.loads(sources["pairs"]))
    else:
        raise ValueError("Supply --runs or both --pairs and --audit")
    pairs, summary = summarize(records)
    output.mkdir(parents=True, exist_ok=False)
    pairs.to_csv(output / "folds.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    _render(summary, output)
    manifest = dict(version=1, ddof=1, pairs=len(pairs), comparisons=len(summary),
                    inputs={k: sha256(v).hexdigest() for k, v in sources.items()},
                    files={p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("audit", "pairs", "runs", "output"):
        parser.add_argument("--" + key, type=Path, required=key == "output")
    args = parser.parse_args()
    generate(args.audit, args.pairs, args.output, args.runs)


if __name__ == "__main__":
    main()
