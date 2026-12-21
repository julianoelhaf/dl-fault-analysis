"""Check the frozen numeric snapshot locally, using only the standard library."""
import csv
import hashlib
import math
import json
from pathlib import Path
import statistics
from collections import defaultdict

root = Path(__file__).resolve().parents[1] / "results"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    with (root / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(x, y, tol=1e-10):
    require(abs(float(x) - float(y)) <= tol, (x, y))


def index(rows, columns):
    out = {}
    for row in rows:
        key = tuple(row[c] for c in columns.split())
        require(key not in out, key)
        out[key] = row
    return out


def check(folds, summary, keys, partial=False):
    grouped = defaultdict(list)
    for row in folds:
        grouped[tuple(row[c] for c in keys.split())].append(row)
    expected = index(summary, keys)
    for key, group in grouped.items():
        ids = sorted(int(r["fold"]) for r in group)
        require(len(set(ids)) == len(ids) and set(ids) <= set(range(5)), key)
        if partial and len(ids) < 5:
            require(key not in expected, key)
            continue
        require(len(ids) == 5, key)
        aggregate = expected.pop(key)
        scores = [float(r["score"]) for r in group]
        sd = statistics.stdev if aggregate["ddof"] == "1" else statistics.pstdev
        close(statistics.mean(scores), aggregate["mean"])
        close(sd(scores), aggregate["sd"])
    require(not expected, list(expected))


for line in (root / "snapshot.sha256").read_text().splitlines():
    digest, path = line.split("  ", 1)
    data = (root / path).read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == digest, path)

# The main export is part of the numeric evidence, including unrounded means.
raw = root / "paper/main/raw"
summaries = {}
with (raw / "summaries.jsonl").open(encoding="utf-8") as stream:
    for line in stream:
        record = json.loads(line)
        run = record["run_id"]
        require(run not in summaries, run)
        summaries[run] = record["summary"]
keys = "task model window_ms"
past = index(read("historical/selection.csv"), keys)
now = index(read("harmonized/selection.csv"), keys)
require(len(past) == 180 and past.keys() == now.keys(), "DL grid")
for k, row in now.items():
    record = summaries[row["run_id"]]
    metric = row["metric"]
    factor = 100 if metric == "mae_pct" else 1
    source = "mae" if factor == 100 else metric
    for field, column in (("mean", "mean"), ("sd", "std")):
        close(row[field], factor * record["cv5_" + column + "/" + source])
changed = {k for k in past if past[k]["run_id"] != now[k]["run_id"]}
replacement = index(read("harmonized/replacements.csv"), keys)
require(len(changed) == 7 and changed == replacement.keys(), "replacement keys")
for k, row in replacement.items():
    require(row["original"] == past[k]["run_id"] and row["replacement"] == now[k]["run_id"], k)
check(read("harmonized/repeated_folds.csv"), [dict(now[k], ddof="1") for k in changed], keys)
for name, count in (("paired", 180), ("earlier_fli50", 30)):
    folds = read("supplementary/" + name + "_folds.csv")
    require(len(folds) == count, name)
    check(folds, read("supplementary/" + name + "_summary.csv"), "experiment task model ms mode metric")
    pairs = defaultdict(list)
    for r in folds:
        close(r["score"], r["recomputed"], 2e-8)
        pairs[r["task"], r["model"], r["ms"], r["fold"]].append(r)
    for k, pair in pairs.items():
        require(len(pair) == 2 and len({r["mode"] for r in pair}) == 2, k)
        require(pair[0]["split_sha256"] == pair[1]["split_sha256"], k)
print("Verified DL selections, replacement folds and separate control cohorts.")
