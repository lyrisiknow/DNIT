"""Check the archived ComInf tables without model weights or third-party packages."""
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

TABLES = Path(__file__).resolve().parent / "tables"


def read(name):
    with (TABLES / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_stats(name, group, n):
    rows = read(name)
    summary = read(name + "_summary")
    for row in summary:
        key = row.get("key", "accuracy")
        values = [float(r[key]) for r in rows if r[group] == row[group]]
        if len(values) != n:
            raise ValueError((name, row[group], len(values)))
        for stat, value in [("mean", mean(values)), ("sd", stdev(values))]:
            if not math.isclose(value, float(row[stat]), abs_tol=1e-12, rel_tol=1e-10):
                raise ValueError((name, key, stat, row[group]))
    print(name, len(rows), "rows verified")


def main():
    runs = read("ComInf_5000_manifest")
    groups = dict(labels=30, figure4=30, ratios=40, posterior=40, random=50, noise=3, scale=1)
    if Counter(r["group"] for r in runs) != groups or len({r["result"] for r in runs}) != 194:
        raise ValueError("Unexpected training groups or duplicate paths")
    if any(int(r["steps"]) != 5000 or not 0 < int(r["selected_step"]) <= 5000 for r in runs):
        raise ValueError("Invalid training or selection step")
    print("194 distinct training records verified")
    for suffix, group in [("ratios", "ratio"), ("seeds", "m"), ("edges", "method"),
                          ("recall", "method"), ("q1", "setting")]:
        check_stats("R3_1218_5000_" + suffix, group, 10)
    check_stats("R3_1218_mast", "m", 3)


if __name__ == "__main__":
    main()
