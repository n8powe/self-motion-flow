"""Evaluate the pre-production BVH census on the reserved candidate ranges."""
import argparse
import csv
import json
from pathlib import Path

from audit import stats


def evaluate(root):
    results = {}
    for mode, count in (("fixed", 2000), ("fixation_weight", 500), ("train_weight", 500)):
        with (root / f"{mode}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if [int(r["index"]) for r in rows] != list(range(5000, 5000 + count)):
            raise ValueError(f"Incomplete or unordered {mode} census")
        if any(r["version"] != mode for r in rows):
            raise ValueError(f"Unexpected sampler in {mode} census")
        metrics = stats(rows)
        _, median, p90 = metrics["visible_positive_request_p10_median_p90"]
        metrics["passes"] = bool(metrics["acceptance"] >= .90 and metrics["count_KS"] < .05
                                 and median >= .05 and p90 >= .25)
        results[mode] = metrics
    (root / "gate.json").write_text(json.dumps(results, indent=2))
    return all(metrics["passes"] for metrics in results.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    raise SystemExit(0 if evaluate(parser.parse_args().root) else 1)
