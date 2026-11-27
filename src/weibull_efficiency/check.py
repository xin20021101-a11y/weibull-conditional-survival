"""Compare computed tables and resampling results with the study reference values."""

import argparse
import csv
import gzip
import json
from functools import lru_cache
from math import isclose
from pathlib import Path


@lru_cache(maxsize=None)
def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def select_row(rows, selector):
    def matches(row):
        for key, expected in selector.items():
            value = row[key] if isinstance(expected, str) else float(row[key])
            if value != expected:
                return False
        return True
    (match,) = [row for row in rows if matches(row)]
    return match


def check_tables(results, reference):
    tests = read_rows(reference / "reported_values.csv")
    for test in tests:
        path = results / test["file"]
        if path.suffix == ".json":
            value = json.loads(path.read_text(encoding="utf-8"))
            for key in test["quantity"].split("/"):
                value = value[key]
        else:
            row = select_row(read_rows(path), json.loads(test["row"]))
            value = row[test["quantity"]]
        printed = test["reported"]
        scaled = float(value) * float(test["multiplier"])
        digits = len(printed.partition(".")[2])
        if f"{scaled:.{digits}f}" != printed:
            raise ValueError(f"{path.name} {test['row']} {test['quantity']}: expected {printed}, got {scaled}.")
    p = select_row(read_rows(results / "table3.csv"), {"setting": "P"})
    if p["all_label_shares_favour_J"].lower() != "true":
        raise ValueError("Table 3: expected J to be favoured for every admissible price at P.")
    return len(tests)


def compare_summary(observed, expected, name):
    if isinstance(expected, dict):
        if expected.keys() != observed.keys():
            raise ValueError(f"{name}: summary fields differ.")
        for key, value in expected.items():
            compare_summary(observed[key], value, f"{name}/{key}")
    elif isinstance(expected, int):
        if observed != expected:
            raise ValueError(f"{name}: expected {expected}, got {observed}.")
    elif not isclose(observed, expected, rel_tol=0, abs_tol=2e-8):
        raise ValueError(f"{name}: expected {expected}, got {observed}.")


def check_wilson_intervals(summary):
    """Compare with the percentage endpoints printed in Supplement S6.3."""
    intervals = summary["adverse_frequency_wilson95_pct"]
    budget = intervals["equal_expected_expenditure"]
    for label, interval, printed in (
        ("equal sample size", intervals["equal_sample_size"], ("1.78", "3.78")),
        ("zero overhead", budget["0"], ("0.02", "0.56")),
        ("5% overhead", budget["0.05"], ("0.34", "1.44")),
        ("10% overhead", budget["0.1"], ("11.89", "16.18")),
    ):
        endpoints = (f"{interval['lower']:.2f}", f"{interval['upper']:.2f}")
        if endpoints != printed:
            raise ValueError(f"S6.3 Wilson interval at {label}: expected {printed}, got {endpoints}.")


def check_draws(results, reference, table, keys):
    def by_key(rows):
        indexed = {tuple(float(row[key]) for key in keys): row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f"{table}: duplicate row key.")
        return indexed
    found = by_key(read_rows(results / f"{table}.csv"))
    expected = by_key(read_rows(reference / f"{table}.csv.gz"))
    if found.keys() != expected.keys():
        raise ValueError(f"{table}: row keys differ.")
    for key, ref in expected.items():
        actual = found[key]
        if actual.keys() != ref.keys():
            raise ValueError(f"{table}: column names differ.")
        for column, value in ref.items():
            if actual[column] == value:
                continue
            try:
                equal = isclose(float(actual[column]), float(value), rel_tol=0, abs_tol=2e-8)
            except ValueError:
                equal = False
            if not equal:
                raise ValueError(f"{table} {key}, {column}: expected {value}, got {actual[column]}.")
    return len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--reference", type=Path, default=Path("reference"))
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    count = check_tables(args.results, args.reference)
    print(f"{count} printed numbers and the Table 3 price condition agree.")
    if not args.tables_only:
        for table, keys in (("bootstrap_draws", ["draw"]), ("bootstrap_grid", ["draw", "cutoff", "h", "strength", "gamma"])):
            count = check_draws(args.results, args.reference, table, keys)
            print(f"{table}: {count} rows agree.")
        name = "bootstrap_summary.json"
        observed = json.loads((args.results / name).read_text(encoding="utf-8"))
        expected = json.loads((args.reference / name).read_text(encoding="utf-8"))
        compare_summary(observed, expected, name)
        check_wilson_intervals(observed)
        print("Bootstrap counts, four Wilson intervals and threshold percentiles agree.")


if __name__ == "__main__":
    main()
