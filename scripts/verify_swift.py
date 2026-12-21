"""Check SWIFT tables, restore GitHub release assets, and validate recorded trials."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/swift"
PARK = ROOT / "outputs/PARK"


# Values printed in the paper, in object order. Check the original precision before reporting means.
OBJECTS = ("coffee", "cracker", "mustard", "bleach", "pear")
TABLE_I = {
    240: [(63.94, 76.05, 8.17), (61.06, 71.03, 7.49), (51.75, 67.56, 22.64),
          (68.22, 79.14, 7.10), (96.83, 98.63, 1.34)],
    600: [(89.95, 91.66, 2.67), (96.10, 94.54, 2.11), (99.56, 98.86, 1.71),
          (97.79, 98.05, 1.67), (100.00, 99.76, 1.21)],
}
TABLE_II = [(188.56, 70.32, 58.57), (347.28, 86.37, 69.60), (104.97, 50.42, 49.02),
            (600.00, 98.05, 79.66), (40.98, 61.29, 35.46)]
TABLE_III = {"PARK-passive-mcc": (34.94, 45.66, 61.01), "PARK": (48.57, 68.36, 78.48)}
FIGURE_5B = {"no-reachability": (60.21, 71.95, 2157), "fk": (62.75, 76.38, 2214),
             "kde": (68.36, 78.48, 2560)}


def check_printed(actual, printed, label):
    rounded = tuple(round(float(v), 0 if isinstance(p, int) else 2) for v, p in zip(actual, printed, strict=True))
    check(rounded == printed, f"{label}: got {rounded}, paper reports {printed}")


def read(path):
    return json.loads(path.read_bytes())


def rows(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def check_file(path, expected):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    check(sha.hexdigest() == expected, f"SHA-256 mismatch: {path}")


def restore_assets(folder, archives):
    # PARK.prepare checks archive paths and refuses to replace differing files.
    sys.path.insert(0, str(ROOT))
    from PARK.prepare import restore

    original = read(DATA / "park-release.json")
    for name, sha in original.items():
        check_file(folder / name, sha)
    for entry in archives:
        check_file(folder / entry["file"], entry["sha256"])
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp).resolve()
        for name in original:
            with ZipFile(folder / name) as package:
                restore(package, tmp)
        for entry in read(ROOT / "PARK/archives.json")["archives"]:
            if entry["group"] == "comparison":
                continue
            path = tmp / entry["path"]
            check_file(path, entry["sha256"])
            with ZipFile(path) as package:
                restore(package, ROOT)
    for entry in archives:
        with ZipFile(folder / entry["file"]) as package:
            check(set(package.namelist()) == set(entry["files"]), entry["file"])
            restore(package, ROOT)


def cohort(items, method, seconds, seeds, field="seconds"):
    selected = [r for r in items if r["method"] == method and int(r[field]) == seconds]
    by_obj = {r["object"]: r for r in selected}
    check(len(selected) == 5 and set(by_obj) == set(seeds), f"Incomplete or duplicate {method}/{seconds}")
    for obj, row in by_obj.items():
        check(int(row["seed"]) == seeds[obj], f"Seed mismatch: {obj}/{method}")
    return by_obj


def compare(actual, expected, label):
    check(math.isclose(float(actual), float(expected), abs_tol=1e-7, rel_tol=0), label)


def verify_tables(check_traces):
    seeds = read(ROOT / "PARK/release.json")["seeds"]
    check(set(seeds) == set(OBJECTS), "Unexpected fixture set")
    provenance = read(DATA / "information-600s/provenance.json")
    check_file(DATA / "information-600s/curves.npz", provenance["curves_sha256"])
    if check_traces:
        for path, sha in provenance["source_files"].items():
            check_file(ROOT / path, sha)
    scores = rows("park/scores.csv")
    info = rows("park/information-summary.csv")
    matched = rows("aude/matched-motion.csv")
    for seconds in (240, 600):
        full = cohort(scores, "PARK", seconds, seeds)
        refs = cohort(info, "PARK", seconds, seeds)
        controls = cohort(matched, "AUDE", seconds, seeds, "budget_s")
        paired = cohort(matched, "PARK", seconds, seeds, "budget_s")
        for i, obj in enumerate(OBJECTS):
            actual = (full[obj][k] for k in ("c25_pct", "f5_pct", "surface_error_mm"))
            check_printed(actual, TABLE_I[seconds][i], f"Table I {obj}/{seconds}")
            if seconds == 600:
                check_printed((paired[obj]["scored_s"], 100 * float(paired[obj]["f5"]),
                               100 * float(controls[obj]["f5"])), TABLE_II[i], f"Table II {obj}")
        for obj, control in controls.items():
            partner = paired[obj]
            compare(partner["scored_s"], control["scored_s"], f"Unequal durations for {obj}")
            check(partner["initial_sha256"] == control["initial_sha256"], f"Initial state for {obj}")
            check(partner["trace_sha256"] == refs[obj]["trace_sha256"], f"PARK source for {obj}")
            if check_traces:
                trial = PARK / f"trials/{seconds}s/{obj}/seed-{seeds[obj]}/native"
                check_file(trial / "trace.npz", partner["trace_sha256"])
                check_file(trial / "global-plans.jsonl", partner["plan_sha256"])
                aude = ROOT / f"outputs/aude-leap-motion-clock/runs/{seconds}s/{obj}"
                check_file(aude / "trace.npz", control["trace_sha256"])
                check_file(aude / "plans.jsonl", control["plan_sha256"])
        c25 = mean(float(r["c25_pct"]) for r in full.values())
        f5 = mean(float(r["f5_pct"]) for r in full.values())
        print(f"Table I, {seconds} s: C25 {c25:.2f}%, F@5 {f5:.2f}%")
        if seconds == 600:
            for method, group in (("PARK", paired), ("AUDE", controls)):
                print(f"Table II, {method}: mean paired F@5 {100*mean(float(r['f5']) for r in group.values()):.2f}%")

    reference = cohort(info, "PARK", 240, seeds)
    unique = set()
    for group, stem, methods, metrics in (
        ("reachability", "main-240s", {"no-reachability": "q4/no-reachability", "fk": "q4/fk", "kde": ""},
         ("c25_pct", "f5_pct", "new_info_nat", "nat_per_s")),
        ("mcc", "240s", {"PARK-passive-mcc": "passive-mcc", "PARK": ""},
         ("qualified_ge2_pct", "c25_pct", "f5_pct")),
    ):
        def filename(kind):
            return f"{group}/{stem}-{kind}.csv" if group == "reachability" else f"{group}/{kind}-{stem}.csv"

        trials = rows(filename("trials"))
        averages = rows(filename("means"))
        check(len(trials) == 5 * len(methods) and len(averages) == len(methods), group)
        for method, subdir in methods.items():
            sample = cohort(trials, method, 240, seeds)
            avg = next(r for r in averages if r["method"] == method)
            for obj, r in sample.items():
                sha = r["trace_sha256"]
                if not subdir:
                    check(sha == reference[obj]["trace_sha256"], f"Wrong Table I trial for {obj}")
                else:
                    unique.add(sha)
                    check(sha != reference[obj]["trace_sha256"], f"Repeated control for {obj}")
                if check_traces:
                    path = PARK / subdir / f"trials/240s/{obj}/seed-{seeds[obj]}/native/trace.npz"
                    check_file(path, sha)
            for key in metrics:
                compare(mean(float(r[key]) for r in sample.values()), avg[key], f"{method} {key}")
            reported = TABLE_III if group == "mcc" else FIGURE_5B
            check_printed((avg[k] for k in metrics[:3]), reported[method], f"{group}/{method}")
            print(method, " ".join(f"{k}={float(avg[k]):.2f}" for k in metrics))
    check(len(unique) == 15, "Expected 15 independent control traces")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", type=Path, help="Folder containing the five SWIFT and three PARK release ZIPs")
    parser.add_argument("--recordings", action="store_true", help="Also verify the extracted files")
    args = parser.parse_args()
    archives = read(DATA / "archives.json")["archives"]
    if args.restore:
        restore_assets(args.restore, archives)
    recordings = args.recordings or bool(args.restore)
    if recordings:
        for archive in archives:
            for name, sha in archive["files"].items():
                check_file(ROOT / name, sha)
            print("Verified", archive["file"])
    verify_tables(recordings)


if __name__ == "__main__":
    main()
