"""Partition an official training pool using confirmed session/video IDs only."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "slowfast/utils"))
from argaze_protocol import digest, units

SPECS = {
    "ego4d": ("ego4d_gaze_stride8.csv", 18, 2, 13843, 1467),
    "egteagaze": ("gaze_official.csv", 77, 9, 7413, 886),
}


def prepare(dataset, ids, root=ROOT):
    name, na, nb, ca, cb = SPECS[dataset]
    base = root / "data/splits" / dataset
    pool = base / ("train_" + name)
    holdout = set(Path(ids).read_text().split())
    with pool.open(newline="") as f:
        reader = csv.reader(f)
        header = [next(reader)] if dataset == "ego4d" else []
        groups = [[], []]
        for row in reader:
            groups[row[0].split("/")[0] in holdout].append(row)
    a, b = ({row[0] for row in rows} for rows in groups)
    if units(b) != holdout or (len(units(a)), len(units(b)), len(a), len(b)) != (na, nb, ca, cb):
        raise ValueError("IDs do not reproduce the expected split inventory. No files written.")
    target = base / "revised"
    target.mkdir(exist_ok=False)
    hashes = {"pool": digest(pool), "ids": digest(ids)}
    for split, rows in zip(("train", "val"), groups):
        path = target / (split + ".csv")
        with path.open("x", newline="") as f:
            csv.writer(f).writerows(header + rows)
        hashes[split] = digest(path)
    (target / "sha256.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SPECS)
    parser.add_argument("ids", help="Text file with original held-out source IDs, one per line")
    args = parser.parse_args()
    prepare(args.dataset, args.ids)
