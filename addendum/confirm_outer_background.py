"""Apply the paper's chaos checks to outer starts flagged by regular_background.py.

Use the same four nominal 5000-unit blocks and two integration settings as the
tip confirmations, plus the default-setting fold-regular norm check. The input
starts are outside the BCR-5 arcs; no proximity to a tip is required.

usage: python addendum/confirm_outer_background.py OUT.json [--workers N]
"""

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
import numpy as np
import bcr_chart_check as CC
import tip_sampling as TS


def task(job):
    kind, args = job
    return TS.long(args) if kind == "tangent" else CC.row(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--background", type=Path,
                        default=ROOT / "addendum/results/regular_background.json")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    raw = args.background.read_bytes()
    source = json.loads(raw)
    parameters = source["parameters"]
    delta = parameters["delta"]
    assert parameters["m"] == TS.DS.MFAC * delta and parameters["w"] == 0.2
    selected = [r for r in source["runs"] if r["source"] == "outer" and r["kind"] == "flagged"]
    jobs = []
    for row in selected:
        radius, mass = row["x0"]
        md = mass / delta
        assert md * delta == mass, "mass fraction conversion changes the initial state"
        jobs.extend(("tangent", (delta, radius, md, setting)) for setting in TS.SETTINGS)
        jobs.append(("chart", (delta, radius, md, f"outer start {row['index']}")))
    started = time.time()
    if jobs:
        with Pool(min(args.workers, len(jobs))) as pool:
            checks = pool.map(task, jobs, chunksize=1)
    else:
        checks = []
    rows = []
    width = len(TS.SETTINGS) + 1
    for index, source_row in enumerate(selected):
        offset = width * index
        tangent = dict(zip(TS.SETTINGS, checks[offset:offset + len(TS.SETTINGS)]))
        chart = checks[offset + len(TS.SETTINGS)]
        persistence = all(r["passes"] for r in tangent.values())
        regular_norm = (chart["status"] == "ok" and all(
            np.isfinite(b["rate_embedded"]) and b["rate_embedded"] > TS.LONG_THR
            for b in chart["blocks"][1:]))
        rows.append(dict(index=source_row["index"], x0=source_row["x0"],
                         initial_rate_per_time=source_row["rate_per_time"],
                         tangent=tangent, chart=chart, persistence_passes=bool(persistence),
                         regular_norm_passes=bool(regular_norm),
                         classification="confirmed chaotic" if persistence and regular_norm else "not confirmed"))
    result = dict(parameters=parameters, threshold=TS.LONG_THR, T=TS.T_LONG,
                  background_sha256=hashlib.sha256(raw).hexdigest(), rows=rows,
                  seconds=time.time() - started)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    for row in rows:
        print(f"R0={row['x0'][0]:.9f}: {row['classification']}")
        for setting, run in row["tangent"].items():
            values = ", ".join("unavailable" if r is None else f"{r:.9g}" for r in run["blocks"])
            print(f"  {setting}: blocks [{values}], status {run['status']}, passes {run['passes']}")
        if row["chart"]["status"] == "ok":
            values = ", ".join(f"{b['rate_embedded']:.9g}" for b in row["chart"]["blocks"])
            print(f"  fold-regular norm: blocks [{values}], passes {row['regular_norm_passes']}")
        else:
            print(f"  fold-regular norm: {row['chart']['status']}")


if __name__ == "__main__":
    main()
