"""Compare the driver with the disparity extender over many random arenas.

    python lidar_drive/bench.py --seeds 8 --time 90
"""

from __future__ import division, print_function

import argparse
import itertools
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sim  # noqa: E402


def job(task):
    method, world, seed, extra = task
    import cv2
    cv2.setNumThreads(1)
    argv = ["--method", method, "--world", world, "--seed", str(seed)] + extra
    return sim.run(sim.parser().parse_args(argv))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--first-seed", type=int, default=1)
    p.add_argument("--time", type=float, default=90.0)
    p.add_argument("--methods", default="ours,disparity")
    p.add_argument("--worlds", default=",".join(sim.WORLDS))
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--json", help="also write every run's numbers here")
    args, rest = p.parse_known_args()             # the rest goes to sim.py, e.g. --v-max 0.5
    extra = ["--time", str(args.time)] + rest
    tasks = [(m, w, s, extra) for m, w, s in itertools.product(
        args.methods.split(","), args.worlds.split(","), range(args.first_seed, args.first_seed + args.seeds))]
    with Pool(min(5, os.cpu_count() or 1)) as pool:
        results = pool.map(job, tasks, chunksize=1)
    print("%-10s %-8s %5s %6s %8s %7s %8s %7s %7s %9s %9s %7s %9s" % (
        "method", "world", "runs", "stuck", "crashes", "struck", "metres", "covered", "gap cm", "map cm", "worst cm",
        "back %", "rev/100m"))
    for m in args.methods.split(","):
        for w in args.worlds.split(","):
            r = [x for x in results if x["method"] == m and x["world"] == w]
            mean = lambda key: sum(x[key] for x in r) / float(len(r))  # noqa: E731
            metres = sum(x["distance_m"] for x in r)
            print("%-10s %-8s %5d %6d %8d %7d %8.1f %6.0f%% %7.1f %9.1f %9.1f %6.1f%% %9.1f" % (
                m, w, len(r), sum(x["stuck"] for x in r), sum(x["crashes"] for x in r),
                sum(x["struck"] for x in r), mean("distance_m"),
                100 * mean("covered"), min(x["min_gap_cm"] for x in r), mean("map_error_cm"), max(x["map_error_max_cm"] for x in r),
                100 * sum(x["reverse_s"] for x in r) / max(1e-9, sum(x["time_s"] for x in r)),
                100 * sum(x["reversals"] for x in r) / max(1e-9, metres)))
    if args.json:
        with open(args.json, "w") as f:
            json.dump([{k: v for k, v in x.items() if k != "events"} for x in results], f, indent=1)
    if args.verbose:
        for x in results:
            if x["crashes"] or x["stuck"]:
                print(x)


if __name__ == "__main__":
    main()
