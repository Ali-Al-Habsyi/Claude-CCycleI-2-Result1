"""Dependency-aware experiment scheduler (used to run the suite on 4 CPU cores).

Each job lists the result files / intralink weights it needs; jobs start as
soon as their prerequisites exist and a slot (max concurrency) is free.  The
system load of already running processes is taken into account.
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = lambda e: os.path.join(ROOT, "results", f"{e}.json")  # noqa: E731
INTRA = lambda w, n: os.path.join(ROOT, "artifacts", "intralinks", w, f"{n}.npz")  # noqa: E731
RANDOM32_DONE = INTRA("random32_e0.25_s32", "D32")
CLUSTER32_DONE = INTRA("cluster32_e0.25_s3", "C7N3")

JOBS = [
    ("e12_starsystemization.py", []),
    ("e03_interlinks.py", [R("e01_world")]),
    ("e06_orders.py", [R("e02_intralinks")]),
    ("e16_lens.py", []),
    ("e05_nodecount.py", [RANDOM32_DONE]),
    ("e10_cluster.py", [CLUSTER32_DONE]),
    ("e08_cosmos_general.py", [R("e02_intralinks")]),
    ("e09_crossdl.py", [RANDOM32_DONE]),
    ("e15_ooe.py", [RANDOM32_DONE]),
    ("e17_obscnn.py", [R("e02_intralinks")]),
    ("e07_cosmos.py", [R("e04_combinatorics")]),
    ("e13_walker.py", [R("e04_combinatorics"), RANDOM32_DONE]),
    ("e14_hypersimplex.py", [R("e04_combinatorics")]),
    ("e19_symmetry.py", [R("e03_interlinks")]),
]


def running_python() -> int:
    out = subprocess.run(["pgrep", "-fc", r"^(/\S*/)?python3 (e[0-9]{2}_|pretrain_intralinks)"], capture_output=True, text=True)
    try:
        return int(out.stdout.strip() or 0)
    except ValueError:
        return 0


if __name__ == "__main__":
    max_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    skip = set(sys.argv[2:])
    pending = [j for j in JOBS if j[0] not in skip]
    procs = []
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    while pending or procs:
        for item in list(procs):
            if item[1].poll() is not None:
                procs.remove(item)
                print(f"[{time.strftime('%H:%M:%S')}] finished {item[0]} exit={item[1].returncode}", flush=True)
        busy = running_python()
        for job in list(pending):
            name, deps = job
            if busy >= max_jobs:
                break
            if all(os.path.exists(d) for d in deps):
                log = open(os.path.join(ROOT, "logs", name.replace(".py", ".log")), "w")
                p = subprocess.Popen(["nice", "-n", "10", sys.executable, name], cwd=HERE, env=env, stdout=log,
                                     stderr=subprocess.STDOUT)
                procs.append((name, p))
                pending.remove(job)
                busy += 1
                print(f"[{time.strftime('%H:%M:%S')}] started {name}", flush=True)
        time.sleep(15)
    print(f"[{time.strftime('%H:%M:%S')}] all jobs finished", flush=True)
