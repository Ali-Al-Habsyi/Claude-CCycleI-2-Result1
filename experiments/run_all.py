"""Reproduce every result: intralinks of the three realities, E00–E20, reports.

Usage: python experiments/run_all.py [--parallel N]

Independent experiments run in parallel processes (each limited to one BLAS
thread); dependencies (E01 → E03/E04 → E07/E13/E14/E19, all → E20) are
respected by running in waves.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

WAVES = [
    ["pretrain_intralinks.py star5", "pretrain_intralinks.py random32", "pretrain_intralinks.py cluster32",
     "e00_calibration.py", "e18_math.py", "e11_functional.py"],
    ["e01_world.py", "e12_starsystemization.py", "e16_lens.py"],
    ["e02_intralinks.py"],
    ["e04_combinatorics.py", "e03_interlinks.py", "e05_nodecount.py", "e06_orders.py"],
    ["e07_cosmos.py", "e08_cosmos_general.py", "e09_crossdl.py", "e10_cluster.py"],
    ["e13_walker.py", "e14_hypersimplex.py", "e15_ooe.py", "e17_obscnn.py", "e19_symmetry.py"],
    ["e20_audit.py"],
]


def run_wave(cmds, parallel):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    pending = list(cmds)
    running = []
    while pending or running:
        while pending and len(running) < parallel:
            cmd = pending.pop(0)
            log = open(os.path.join(ROOT, "logs", cmd.split()[0].replace(".py", "") + ".log"), "w")
            running.append((cmd, subprocess.Popen([sys.executable] + cmd.split(), cwd=HERE, env=env, stdout=log,
                                                  stderr=subprocess.STDOUT)))
            print(f"[{time.strftime('%H:%M:%S')}] started {cmd}", flush=True)
        for item in list(running):
            if item[1].poll() is not None:
                running.remove(item)
                print(f"[{time.strftime('%H:%M:%S')}] finished {item[0]} (exit {item[1].returncode})", flush=True)
        time.sleep(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=4)
    args = ap.parse_args()
    for wave in WAVES:
        run_wave(wave, args.parallel)
    subprocess.run([sys.executable, "-m", "creation.report.build"], cwd=ROOT, check=True)
