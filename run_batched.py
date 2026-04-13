#!/usr/bin/env python3
"""Launch training runs in controlled batches, evaluating checkpoints as they complete."""

import os, subprocess, time
from pathlib import Path

BATCH_SIZE = 12  # max parallel processes
CWD = "/Users/dmitriyivkov/programming/revin-paper"
INPUT_LENS = {
    "ETTh1": {24:48, 48:96, 168:168, 336:336, 720:360, 960:336},
    "ETTh2": {24:48, 48:96, 168:168, 336:336, 720:360, 960:336},
}

def have_completed():
    base = Path(CWD) / "checkpoints"
    return {d.name for d in base.iterdir() if d.is_dir() and (d / "best.pt").exists()}

def get_needed():
    have = have_completed()
    nbeats, other = [], []

    for ds in ["ETTh1", "ETTh2"]:
        for norm in ["none", "revin"]:
            for pl in [24, 48, 168, 336, 720, 960]:
                for seed in [12, 22]:
                    key = f"{ds}_nbeats_{norm}_{pl}_{seed}"
                    if key not in have:
                        nbeats.append((ds, "nbeats", norm, pl, INPUT_LENS[ds][pl], seed, 50))

    for norm in ["revbn", "instancenorm", "batchnorm"]:
        for pl in [168, 960]:
            for seed in [12, 22]:
                key = f"ETTh1_nbeats_{norm}_{pl}_{seed}"
                if key not in have:
                    nbeats.append(("ETTh1", "nbeats", norm, pl, INPUT_LENS["ETTh1"][pl], seed, 50))

    for norm in ["none", "revin"]:
        for pl in [24, 48, 168, 336, 720]:
            for seed in [12, 22]:
                key = f"ETTh1_informer_{norm}_{pl}_{seed}"
                if key not in have:
                    other.append(("ETTh1", "informer", norm, pl, INPUT_LENS["ETTh1"][pl], seed, 20))

    for norm in ["none", "revin"]:
        for pl in [24, 48, 168]:
            for seed in [12, 22]:
                key = f"ETTh1_scinet_{norm}_{pl}_{seed}"
                if key not in have:
                    other.append(("ETTh1", "scinet", norm, pl, INPUT_LENS["ETTh1"][pl], seed, 20))

    nbeats.sort(key=lambda x: x[3])
    other.sort(key=lambda x: x[3])
    return nbeats + other

def count_running():
    r = subprocess.run("ps aux | grep main.py | grep -v grep | wc -l",
                       shell=True, capture_output=True, text=True)
    return int(r.stdout.strip()) // 2  # each process spawns a shell

def launch(ds, mn, norm, pl, il, seed, epochs):
    cmd = (f"python3 main.py --dataset {ds} --model {mn} --norm {norm} "
           f"--pred_len {pl} --seeds {seed} --epochs {epochs} --patience 5 "
           f"--lr 1e-4 --batch_size 32 "
           f"> /tmp/log_{ds}_{mn}_{norm}_{pl}_{seed}.txt 2>&1")
    subprocess.Popen(cmd, shell=True, cwd=CWD)
    print(f"  [+] {ds}_{mn}_{norm}_{pl}_{seed} (epochs={epochs})", flush=True)

def eval_new():
    subprocess.run("python3 auto_eval.py --once", shell=True, cwd=CWD)

print("=== Batched training manager ===", flush=True)
launched = set()

while True:
    needed = get_needed()
    running = count_running()

    if not needed and running == 0:
        print("All done!", flush=True)
        eval_new()
        break

    to_launch = [r for r in needed
                 if f"{r[0]}_{r[1]}_{r[2]}_{r[3]}_{r[5]}" not in launched]
    slots = max(0, BATCH_SIZE - running)
    for run in to_launch[:slots]:
        key = f"{run[0]}_{run[1]}_{run[2]}_{run[3]}_{run[5]}"
        launched.add(key)
        launch(*run)

    print(f"  running={running} needed={len(needed)} total_launched={len(launched)}", flush=True)
    eval_new()
    time.sleep(60)
