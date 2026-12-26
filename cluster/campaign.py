#!/usr/bin/env python3
"""One command for the whole boundary-noise campaign: train, check, score, analyse.

    source .env_nnunet
    python cluster/campaign.py start       # detached: survives the ssh logout
    python cluster/campaign.py status
    python cluster/campaign.py stop        # stops everything; `start` resumes later

Queue (JOBS): fold 1 of the true M2 and of the three doses, then folds 2, 3, 4 of the true
M2 (85 cases). SLOTS trainings run at the same time; as soon as one ends, the next starts.

Differences with launch_gpu.sh, and why:
- the GPU never waits for the scores: the orchestrators run with --no-score, and ONE
  parallel scorer runs next to the trainings, on complete folds only (before, each of the
  four orchestrators rescored the eight models of the campaign, one core each, GPU idle);
- every finished fold is checked: epoch budget, noise family, mu, complete validation.
  The dose curve is drawn only if all the folds it needs pass.

`start` is safe to repeat: finished folds are skipped, interrupted ones resume from their
last checkpoint (nnU-Net writes one every 50 epochs).
Outputs: results_seeds/campaign/ (logs, one folder per job), results_seeds/dose_scores/
metrics.csv, results/drift_dose_curve.csv, results/figures/drift_dose_curve.png.
"""
import argparse
import glob
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
from orchestrator import fold_state, results_fold_dir  # noqa: E402

DOSES = {"P025": 0.25, "P100": 1.0, "P200": 2.0}
M2 = "M2fix_Drift_mu0"
MODELS = {M2: ("nnUNetTrainerDriftMu0Fixed", 0.0)}       # name -> (trainer, mu)
MODELS.update({f"Dose_mu{t}": (f"nnUNetTrainerDoseDriftMu{t}", mu) for t, mu in DOSES.items()})
CURVE_JOBS = [(m, f) for f in (0, 1) for m in MODELS]    # needed by the dose curve
JOBS = CURVE_JOBS + [(M2, f) for f in (2, 3, 4)]         # priority order

EPOCHS = 500
DATASET, CFG = 100, "3d_fullres"
OUT = "results_seeds/campaign"
SCORES = "results_seeds/dose_scores"
CONFIG = "configs/generated_seeds_config.yaml"
PID_FILE = f"{OUT}/campaign.pid"
LOG = f"{OUT}/campaign.log"
HOST = socket.gethostname()
MIN_FREE_GB = 30


def say(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}", flush=True)


# ---- state of one fold ------------------------------------------------------------------

def fold_dir(model, fold):
    return results_fold_dir(os.environ["nnUNet_results"], DATASET, MODELS[model][0], CFG, fold)


def check_fold(model, fold):
    """'ok' | 'todo' (not finished) | 'WRONG: ...' (finished, but not the intended run)."""
    d = fold_dir(model, fold)
    if fold_state(d, EPOCHS) != "done":
        return "todo"
    if not os.path.exists(os.path.join(d, "validation", "summary.json")):
        return "todo"        # stopped during the validation: predictions incomplete
    try:
        with open(os.path.join(d, "noise_manifest.json")) as f:
            man = json.load(f)
    except (OSError, ValueError):
        return "WRONG: no readable noise_manifest.json"
    if man.get("num_epochs") != EPOCHS:
        return f"WRONG: num_epochs = {man.get('num_epochs')}"
    pipe = man.get("pipeline") or []
    if len(pipe) != 1 or pipe[0].get("family") != "boundary_drift" \
            or float(pipe[0].get("mu", 0.0)) != MODELS[model][1]:
        return f"WRONG: noise = {pipe}"
    return "ok"


def progress(model, fold):
    """(epochs done, mean seconds of the last 10 epochs), from the nnU-Net logs."""
    done, times = 0, []
    for path in sorted(glob.glob(os.path.join(fold_dir(model, fold), "training_log_*.txt")),
                       key=os.path.getmtime):
        with open(path, errors="ignore") as f:
            for line in f:
                m = re.search(r"Epoch (\d+)\s*$", line)
                if m:
                    done = int(m.group(1))
                m = re.search(r"Epoch time: ([\d.]+)", line)
                if m:
                    times.append(float(m.group(1)))
    last = times[-10:]
    return done, (sum(last) / len(last) if last else None)


# ---- processes --------------------------------------------------------------------------

def campaign_pid():
    """(pid, host) of the recorded campaign if it is alive (or on another node), else None."""
    try:
        with open(PID_FILE) as f:
            pid, host = f.read().strip().split("@")
    except (OSError, ValueError):
        return None
    if host != HOST:
        return int(pid), host
    args = subprocess.run(["ps", "-o", "args=", "-p", pid], capture_output=True, text=True).stdout
    return (int(pid), host) if "campaign.py" in args else None


def foreign_trainings():
    """Trainings of our models that this campaign did not start (they would collide)."""
    out = subprocess.run(["ps", "-u", str(os.getuid()), "-o", "pid=,args="],
                         capture_output=True, text=True).stdout
    trainers = "|".join(t for t, _ in MODELS.values())
    # anchored on the python command, so a shell or a grep that mentions the names is ignored
    pat = re.compile(r"^\s*\d+ \S*python\S* (-\S+ )*\S*"
                     rf"(nnUNetv2_train .*({trainers})( |$)|orchestrator\.py .*results_seeds/)")
    return [line.strip()[:150] for line in out.splitlines() if pat.search(line)]


def start_training(model, fold, da_procs):
    """One orchestrator (resume + 3 attempts) for one fold, without the scoring."""
    name = f"{model}_f{fold}"
    job = f"{OUT}/{name}"
    os.makedirs(job, exist_ok=True)
    d = fold_dir(model, fold)
    if fold_state(d, EPOCHS) == "done":     # trained, but stopped during the validation
        cmd = ["nnUNetv2_train", str(DATASET), CFG, str(fold), "-tr", MODELS[model][0], "--val"]
    else:
        cmd = [sys.executable, "pipeline/orchestrator.py", "--config", CONFIG,
               "--results_dir", job, "--tiers", "MD", "--models", model, "--folds", str(fold),
               "--no-progress", "--no-npz", "--no-score"]
    cache = os.path.expanduser(f"~/.cache/prgt_compile/{name}")   # one per process (2026-12-04)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "nnUNet_n_proc_DA": str(da_procs),
           "TRITON_CACHE_DIR": f"{cache}/triton", "TORCHINDUCTOR_CACHE_DIR": f"{cache}/inductor"}
    with open(f"{job}/job.log", "a") as log:
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)


def start_scoring(workers):
    cmd = [sys.executable, "-u", "pipeline/collect_metrics_parallel.py", "--config", CONFIG,
           "--output", SCORES, "--workers", str(workers), "--complete-only",
           "--models", *MODELS]
    with open(f"{OUT}/scoring.log", "a") as log:
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


# ---- the campaign -----------------------------------------------------------------------

def run(args):
    subprocess.run([sys.executable, "cluster/make_seed_config.py"], check=True,
                   env={**os.environ, "DOSE_MUS": " ".join(DOSES)})
    todo = []
    for job in JOBS:
        state = check_fold(*job)
        say(f"{job[0]} fold {job[1]}: {state}")
        if state == "todo":
            todo.append(job)
    running, scorer, need_scoring = {}, None, True
    while todo or running:
        for job, proc in list(running.items()):
            if proc.poll() is not None:
                del running[job]
                say(f"END    {job[0]} fold {job[1]}: {check_fold(*job)}")
                need_scoring = True
        while todo and len(running) < args.slots:
            job = todo.pop(0)
            running[job] = start_training(*job, args.da_procs)
            say(f"START  {job[0]} fold {job[1]}")
            time.sleep(args.stagger)
        if need_scoring and (scorer is None or scorer.poll() is not None):
            scorer, need_scoring = start_scoring(args.score_workers), False
        time.sleep(args.poll)

    say("trainings finished, last scoring")
    if scorer is not None:
        scorer.wait()
    rc = start_scoring(args.score_workers).wait()
    states = {job: check_fold(*job) for job in JOBS}
    for (model, fold), state in states.items():
        if state != "ok":
            say(f"PROBLEM  {model} fold {fold}: {state}")
    if rc != 0:
        say(f"PROBLEM  scoring failed (see {OUT}/scoring.log): no curve")
    elif any(states[job] != "ok" for job in CURVE_JOBS):
        say("PROBLEM  a fold of the curve is missing or wrong: no curve")
    else:
        rc = subprocess.run([sys.executable, "analysis/drift_dose_curve.py",
                             "--folds", "0", "1"]).returncode
        say("dose curve written" if rc == 0 else "PROBLEM  the dose-curve analysis failed")
    say("CAMPAIGN FINISHED")


def start(args):
    alive = campaign_pid()
    if alive:
        sys.exit(f"campaign already running (pid {alive[0]} on {alive[1]})")
    others = foreign_trainings()
    if others:
        sys.exit("trainings already running, stop them first "
                 "(bash cluster/launch_gpu.sh --stop):\n  " + "\n  ".join(others))
    if os.environ.get("DEBUG_PIPELINE"):
        sys.exit("DEBUG_PIPELINE is set (2-epoch test mode): run  unset DEBUG_PIPELINE")
    if not shutil.which("nnUNetv2_train"):
        sys.exit("nnUNetv2_train not found: run  source .env_nnunet")
    free = shutil.disk_usage(os.environ["nnUNet_results"]).free / 1e9
    if free < MIN_FREE_GB:
        sys.exit(f"only {free:.0f} GB free (need {MIN_FREE_GB})")
    os.makedirs(OUT, exist_ok=True)
    cmd = [sys.executable, "-u", os.path.abspath(__file__), "_run", "--slots", str(args.slots),
           "--da-procs", str(args.da_procs), "--score-workers", str(args.score_workers),
           "--poll", str(args.poll), "--stagger", str(args.stagger)]
    with open(LOG, "a") as log:
        # new session = new process group: survives the logout, and `stop` ends all of it
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    with open(PID_FILE, "w") as f:
        f.write(f"{proc.pid}@{HOST}")
    print(f"campaign started (pid {proc.pid}). Follow: python cluster/campaign.py status")


def group_alive(pgid):
    out = subprocess.run(["ps", "-eo", "pgid=,stat="], capture_output=True, text=True).stdout
    return any(p.split()[0] == str(pgid) and not p.split()[1].startswith("Z")
               for p in out.splitlines() if p.strip())


def stop(_):
    alive = campaign_pid()
    if not alive:
        sys.exit("no campaign running")
    pid, host = alive
    if host != HOST:
        sys.exit(f"the campaign runs on {host}: stop it there")
    os.killpg(pid, signal.SIGTERM)
    for _ in range(20):
        if not group_alive(pid):
            break
        time.sleep(1)
    else:
        os.killpg(pid, signal.SIGKILL)
    os.remove(PID_FILE)
    print("campaign stopped; `start` resumes from the last checkpoints")


def status(_):
    alive = campaign_pid()
    print(f"campaign: {'RUNNING (pid %d on %s)' % alive if alive else 'not running'}\n")
    for model, fold in JOBS:
        state = check_fold(model, fold)
        if state == "todo":
            done, sec = progress(model, fold)
            if done or sec:
                left = f", {(EPOCHS - done) * sec / 3600:.0f} h left" if sec else ""
                speed = f", {sec:.0f} s/epoch" if sec else ""
                state = f"epoch {done}/{EPOCHS}{speed}{left}"
            else:
                state = "no epoch logged yet"
        print(f"  {model:<16} fold {fold}  {state}")
    for path, n in ((LOG, 6), (f"{OUT}/scoring.log", 2)):
        if os.path.exists(path):
            print(f"\n-- {path}")
            with open(path, errors="ignore") as f:
                print("".join(f.readlines()[-n:]).rstrip())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["start", "status", "stop", "_run"])
    ap.add_argument("--slots", type=int, default=4, help="trainings at the same time")
    ap.add_argument("--da-procs", type=int, default=4, help="nnU-Net loader processes each")
    ap.add_argument("--score-workers", type=int, default=3)
    ap.add_argument("--poll", type=float, default=30, help="seconds between two checks")
    ap.add_argument("--stagger", type=float, default=20, help="seconds between two starts")
    args = ap.parse_args()
    os.chdir(ROOT)
    if "nnUNet_results" not in os.environ:
        sys.exit("nnUNet_results not set: run  source .env_nnunet")
    {"start": start, "status": status, "stop": stop, "_run": run}[args.action](args)


if __name__ == "__main__":
    main()
