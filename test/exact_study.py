"""Exact model, greedy heuristic and metaheuristics on the same instance.

Two sizes, both from data/generator.py with seed 44:
  small  10 dealers,  5 trucks, 30 days, 2 car types (the instance the exact model was verified on)
  mid    20 dealers, 15 trucks, 30 days, 3 car types

    python test/exact_study.py greedy --scale small
    python test/exact_study.py gurobi --scale small --minutes 1000 --threads 10
    python test/exact_study.py heur --scale mid     # SA T25, SA 50, TS 70/25, TS 70/625 in parallel, 500 min each
    python test/exact_study.py job sa_T25 --scale mid
    python test/exact_study.py status --scale mid
    python test/exact_study.py wait_gurobi          # waits for the heuristics and the license, then solves small and mid
"""

import argparse
import json
import math
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "test"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from data.generator import generate_network_data
from heuristic.search_problem import (
    Solution,
    Trip,
    build_initial_trips,
    clone_trips,
    evaluate,
    set_move_weights,
)

SCALES = {"small": (10, 5, 30, 2), "mid": (20, 15, 30, 3)}
SCALE = sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else os.environ.get("STUDY_SCALE", "small")
DEALERS, TRUCKS, DAYS, CAR_TYPES = SCALES[SCALE]
SEED = 44
HEUR_SECONDS = int(os.environ.get("SMALL_SECONDS", 500 * 60))
CORE_OFFSET = {"small": 0, "mid": 4}[SCALE]  # physical cores 0-3 for small, 4-7 for mid

DELTA = 6685.0
T_FLOOR = -(DELTA / 10.0) / math.log(0.0001)
T25 = -DELTA / math.log(0.25)
JOBS = {
    "sa_T25": {"label": "SA T25", "family": "sa", "t0": T25, "floor": T_FLOOR},
    "sa_50": {"label": "SA 50", "family": "sa", "t0": 50.0, "floor": 50.0 * T_FLOOR / T25},
    "ts_70_25": {"label": "TS 70/25", "family": "ts", "neighbors": 70, "tabu_size": 25},
    "ts_70_625": {"label": "TS 70/625", "family": "ts", "neighbors": 70, "tabu_size": 625},
}

OUT = Path(os.environ.get("SMALL_OUT", ROOT / "plots" / "analysis" / SCALE))
CACHE = OUT / "_cache"
LOGS = OUT / "_logs"


def generator_instance():
    return generate_network_data(num_dealers=DEALERS, num_trucks=TRUCKS, days=DAYS, num_car_types=CAR_TYPES)


def heuristic_instance():
    """Same instance with the list layout search_problem expects."""
    data = generator_instance()
    n_nodes, n_types, n_days = len(data["N"]), len(data["C"]), len(data["T"])
    A = [[0] * n_nodes for _ in range(n_nodes)]
    R = [[0.0] * n_nodes for _ in range(n_nodes)]
    for (i, j), value in data["A"].items():
        A[i][j] = value
    for (i, j), value in data["R"].items():
        R[i][j] = value
    F = [[[0] * n_days for _ in range(n_types)] for _ in range(n_nodes)]
    for (i, c, t), value in data["F"].items():
        F[i][c][t] = value
    data["A"], data["R"], data["F"] = A, R, F
    for key in ("V", "B", "H", "G", "Q", "P"):
        value = data[key]
        if isinstance(value, dict):
            data[key] = [value.get(i, 0) for i in range(max(value) + 1)]
    return data


def cost_dict(cost):
    return {
        "total": cost.total, "transport": cost.transport, "holding": cost.holding,
        "backorder": cost.backorder, "unsold": cost.unsold, "capacity": cost.capacity,
        "delivered": cost.delivered, "holding_units": cost.holding_units,
        "backorder_units": cost.backorder_units, "unsold_units": cost.unsold_units,
    }


def trips_to_json(trips):
    return [[t.day, t.truck, t.car_type, list(t.stops), list(t.qty)] for t in trips]


def trips_from_json(rows):
    trips = []
    for day, truck, car, stops, qty in rows:
        trip = Trip(day, truck, car, stops, [0] * len(qty))
        trip.qty = list(qty)  # exact solution may be fractional or negative (dealer pick up)
        trips.append(trip)
    return trips


def save_json(name, payload):
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = CACHE / f"{name}.json.tmp"
    tmp.write_text(json.dumps(payload))
    tmp.replace(CACHE / f"{name}.json")


# ----------------------------------------------------------------- greedy

def run_greedy():
    data = heuristic_instance()
    started = time.perf_counter()
    trips = build_initial_trips(data)
    seconds = time.perf_counter() - started
    cost, _aux = evaluate(Solution(data, clone_trips(trips)))
    save_json("greedy", {"key": "greedy", "label": "Greedy", "elapsed": seconds,
                         "cost": cost_dict(cost), "trips": trips_to_json(trips)})
    print("greedy", f"total={cost.total:,.2f}", f"delivered={cost.delivered}",
          f"backorder car days={cost.backorder_units:.0f}", f"{seconds:.4f}s", flush=True)


# ----------------------------------------------------------------- metaheuristics

def run_job(key):
    job = JOBS[key]
    weights = json.loads((ROOT / "plots" / "analysis" / "weights.json").read_text())["weights"]
    set_move_weights(weights)
    data = heuristic_instance()
    trips = build_initial_trips(data)
    start, _aux = evaluate(Solution(data, clone_trips(trips)))
    if job["family"] == "sa":
        run = run_sa(data, trips, job)
    else:
        run = run_ts(data, trips, job)
    best = run["best_cost"]
    save_json(key, {
        "key": key, "label": job["label"], "params": {k: v for k, v in job.items()},
        "start_cost": cost_dict(start), "cost": cost_dict(best), "elapsed": run["elapsed"],
        "iterations": run["iterations_run"], "best_iteration": run["best_iteration"],
        "scored": run.get("scored", run.get("scored_candidates")),
        "move_counts": run.get("move_counts", {}), "stopped": run["stopped"],
        "best_trips": trips_to_json(run["best_trips"]),
    })
    run.pop("best_trips")
    run.pop("current_trips", None)
    run.pop("accepted_flags", None)
    with open(CACHE / f"{key}.pkl", "wb") as handle:
        pickle.dump(run, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print("done", key, f"best={best.total:,.2f}", f"start={start.total:,.2f}", flush=True)


def run_sa(data, trips, job):
    from heuristic.simulated_annealing import run_simulated_annealing
    return run_simulated_annealing(
        data, iterations=10 ** 12, seed=SEED, trips=trips, t0=job["t0"], t_final=job["floor"],
        time_limit_sec=HEUR_SECONDS, alpha=None, log_every=2_000_000, history_every=2000)


def run_ts(data, trips, job):
    from heuristic.tabu_search import run_tabu_search
    return run_tabu_search(
        data, iterations=10 ** 12, neighbors=job["neighbors"], tabu_size=job["tabu_size"], seed=SEED,
        trips=trips, time_limit_sec=HEUR_SECONDS, log_every=20_000, history_every=50)


def run_heuristics():
    LOGS.mkdir(parents=True, exist_ok=True)
    procs = []
    for index, key in enumerate(JOBS):
        log = open(LOGS / f"{key}.log", "w")
        command = [sys.executable, str(Path(__file__).resolve()), "job", key, "--scale", SCALE]
        pin = ["taskset", "-c", str((CORE_OFFSET + index) * 2)]  # one physical core per run
        procs.append((key, subprocess.Popen(pin + command, stdout=log, stderr=subprocess.STDOUT)))
        print("started", key, "pid", procs[-1][1].pid, flush=True)
    for key, proc in procs:
        print(key, "exit code", proc.wait(), flush=True)


# ----------------------------------------------------------------- exact model

def solve_exact(minutes, threads, nodefile_gb, mem_gb):
    import gurobipy as gp
    from gurobipy import GRB
    from GurobiSolver import VDNSolver

    LOGS.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    data = generator_instance()
    solver = VDNSolver(data)
    model = solver.model
    solver.build_model()
    model.update()
    model.setParam("TimeLimit", minutes * 60)
    model.setParam("Threads", threads)
    model.setParam("LogFile", str(LOGS / "gurobi.log"))
    model.setParam("Seed", SEED)
    node_dir = LOGS / "nodefiles"
    node_dir.mkdir(exist_ok=True)
    model.setParam("NodefileStart", nodefile_gb)
    model.setParam("NodefileDir", str(node_dir))
    model.setParam("SoftMemLimit", mem_gb)

    families = {"X": solver.X, "Z": solver.Z, "D": solver.D, "U": solver.U, "W": solver.W, "Y": solver.Y}
    flat = {name: list(var.values()) for name, var in families.items()}
    keys = {name: list(var.keys()) for name, var in families.items()}
    samples = []
    state = {"last_sample": -1e9, "last_save": -1e9}
    heur_data = heuristic_instance()

    def as_tables(values):
        return {name: dict(zip(keys[name], values[name])) for name in families}

    def checkpoint(values, obj, bound, runtime, status):
        tables = as_tables(values)
        trips, cost, extra = solution_from_tables(solver, tables, heur_data)
        save_json("gurobi", {
            "key": "gurobi", "label": "Gurobi", "scale": SCALE, "status": status, "objective": obj, "bound": bound,
            "gap": (obj - bound) / obj if obj else None, "elapsed": runtime, "samples": samples,
            "threads": threads, "minutes": minutes, "cost": cost_dict(cost), "extra": extra,
            "trips": trips_to_json(trips),
            "binary_vars": int(model.NumBinVars), "vars": int(model.NumVars),
            "constrs": int(model.NumConstrs),
        })

    def callback(m, where):
        if where == GRB.Callback.MIP:
            runtime = m.cbGet(GRB.Callback.RUNTIME)
            if runtime - state["last_sample"] >= 10:
                state["last_sample"] = runtime
                samples.append([runtime, m.cbGet(GRB.Callback.MIP_OBJBST), m.cbGet(GRB.Callback.MIP_OBJBND),
                                m.cbGet(GRB.Callback.MIP_NODCNT)])
        elif where == GRB.Callback.MIPSOL:
            runtime = m.cbGet(GRB.Callback.RUNTIME)
            obj = m.cbGet(GRB.Callback.MIPSOL_OBJ)
            bound = m.cbGet(GRB.Callback.MIPSOL_OBJBND)
            samples.append([runtime, obj, bound, m.cbGet(GRB.Callback.MIPSOL_NODCNT)])
            if runtime - state["last_save"] >= 60:
                state["last_save"] = runtime
                values = {name: m.cbGetSolution(vars_) for name, vars_ in flat.items()}
                checkpoint(values, obj, bound, runtime, "running")

    model.optimize(callback)

    status = {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time limit", GRB.MEM_LIMIT: "memory limit",
              GRB.INTERRUPTED: "interrupted"}.get(model.Status, str(model.Status))
    if model.SolCount == 0:
        print("no solution", status)
        return
    samples.append([model.Runtime, model.ObjVal, model.ObjBound, model.NodeCount])
    values = {name: [v.X for v in vars_] for name, vars_ in flat.items()}
    checkpoint(values, model.ObjVal, model.ObjBound, model.Runtime, status)
    print("gurobi", status, f"obj={model.ObjVal:,.2f}", f"bound={model.ObjBound:,.2f}",
          f"gap={model.MIPGap:.4%}", flush=True)


def solution_from_tables(solver, tables, heur_data):
    """Turn variable values into trips and score them with the same function as the heuristics."""
    X, Z, D, U, W, Y = (tables[name] for name in ("X", "Z", "D", "U", "W", "Y"))
    trips = []
    for k in solver.K:
        for t in solver.T:
            if Y[k, t] < 0.5:
                continue
            car = max(solver.C, key=lambda c: Z[k, c, t])
            stops = []
            current = 0
            for _ in range(len(solver.N)):
                nxt = next((j for j in solver.N if j != current and X[k, current, j, t] > 0.5), None)
                if nxt is None or nxt == 0:
                    break
                stops.append(nxt)
                current = nxt
            if not stops:
                continue
            qty = []
            for i in stops:
                amount = sum(D[k, i, c, t] - U[k, i, c, t] for c in solver.C)
                rounded = round(amount)
                qty.append(int(rounded) if abs(amount - rounded) < 1e-4 else round(amount, 6))
            trip = Trip(t, k, car, stops, [0] * len(qty))
            trip.qty = qty
            trips.append(trip)
    solution = Solution(heur_data, trips)
    cost, _aux = evaluate(solution)
    pickups = float(sum(value for value in U.values()))
    return trips, cost, {"pickup_cars": pickups, "tours": len(trips)}


# ----------------------------------------------------------------- unattended Gurobi runs

def license_ok():
    """True when Gurobi can solve a model above the size limit of the free license."""
    try:
        import gurobipy as gp
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        model = gp.Model(env=env)
        x = model.addVars(2500, lb=0, ub=1)
        model.setObjective(x.sum())
        model.addConstr(x.sum() >= 1)
        model.optimize()
        return model.SolCount > 0
    except Exception as error:
        print("license check:", error, flush=True)
        return False


def heuristics_done(scale):
    folder = ROOT / "plots" / "analysis" / scale / "_cache"
    return all((folder / f"{key}.json").exists() for key in JOBS)


def wait_gurobi(args):
    while not all(heuristics_done(scale) for scale in SCALES):
        time.sleep(60)
    print("heuristics finished", time.strftime("%H:%M"), flush=True)
    while not license_ok():
        time.sleep(120)
    print("license found", time.strftime("%H:%M"), flush=True)
    for scale in SCALES:
        command = [sys.executable, str(Path(__file__).resolve()), "gurobi", "--scale", scale,
                   "--minutes", str(args.minutes), "--threads", str(args.threads)]
        print("starting gurobi", scale, time.strftime("%d %b %H:%M"), flush=True)
        print("gurobi", scale, "exit code", subprocess.call(command), flush=True)


# ----------------------------------------------------------------- status

def status():
    if not CACHE.exists():
        print("nothing yet")
        return
    for path in sorted(CACHE.glob("*.json")):
        row = json.loads(path.read_text())
        cost = row.get("cost", {})
        print(f"{path.stem:<10} total={cost.get('total', float('nan')):>12,.2f}  "
              f"elapsed={row.get('elapsed', 0) / 60:7.1f} min  {row.get('status', '')}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["greedy", "gurobi", "heur", "job", "status", "wait_gurobi"])
    parser.add_argument("key", nargs="?")
    parser.add_argument("--scale", choices=list(SCALES), default="small")
    parser.add_argument("--minutes", type=float, default=1000)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--nodefile-gb", type=float, default=2.0)
    parser.add_argument("--mem-gb", type=float, default=18.0)
    args = parser.parse_args()
    if args.mode == "greedy":
        run_greedy()
    elif args.mode == "gurobi":
        solve_exact(args.minutes, args.threads, args.nodefile_gb, args.mem_gb)
    elif args.mode == "heur":
        run_heuristics()
    elif args.mode == "job":
        run_job(args.key)
    elif args.mode == "wait_gurobi":
        wait_gurobi(args)
    else:
        status()


if __name__ == "__main__":
    main()
