"""Plots of the small exact study (see test/exact_study.py).

    python test/exact_plots.py --scale small
    python test/exact_plots.py --scale mid

Reads plots/analysis/<scale>/_cache and writes
  gurobi/, greedy/, sa/<run>/, tabu/<run>/   what each algorithm produced
  *.png, summary.csv                         comparison of all algorithms
"""

import csv
import json
import os
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "test"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from heuristic.search_problem import Solution, evaluate, travel_time, route_transport
from exact_study import CACHE, CAR_TYPES, OUT, SCALE, TRUCKS, heuristic_instance, trips_from_json

ORDER = ["gurobi", "greedy", "sa_T25", "sa_50", "ts_70_25", "ts_70_625"]
LABELS = {"gurobi": "Gurobi (exact)", "greedy": "Greedy", "sa_T25": "SA T25", "sa_50": "SA 50",
          "ts_70_25": "TS 70/25", "ts_70_625": "TS 70/625"}
COLORS = {"gurobi": "#0072B2", "greedy": "#D55E00", "sa_T25": "#009E73", "sa_50": "#CC79A7",
          "ts_70_25": "#332288", "ts_70_625": "#000000"}
STYLES = {"sa_T25": "-", "sa_50": "--", "ts_70_25": "-.", "ts_70_625": ":"}
FOLDERS = {"gurobi": "gurobi", "greedy": "greedy", "sa_T25": "sa/T25", "sa_50": "sa/50",
           "ts_70_25": "tabu/70_25", "ts_70_625": "tabu/70_625"}
LABEL_OFFSET = {"sa_50": (9, 14), "ts_70_25": (9, -14), "ts_70_625": (9, -2)}
METAS = ["sa_T25", "sa_50", "ts_70_25", "ts_70_625"]
COMP_COLORS = {"Transport": "#2a78d6", "Backorder": "#eb6834", "Holding": "#1baf7a", "Unsold": "#eda100"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e3e2dd"
CAR_NAMES = {0: "Egea", 1: "Scudo"} if SCALE == "small" else {c: f"Type {c + 1}" for c in range(CAR_TYPES)}
TYPE_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#b8b7b0", "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": "white"})


def style(ax, title, xlabel="", ylabel="", grid="y"):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid:
        ax.grid(True, axis=grid, linestyle="-", linewidth=0.6, color=GRID)
        ax.set_axisbelow(True)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def money(value):
    return f"{value:,.0f}"


# ------------------------------------------------------------------- loading

class Run:
    def __init__(self, key, data):
        self.key, self.label, self.color = key, LABELS[key], COLORS[key]
        raw = json.loads((CACHE / f"{key}.json").read_text())
        self.raw = raw
        self.cost = raw["cost"]
        self.elapsed = raw["elapsed"]
        self.trips = trips_from_json(raw.get("trips") or raw.get("best_trips"))
        self.samples = raw.get("samples")
        pkl = CACHE / f"{key}.pkl"
        self.history = pickle.load(open(pkl, "rb"))["history"] if pkl.exists() else None
        self.run = pickle.load(open(pkl, "rb")) if pkl.exists() else None
        self.daily = daily_tables(self.trips, data)


def peak_load(trip):
    """Cars on the truck at its fullest. Exact plans may also pick cars up at a dealer (negative quantity)."""
    cum, start, peak_drop = 0.0, 0.0, 0.0
    for q in trip.qty:
        cum += q
        start = max(start, cum)
        peak_drop = min(peak_drop, cum)
    return start - peak_drop


def daily_tables(trips, data):
    days, dealers, types = len(data["T"]), list(data["nodes_no_factory"]), list(data["C"])
    F, R, A, Q = data["F"], data["R"], data["A"], data["Q"]
    demand = [0] * days
    delivered = [0.0] * days
    stock = [0.0] * days
    short = [0.0] * days
    by_dealer = {d: [0.0, 0.0] for d in dealers}  # demand, delivered
    net = {(d, c): 0.0 for d in dealers for c in types}
    drop = {}
    for trip in trips:
        for stop, qty in zip(trip.stops, trip.qty):
            drop[(trip.day, stop, trip.car_type)] = drop.get((trip.day, stop, trip.car_type), 0) + qty
    for t in range(days):
        for d in dealers:
            for c in types:
                demand[t] += F[d][c][t]
                amount = drop.get((t, d, c), 0)
                delivered[t] += amount
                by_dealer[d][0] += F[d][c][t]
                by_dealer[d][1] += amount
                net[d, c] += amount - F[d][c][t]
                if net[d, c] >= 0:
                    stock[t] += net[d, c]
                else:
                    short[t] += -net[d, c]
    tours = []
    for trip in trips:
        if not trip.stops:
            continue
        tours.append({"truck": trip.truck, "day": trip.day, "car": trip.car_type,
                      "duration": max(travel_time(A, trip), 1), "load": peak_load(trip),
                      "cap": Q[trip.car_type], "stops": len(trip.stops),
                      "transport": route_transport(R, trip)})
    return {"demand": demand, "delivered": delivered, "stock": stock, "short": short,
            "by_dealer": by_dealer, "tours": tours}


def load_all():
    data = heuristic_instance()
    runs = {}
    for key in ORDER:
        if (CACHE / f"{key}.json").exists():
            runs[key] = Run(key, data)
    return data, runs


# ------------------------------------------------------------------- per algorithm

def components_of(cost):
    return [("Transport", cost["transport"]), ("Backorder", cost["backorder"]),
            ("Holding", cost["holding"]), ("Unsold", cost["unsold"])]


def plot_cost_components(run, folder):
    parts = components_of(run.cost)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = [p[0] for p in parts]
    values = [p[1] for p in parts]
    bars = ax.barh(names, values, color=[COMP_COLORS[n] for n in names], height=0.55)
    for bar, value in zip(bars, values):
        ax.annotate(money(value), (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(values) * 1.18, 1))
    style(ax, f"{run.label}: cost components (total {money(run.cost['total'])})", "Cost", "", "x")
    save(fig, folder / "cost_components.png")


def plot_daily_service(run, folder):
    d = run.daily
    days = range(len(d["demand"]))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    axes[0].bar(days, d["delivered"], color="#2a78d6", width=0.6, label="Delivered")
    axes[0].plot(days, d["demand"], color=INK, linewidth=1.8, marker="o", markersize=4, label="Demand")
    style(axes[0], f"{run.label}: cars delivered and demanded per day", "", "Cars")
    axes[0].legend(frameon=False, ncol=2, loc="upper right")
    axes[1].plot(days, d["stock"], color="#1baf7a", linewidth=2, label="End of day stock at dealers")
    axes[1].plot(days, d["short"], color="#eb6834", linewidth=2, label="Backordered cars")
    style(axes[1], "End of day stock and backorders", "Day", "Cars")
    axes[1].legend(frameon=False, ncol=2, loc="upper right")
    save(fig, folder / "daily_service.png")


def plot_gantt(run, folder):
    tours = run.daily["tours"]
    fig, ax = plt.subplots(figsize=(11, 1.4 + 0.45 * TRUCKS))
    colors = {c: TYPE_COLORS[c] for c in range(CAR_TYPES)}
    for tour in tours:
        ax.barh(tour["truck"], tour["duration"], left=tour["day"], height=0.62, color=colors[tour["car"]],
                edgecolor="white", linewidth=1.2)
        ax.text(tour["day"] + tour["duration"] / 2, tour["truck"], f"{tour['load']:.0f}", ha="center", va="center",
                fontsize=7, color="white")
    ax.set_yticks(range(TRUCKS))
    ax.set_yticklabels([f"Truck {k}" for k in range(TRUCKS)])
    ax.invert_yaxis()
    ax.set_xlim(0, 32)
    style(ax, f"{run.label}: truck schedule (number on bar is cars loaded)", "Day", "", "x")
    ax.legend([Patch(color=colors[c]) for c in colors], [CAR_NAMES[c] for c in colors], frameon=False,
              ncol=len(colors), loc="upper center", bbox_to_anchor=(0.5, -0.5 / (1.4 + 0.45 * TRUCKS)))
    save(fig, folder / "truck_schedule.png")


def plot_load(run, folder):
    tours = run.daily["tours"]
    shares = [100.0 * t["load"] / t["cap"] for t in tours]
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = range(0, 101, 10)
    ax.hist(shares, bins=bins, color="#2a78d6", rwidth=0.85)
    style(ax, f"{run.label}: truck load per tour (average {sum(shares) / max(len(shares), 1):.0f}%)",
          "Load, % of truck capacity", "Tours")
    ax.set_xlim(0, 105)
    save(fig, folder / "load_factor.png")


def plot_dealers(run, folder):
    items = run.daily["by_dealer"]
    names = [f"Dealer {i}" for i in items]
    demand = [v[0] for v in items.values()]
    delivered = [v[1] for v in items.values()]
    x = range(len(names))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar([i - 0.2 for i in x], demand, width=0.36, color="#b8b7b0", label="Demand")
    ax.bar([i + 0.2 for i in x], delivered, width=0.36, color="#2a78d6", label="Delivered")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=30, ha="right")
    style(ax, f"{run.label}: monthly demand and delivered cars per dealer", "", "Cars")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.24))
    save(fig, folder / "dealer_service.png")


def plot_meta_time(run, folder):
    history = run.history
    minutes = [r["seconds"] / 60 for r in history]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(minutes, [r["current"] for r in history], color="#86b6ef", linewidth=0.8, label="Current")
    ax.plot(minutes, [r["best"] for r in history], color=run.color, linewidth=2, label="Best")
    style(ax, f"{run.label}: objective over time", "Minutes", "Objective value")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    save(fig, folder / "objective_vs_time.png")

    fig, ax = plt.subplots(figsize=(10, 5.2))
    for name, key in (("Transport", "best_transport"), ("Backorder", "best_backorder"),
                      ("Holding", "best_holding"), ("Unsold", "best_unsold")):
        ax.plot(minutes, [r[key] for r in history], color=COMP_COLORS[name], linewidth=2, label=name)
    style(ax, f"{run.label}: components of the best plan over time", "Minutes", "Cost")
    ax.set_yscale("symlog", linthresh=100)
    ax.legend(frameon=False, ncol=4)
    save(fig, folder / "components_vs_time.png")

    moves = run.raw.get("move_counts", {})
    if moves:
        total = sum(moves.values()) or 1
        items = sorted(moves.items(), key=lambda kv: kv[1])
        fig, ax = plt.subplots(figsize=(8, 4))
        bars = ax.barh([k.replace("-", " ") for k, _ in items], [v for _, v in items], color=run.color, height=0.6)
        for bar, (_, v) in zip(bars, items):
            ax.annotate(f"{100 * v / total:.1f}%", (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                        xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
        ax.margins(x=0.15)
        style(ax, f"{run.label}: accepted moves by type", "Accepted moves", "", "x")
        save(fig, folder / "accepted_moves.png")

    if history[0].get("temperature") is not None:
        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.plot(minutes, [r["temperature"] for r in history], color=run.color, linewidth=2)
        ax.set_yscale("log")
        style(ax, f"{run.label}: temperature over time", "Minutes", "Temperature")
        save(fig, folder / "temperature.png")


def plot_gurobi_bounds(run, folder):
    samples = [s for s in run.samples if s[1] < 1e50]
    minutes = [max(s[0] / 60, 1e-3) for s in samples]
    inc = [s[1] for s in samples]
    bound = [s[2] for s in samples]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(minutes, inc, color=run.color, linewidth=2, label="Best plan found (incumbent)", drawstyle="steps-post")
    ax.plot(minutes, bound, color=MUTED, linewidth=2, linestyle="--", label="Lower bound")
    ax.fill_between(minutes, bound, inc, color=run.color, alpha=0.08)
    ax.set_xscale("log")
    style(ax, "Gurobi: best plan and lower bound over time", "Minutes (log scale)", "Objective value")
    ax.legend(frameon=False)
    save(fig, folder / "incumbent_and_bound.png")

    fig, ax = plt.subplots(figsize=(10, 4.2))
    gap = [100 * (i - b) / i if i else 0 for i, b in zip(inc, bound)]
    ax.plot(minutes, gap, color=run.color, linewidth=2)
    ax.set_xscale("log")
    style(ax, "Gurobi: optimality gap over time", "Minutes (log scale)", "Gap, %")
    save(fig, folder / "gap_vs_time.png")

    nodes = [s[3] for s in samples]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(minutes, nodes, color=run.color, linewidth=2)
    style(ax, "Gurobi: explored branch and bound nodes", "Minutes", "Nodes")
    save(fig, folder / "nodes.png")


def per_algorithm(data, runs):
    for key, run in runs.items():
        folder = OUT / FOLDERS[key]
        plot_cost_components(run, folder)
        plot_daily_service(run, folder)
        plot_gantt(run, folder)
        plot_load(run, folder)
        plot_dealers(run, folder)
        if run.history:
            plot_meta_time(run, folder)
        if key == "gurobi" and run.samples:
            plot_gurobi_bounds(run, folder)


# ------------------------------------------------------------------- comparison

def ref_values(runs):
    """Best known total and lower bound used as the reference."""
    totals = {k: r.cost["total"] for k, r in runs.items()}
    best = min(totals.values())
    bound = runs["gurobi"].raw.get("bound") if "gurobi" in runs else None
    exact = totals.get("gurobi")
    return best, exact, bound


def ordered(runs):
    return [runs[k] for k in ORDER if k in runs]


def cmp_total(runs):
    best, exact, bound = ref_values(runs)
    rs = ordered(runs)
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    bars = ax.barh([r.label for r in rs], [r.cost["total"] for r in rs], color=[r.color for r in rs], height=0.6)
    for bar, r in zip(bars, rs):
        ax.annotate(money(r.cost["total"]), (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
    if bound:
        ax.axvline(bound, color=MUTED, linewidth=1.6, linestyle="--")
        ax.annotate(f"Lower bound {money(bound)}", (bound, -0.35), xytext=(4, 0), textcoords="offset points",
                    fontsize=8, color=MUTED, annotation_clip=False)
    ax.invert_yaxis()
    ax.margins(x=0.14)
    style(ax, "Total cost of every algorithm", "Total cost", "", "x")
    save(fig, OUT / "total_cost.png")

    zoom = [r for r in rs if r.key != "greedy"]
    if len(zoom) > 1:
        fig, ax = plt.subplots(figsize=(9.5, 4))
        low = min([r.cost["total"] for r in zoom] + ([bound] if bound else []))
        high = max(r.cost["total"] for r in zoom)
        pad = 0.25 * (high - low) or 0.05 * high
        for i, r in enumerate(zoom):
            ax.plot([low - pad * 0.6, r.cost["total"]], [i, i], color=GRID, linewidth=1.4, zorder=1)
            ax.plot(r.cost["total"], i, "o", color=r.color, markersize=11, markeredgecolor="white",
                    markeredgewidth=1.5, zorder=3)
            ax.annotate(money(r.cost["total"]), (r.cost["total"], i), xytext=(10, 0), textcoords="offset points",
                        va="center", fontsize=9)
        if bound:
            ax.axvline(bound, color=MUTED, linewidth=1.6, linestyle="--")
            ax.annotate(f"Lower bound {money(bound)}", (bound, -0.5), xytext=(4, 0), textcoords="offset points",
                        fontsize=8, color=MUTED, annotation_clip=False)
        ax.set_yticks(range(len(zoom)))
        ax.set_yticklabels([r.label for r in zoom])
        ax.set_ylim(len(zoom) - 0.5, -0.9)
        ax.set_xlim(low - pad * 0.6, high + pad)
        style(ax, "Total cost without greedy", "Total cost", "", "x")
        save(fig, OUT / "total_cost_zoom.png")


def cmp_components(runs):
    rs = ordered(runs)
    for name, pool in (("cost_components", rs), ("cost_components_zoom", [r for r in rs if r.key != "greedy"])):
        if not pool:
            continue
        fig, ax = plt.subplots(figsize=(10, 4.6))
        left = [0.0] * len(pool)
        labels = [r.label for r in pool]
        totals = [r.cost["total"] for r in pool]
        for comp, key in (("Transport", "transport"), ("Holding", "holding"), ("Backorder", "backorder"),
                          ("Unsold", "unsold")):
            vals = [r.cost[key] for r in pool]
            ax.barh(labels, vals, left=left, color=COMP_COLORS[comp], height=0.58, edgecolor="white", linewidth=2,
                    label=comp)
            left = [a + b for a, b in zip(left, vals)]
        for i, total in enumerate(totals):
            ax.annotate(money(total), (total, i), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
        ax.invert_yaxis()
        ax.margins(x=0.14)
        style(ax, "Cost components" + ("" if "zoom" not in name else " (without greedy)"), "Cost", "", "x")
        ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14))
        save(fig, OUT / f"{name}.png")


def cmp_gap(runs):
    best, exact, bound = ref_values(runs)
    base_name = "Gurobi best plan" if exact else "best known plan"
    base = exact or best
    rows = [(r.label, 100 * (r.cost["total"] - base) / base, r.color) for r in ordered(runs) if r.key != "gurobi"]
    rows_low = [(r.label, 100 * (r.cost["total"] - bound) / bound, r.color) for r in ordered(runs)] if bound else []
    for title, data, name in ((f"Gap to the {base_name}", rows, "gap_to_exact"),
                              ("Gap to the lower bound of Gurobi", rows_low, "gap_to_bound")):
        if not data:
            continue
        for zoom in (False, True):
            d = [x for x in data if not (zoom and x[0] == LABELS["greedy"])]
            if zoom and len(d) == len(data):
                continue
            fig, ax = plt.subplots(figsize=(9, 3.8))
            bars = ax.barh([x[0] for x in d], [x[1] for x in d], color=[x[2] for x in d], height=0.58)
            for bar, x in zip(bars, d):
                ax.annotate(f"{x[1]:.1f}%", (max(bar.get_width(), 0), bar.get_y() + bar.get_height() / 2),
                            xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
            ax.invert_yaxis()
            ax.margins(x=0.14)
            style(ax, title + (" (without greedy)" if zoom else ""), "Gap, %", "", "x")
            save(fig, OUT / f"{name}{'_zoom' if zoom else ''}.png")


def cmp_closed(runs):
    if not {"greedy", "gurobi"} <= set(runs):
        return
    g, e = runs["greedy"].cost["total"], runs["gurobi"].cost["total"]
    rows = [(r.label, 100 * (g - r.cost["total"]) / (g - e), r.color) for r in ordered(runs)
            if r.key not in ("greedy", "gurobi")]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    bars = ax.barh([x[0] for x in rows], [x[1] for x in rows], color=[x[2] for x in rows], height=0.58)
    for bar, x in zip(bars, rows):
        ax.annotate(f"{x[1]:.1f}%", (bar.get_width(), bar.get_y() + bar.get_height() / 2), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.axvline(100, color=MUTED, linestyle="--", linewidth=1.2)
    ax.invert_yaxis()
    ax.margins(x=0.12)
    style(ax, "Share of the gap between greedy and exact that is closed", "Closed gap, % (100 = exact)", "", "x")
    save(fig, OUT / "gap_closed.png")


def cmp_convergence(runs):
    metas = [runs[k] for k in METAS if k in runs and runs[k].history]
    gurobi = runs.get("gurobi")
    greedy = runs.get("greedy")
    best, exact, bound = ref_values(runs)

    def curve(r):
        xs = [max(h["seconds"] / 60, 1e-3) for h in r.history]
        return xs, [h["best"] for h in r.history]

    for name, zoom in (("convergence", False), ("convergence_zoom", True)):
        fig, ax = plt.subplots(figsize=(11, 6))
        for r in metas:
            xs, ys = curve(r)
            ax.plot(xs, ys, color=r.color, linewidth=2.2, linestyle=STYLES[r.key], label=r.label)
            if zoom:
                ax.annotate(r.label, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", fontsize=8,
                            va="center", annotation_clip=False)
        if gurobi and gurobi.samples:
            s = [x for x in gurobi.samples if x[1] < 1e50]
            ax.plot([max(x[0] / 60, 1e-3) for x in s], [x[1] for x in s], color=COLORS["gurobi"], linewidth=2.2,
                    label="Gurobi best plan", drawstyle="steps-post")
            ax.plot([max(x[0] / 60, 1e-3) for x in s], [x[2] for x in s], color=MUTED, linewidth=1.6, linestyle="--",
                    label="Gurobi lower bound")
        if greedy and not zoom:
            ax.axhline(greedy.cost["total"], color=COLORS["greedy"], linewidth=1.6, label="Greedy plan")
        ax.set_xscale("log")
        if not zoom:
            ax.set_yscale("log")
        else:
            lo = min([r.cost["total"] for r in metas] + ([bound] if bound else []))
            hi = max(r.cost["total"] for r in metas)
            mid = 0.4 * (hi - lo) or 0.1 * hi
            ax.set_ylim(lo - 0.1 * mid, lo + 4 * mid)
        style(ax, "Best objective over time" + (" (zoomed)" if zoom else ""), "Minutes (log scale)",
              "Objective value" + ("" if zoom else " (log scale)"))
        ax.legend(frameon=False, ncol=2)
        save(fig, OUT / f"{name}.png")

    if metas:
        base = exact or best
        fig, ax = plt.subplots(figsize=(11, 5.5))
        neg = min(r.cost["total"] for r in metas) < base
        for r in metas:
            xs, ys = curve(r)
            gaps = [100 * (y - base) / base for y in ys]
            ax.plot(xs, gaps if neg else [max(g, 1e-2) for g in gaps], color=r.color, linewidth=2.2,
                    linestyle=STYLES[r.key], label=r.label)
        ax.set_xscale("log")
        if neg:
            ax.set_yscale("symlog", linthresh=10)
            ax.axhline(0, color="#444444", linewidth=1, linestyle="--")
            ax.text(ax.get_xlim()[0] * 1.3, 0, " Gurobi best plan", va="bottom", fontsize=9, color="#444444")
        else:
            ax.set_yscale("log")
        style(ax, "Gap to the " + ("Gurobi best plan" if exact else "best known plan") + " over time",
              "Minutes (log scale)", "Gap, % (symmetric log scale)" if neg else "Gap, % (log scale)")
        ax.legend(frameon=False)
        save(fig, OUT / "gap_over_time.png")


def cmp_time_to_target(runs):
    metas = [runs[k] for k in METAS if k in runs and runs[k].history]
    if not metas:
        return
    best, exact, bound = ref_values(runs)
    base = exact or best
    targets = (100, 50, 20, 10, 5, 2, 1)
    labels = [f"within {t}%" for t in targets]
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, r in enumerate(metas):
        times = []
        for t in targets:
            level = base * (1 + t / 100)
            hit = next((h["seconds"] / 60 for h in r.history if h["best"] <= level + 1e-9), None)
            times.append(hit)
        xs = [x for x, v in enumerate(times) if v is not None]
        ax.plot(xs, [times[x] for x in xs], color=r.color, linestyle=STYLES[r.key], marker="o", markersize=8,
                linewidth=2, label=r.label, markeredgecolor="white")
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels(labels)
    ax.set_yscale("log")
    style(ax, "Time needed to come within a given gap of the " + ("Gurobi best plan" if exact else "best known plan"),
          "Gap target", "Minutes (log scale)")
    ax.legend(frameon=False, ncol=2)
    save(fig, OUT / "time_to_target.png")


def cmp_service(runs):
    rs = ordered(runs)
    metrics = [
        ("Delivered cars (net of transfers)", lambda r: sum(sum(t.qty) for t in r.trips)),
        ("Backordered car days", lambda r: r.cost["backorder_units"]),
        ("Stocked car days", lambda r: r.cost["holding_units"]),
        ("Unsold cars", lambda r: r.cost["unsold_units"]),
        ("Tours", lambda r: len(r.daily["tours"])),
        ("Average truck load, %", lambda r: 100 * sum(t["load"] / t["cap"] for t in r.daily["tours"]) / max(len(r.daily["tours"]), 1)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
    for ax, (title, fn) in zip(axes.flat, metrics):
        vals = [fn(r) for r in rs]
        bars = ax.barh([r.label for r in rs], vals, color=[r.color for r in rs], height=0.6)
        for bar, v in zip(bars, vals):
            ax.annotate(f"{v:,.0f}", (bar.get_width(), bar.get_y() + bar.get_height() / 2), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8)
        ax.invert_yaxis()
        ax.margins(x=0.2)
        style(ax, title, "", "", "x")
    save(fig, OUT / "service_metrics.png")


def cmp_tradeoff(runs):
    rs = ordered(runs)
    for name, pool in (("transport_vs_service", rs), ("transport_vs_service_zoom", [r for r in rs if r.key != "greedy"])):
        if len(pool) < 2:
            continue
        fig, ax = plt.subplots(figsize=(8.5, 5.6))
        for r in pool:
            x = r.cost["transport"]
            y = r.cost["holding"] + r.cost["backorder"] + r.cost["unsold"]
            ax.plot(x, y, "o", color=r.color, markersize=12, markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(r.label, (x, y), xytext=LABEL_OFFSET.get(r.key, (9, 6)), textcoords="offset points", fontsize=9)
        ax.margins(0.18)
        style(ax, "Transport cost against holding, backorder and unsold cost", "Transport cost",
              "Holding + backorder + unsold")
        save(fig, OUT / f"{name}.png")


def cmp_runtime(runs):
    best, exact, bound = ref_values(runs)
    base = exact or best
    rs = [r for r in ordered(runs) if r.key != "greedy"]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for r in ordered(runs):
        x = max(r.elapsed / 60, 1e-4)
        y = max(100 * (r.cost["total"] - base) / base, 1e-2)
        ax.plot(x, y, "o", color=r.color, markersize=12, markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(r.label, (x, y), xytext=LABEL_OFFSET.get(r.key, (9, 5)), textcoords="offset points", fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.margins(0.2)
    style(ax, "Run time against quality", "Minutes (log scale)",
          "Gap to the " + ("Gurobi best plan" if exact else "best known plan") + ", % (log scale)")
    save(fig, OUT / "runtime_vs_quality.png")


def cmp_daily(runs):
    rs = ordered(runs)
    for metric, title, name in (("short", "Backordered cars at the end of each day", "daily_backorders"),
                                ("stock", "Stock at dealers at the end of each day", "daily_stock"),
                                ("delivered", "Cars delivered per day", "daily_deliveries")):
        cols = 3
        rows = (len(rs) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(13, 3.1 * rows), sharex=True, sharey=True, squeeze=False)
        top = max(max(r.daily[metric]) for r in rs) * 1.1 + 1
        for ax, r in zip(axes.flat, rs):
            days = range(len(r.daily[metric]))
            if metric == "delivered":
                ax.bar(days, r.daily[metric], color=r.color, width=0.65)
                ax.plot(days, r.daily["demand"], color=MUTED, linewidth=1.2)
            else:
                ax.fill_between(days, r.daily[metric], color=r.color, alpha=0.12)
                ax.plot(days, r.daily[metric], color=r.color, linewidth=2)
            ax.set_ylim(0, top)
            style(ax, r.label)
        for ax in axes.flat[len(rs):]:
            ax.axis("off")
        fig.suptitle(title + (" (gray line is demand)" if metric == "delivered" else ""), x=0.02, ha="left", fontsize=12, fontweight="bold")
        save(fig, OUT / f"{name}.png")


def summary_rows(runs):
    best, exact, bound = ref_values(runs)
    base = exact or best
    rows = []
    for r in ordered(runs):
        c = r.cost
        rows.append({
            "Algorithm": r.label, "Total": c["total"], "Transport": c["transport"], "Holding": c["holding"],
            "Backorder": c["backorder"], "Unsold": c["unsold"], "Delivered": sum(sum(t.qty) for t in r.trips),
            "Transferred": sum(-q for t in r.trips for q in t.qty if q < 0),
            "Backordered car days": c["backorder_units"], "Tours": len(r.daily["tours"]),
            "Gap to exact %": 100 * (c["total"] - base) / base,
            "Gap to bound %": 100 * (c["total"] - bound) / bound if bound else None,
            "Minutes": r.elapsed / 60,
        })
    return rows


def write_summary(runs):
    rows = summary_rows(runs)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    columns = list(rows[0])
    cells = []
    for row in rows:
        line = []
        for c in columns:
            v = row[c]
            if v is None:
                line.append("")
            elif isinstance(v, str):
                line.append(v)
            elif "%" in c:
                line.append(f"{v:.1f}")
            elif c == "Minutes":
                line.append(f"{v:,.1f}")
            else:
                line.append(f"{v:,.0f}")
        cells.append(line)
    fig, ax = plt.subplots(figsize=(17, 0.6 + 0.45 * len(rows)))
    ax.axis("off")
    table = ax.table(cellText=cells, colLabels=columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.6)
    for (row, _col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        if row == 0:
            cell.set_text_props(fontweight="bold")
    save(fig, OUT / "summary_table.png")


def main():
    data, runs = load_all()
    if not runs:
        print("no results in", CACHE)
        return
    per_algorithm(data, runs)
    cmp_total(runs)
    cmp_components(runs)
    cmp_gap(runs)
    cmp_closed(runs)
    cmp_convergence(runs)
    cmp_time_to_target(runs)
    cmp_service(runs)
    cmp_tradeoff(runs)
    cmp_runtime(runs)
    cmp_daily(runs)
    write_summary(runs)
    print("plots written to", OUT, "for", ", ".join(runs))


if __name__ == "__main__":
    main()
