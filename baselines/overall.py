import random, math, csv, json, re, argparse
from pathlib import Path

from .mcts import Node, reward
from .scorer import TaskScorer, tasks, refined_sql


def bounds(s, p):
    e = p["expression"]
    q = s.spec["original_sql"].strip().rstrip(";")
    tail = re.split(r"\bFROM\b", q, flags=re.I)[1]
    if "(" in e:
        tail = re.split(r"\bHAVING\b", tail, flags=re.I)[0]
        tail = re.sub(r"\bWHERE\b.*?(?=GROUP BY)", "", tail, flags=re.I | re.S)
    else:
        tail = re.split(r"\bWHERE\b|\bGROUP BY\b|\bORDER BY\b", tail, flags=re.I)[0]
        if "." not in e:
            e = '"' + e + '"'
    sub = f"(select {e} as v from {tail})"
    if p["operator"] == "IN":
        cats = [
            r[0]
            for r in s.con.execute(
                f"select distinct v from {sub} where v is not null order by v"
            ).fetchall()
        ]
        return ("cat", cats, 2 ** len(cats) - 1)
    lo, hi = s.con.execute(f"select min(v),max(v) from {sub}").fetchone()
    integer = isinstance(lo, int) and isinstance(hi, int)
    return (
        "int" if integer else "real",
        (float(lo), float(hi)),
        hi - lo + 1 if integer else 2**52,
    )


def draw(d, r, j=None):
    k, b, n = d
    if k == "cat":
        mask = r.randrange(1, n + 1)
        return tuple(v for i, v in enumerate(b) if mask >> i & 1)
    lo, hi = b
    if k == "int":
        return int(lo) + (
            r.randrange(n) if j is None else r.randrange(j * n // 4, (j + 1) * n // 4)
        )
    u = r.random()
    return lo + (hi - lo) * (u if j is None else (j + u) / 4)


def run(t, w):
    s = TaskScorer(t)
    ds = [bounds(s, p) for p in s.spec["refinable_predicates"]]
    axis = next(i for i, d in enumerate(ds) if d[0] != "cat" and d[2] >= 4)
    r = random.Random(20261001)
    counts = [0] * 4
    wins = [0] * 4
    for step in range(1, 26):
        arms = list(range(4))
        r.shuffle(arms)
        j = max(
            arms,
            key=lambda i: (
                wins[i] / counts[i] + math.sqrt(2 * math.log(step) / counts[i])
                if counts[i]
                else math.inf
            ),
        )
        a = tuple(draw(d, r, j if i == axis else None) for i, d in enumerate(ds))
        sc = s.score_values(a)
        ok = int(sc.feasible and (not t.startswith("range") or sc.distance < 1))
        counts[j] += 1
        wins[j] += ok
        record(w, s, "bandit", step, a, sc)
    r = random.Random(20261001)
    root = Node(tuple((0, d[2]) for d in ds))
    for step in range(1, 26):
        while True:
            path = [root]
            while True:
                node = path[-1].child(r)
                path.append(node)
                if not node.visits:
                    break
            point = node.rollout(r)
            a = tuple(val(d, i) for d, i in zip(ds, point))
            for node in path:
                node.blocked.add(point)
            if a != s.orig:
                break
        sc = s.score_values(a)
        for node in path:
            node.visits += 1
            node.total += reward(sc)
        record(w, s, "mcts", step, a, sc)
    s.close()


def record(w, s, method, step, a, sc):
    ok = int(sc.feasible and (not s.task_id.startswith("range") or sc.distance < 1))
    w.writerow(
        [
            s.task_id,
            method,
            20261001,
            step,
            ok,
            sc.distance,
            sc.deviation,
            json.dumps(a),
            refined_sql(s.template, a),
        ]
    )


def val(d, i):
    kind, b, n = d
    if kind == "cat":
        return tuple(x for j, x in enumerate(b) if (i + 1) >> j & 1)
    if kind == "int":
        return int(b[0]) + i
    return b[0] + (b[1] - b[0]) * i / (n - 1)


def report(out):
    from experiments.common import BENCHMARK_CATEGORIES as refs
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt

    source = Path("results/05_competitors/overall")
    archived = pd.read_csv(source / "summary.csv").set_index(["metric", "method"])
    df = pd.read_csv(out / "queries.csv")
    assert (
        len(df) == 1600 and df.groupby(["task", "method"]).step.nunique().eq(25).all()
    )
    rows = []
    for (task, method), g in df.groupby(["task", "method"]):
        family, num = task.rsplit("_", 1)
        i = int(num) - 1
        hi = refs[family]["max_dist"][i]
        lo = refs[family]["gt"][i]
        ok = g[g.feasible == 1]
        score = (
            np.clip((hi - ok.distance.min()) / (hi - lo + 1e-9), 0, 1)
            if len(ok)
            else 0.0
        )
        rows.append((task, method, int(len(ok) > 0), score))
    s = pd.DataFrame(rows, columns=["task", "method", "success", "optimality"])
    stats = []
    idx = np.random.default_rng(42).integers(0, 32, (50000, 32))
    for m, title in [
        ("optimality", "Mean optimality score"),
        ("success", "Success rate"),
    ]:
        a = s.pivot(index="task", columns="method", values=m)
        a["gemini"] = pd.read_csv(source / (m + "_queries.csv"), index_col="task")[
            "gemini"
        ]
        assert len(a) == 32 and not a.isna().any().any()
        a.to_csv(out / (m + "_queries.csv"))
        fig, ax = plt.subplots(figsize=(8.2, 5.2))
        fig.subplots_adjust(left=0.115, right=0.97, top=0.84, bottom=0.24)
        ax.set_facecolor("#f1f1f1")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="white")
        for i, key in enumerate(["gemini", "random", "mcts", "bandit"]):
            lo = hi = np.nan
            if key == "random":
                v = archived.loc[(m, key), "mean"]
            else:
                y = a[key].to_numpy()
                v = y.mean()
                lo, hi = np.quantile(y[idx].mean(1), [0.025, 0.975])
                ax.errorbar(
                    i,
                    v,
                    yerr=[[v - lo], [hi - v]],
                    fmt="none",
                    ecolor="black",
                    capsize=6,
                    lw=1.6,
                    zorder=5,
                )
            stats.append([m, key, v, lo, hi])
            ax.bar(
                i,
                v,
                width=0.59,
                color=["#2ca02c", "#999999", "#4545be", "#df0754"][i],
                edgecolor="black",
                lw=0.8,
                hatch=["xx", "", "..", "//"][i],
            )
            ax.text(
                i,
                (v if i == 1 else hi) + 0.035,
                f"{100 * v + 1e-10:.1f}%",
                ha="center",
                weight="bold",
                fontsize=13,
            )
        ax.set_xticks(
            range(4),
            ["OmniTune\n(Gemini 3 Flash)", "Random", "MCTS", "UCB1 Bandit"],
            fontsize=11,
        )
        ax.set_ylim(0, 1.13)
        ax.set_yticks(
            np.arange(0, 1.01, 0.2), ["0%", "20%", "40%", "60%", "80%", "100%"]
        )
        ax.set_ylabel(
            "Success rate" if m == "success" else "Optimality score", fontsize=12
        )
        fig.savefig(out / (m + "_plot.pdf"), bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
    pd.DataFrame(stats, columns=["metric", "method", "mean", "lower", "upper"]).to_csv(
        out / "summary.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser(
        description="Replay partitioned MCTS and UCB1 for Figure R5"
    )
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    with (out / "queries.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            "task method seed step feasible distance deviation assignment sql".split()
        )
        for t in sorted(tasks):
            run(t, w)
    report(out)


if __name__ == "__main__":
    main()
