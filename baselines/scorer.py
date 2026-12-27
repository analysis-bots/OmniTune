"""Assignment-only subset of the archived hill-climbing scorer.
Load the published CSV manifest to reproduce runs without private experiment modules.
"""

import csv, itertools, math, json, re
from decimal import Decimal
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
import duckdb
import numpy as np

DATA = Path("results/00_benchmarks")
with (DATA / "tasks.csv").open() as h:
    tasks = {r["task_id"]: r for r in csv.DictReader(h)}
for t in tasks.values():
    for k in ["refinable_predicates", "tables", "output_constraints"]:
        t[k] = json.loads(t[k])
    t["success_threshold_epsilon"] = float(t["success_threshold_epsilon"])
    t["nominal_grid_size"] = int(t["nominal_grid_size"])
with (DATA / "datasets.csv").open() as h:
    MANIFEST = dict(tasks=tasks, files={r["path"]: r for r in csv.DictReader(h)})


def domain(p):
    d = p["domain"]
    if "categories" in d:
        return [
            tuple(sorted(c))
            for size in range(1, len(d["categories"]) + 1)
            for c in itertools.combinations(d["categories"], size)
        ]
    if "valid_values" in d:
        return sorted(set(d["valid_values"]))
    lo, hi, step = (Decimal(str(d[k])) for k in ("min", "max", "step"))
    return [float(lo + i * step) for i in range(int((hi - lo) / step) + 1)]


def predicate_distance(a, b):
    if isinstance(b, tuple):
        return 1 - len(set(a) & set(b)) / len(set(a) | set(b))
    return abs(a - b) / abs(b)


def refined_sql(spec, values):
    sql = spec["original_sql"].strip().rstrip(";")
    for p, v in zip(spec["refinable_predicates"], values):
        expr = re.escape(p["expression"]).replace(r"\ ", r"\s+")
        op = re.escape(p["operator"])
        pattern = rf'(?i)("?{expr}"?\s*{op}\s*)'
        if isinstance(v, tuple):
            literal = "(" + ", ".join("'" + x.replace("'", "''") + "'" for x in v) + ")"
            pattern += r"\([^)]*\)"
        else:
            literal = str(v)
            pattern += r"-?\d+(?:\.\d+)?"
        sql, count = re.subn(pattern, lambda m: m[1] + literal, sql)
        assert count == 1, (p, sql)
    return sql


def context(task_id):
    from experiments.common import BENCHMARK_CATEGORIES

    family, i = task_id.rsplit("_", 1)
    return BENCHMARK_CATEGORIES[family]["tasks"][int(i) - 1], MANIFEST["tasks"][task_id]


def original_values(spec):
    return tuple(
        tuple(sorted(v)) if isinstance(v, list) else v
        for v in (p["original_value"] for p in spec["refinable_predicates"])
    )


def gold_violation(task, result):
    if result.empty:
        return math.inf
    if any(
        hasattr(c, "query") and not math.isfinite(c.query(result))
        for c in task.output_constraints
    ):
        return math.inf
    return float(np.mean([c.evaluate(result) for c in task.output_constraints]))


@dataclass(frozen=True)
class Score:
    feasible: bool
    deviation: float
    distance: float
    status: str

    def rank(self):
        if self.feasible:
            return 0, round(self.distance, 12), round(self.deviation, 12)
        return 1, round(self.deviation, 12), round(self.distance, 12)


class TaskScorer:
    def __init__(self, task_id):
        self.task_id = task_id
        self.task, self.spec = context(task_id)
        self.orig = original_values(self.spec)
        self.domains = [domain(p) for p in self.spec["refinable_predicates"]]
        assert all(v in d for v, d in zip(self.orig, self.domains))
        # Three benchmark queries spell their categorical singleton as equality.
        self.template = self.spec.copy()
        sql = self.template["original_sql"]
        for p in self.spec["refinable_predicates"]:
            if p["operator"] == "IN":
                expr = re.escape(p["expression"])
                sql = re.sub(
                    rf'("?{expr}"?)\s*=\s*(\x27[^\x27]*\x27)',
                    r"\1 IN (\2)",
                    sql,
                    flags=re.I,
                )
        self.template["original_sql"] = sql
        self.con = duckdb.connect(config={"threads": 1})
        tables = (
            self.task.df if isinstance(self.task.df, dict) else {"df": self.task.df}
        )
        for name, frame in tables.items():
            self.con.register(
                "source_df", frame.assign(__source_row=np.arange(len(frame)))
            )
            self.con.execute(f"CREATE TABLE {name} AS SELECT * FROM source_df")
        self.orig_rows = set()
        if task_id.startswith("range"):
            self.orig_rows = set(self.con.execute(sql).df()["__source_row"])
        # Isolate caches per task so the dataframes/connections can be released.
        self.score_values = lru_cache(maxsize=None)(self._score_values)

    def close(self):
        self.con.close()
        self.score_values.cache_clear()

    def _score_values(self, assignment):
        sql = refined_sql(self.template, assignment)
        if self.task_id.startswith("top_k"):
            sql += ", __source_row ASC LIMIT 10"
        result = self.con.execute(sql).df()
        deviation = gold_violation(self.task, result)
        if self.task_id.startswith("range"):
            ids = set(result["__source_row"])
            distance = 1 - len(ids & self.orig_rows) / len(ids | self.orig_rows)
        else:
            distance = sum(
                predicate_distance(v, o) for v, o in zip(assignment, self.orig)
            )
            if self.task_id.startswith("diversity"):
                distance /= len(assignment)
        ok = bool(
            len(result) and deviation <= self.spec["success_threshold_epsilon"] + 1e-12
        )
        return Score(ok, deviation, distance, "ok" if ok else "infeasible")
