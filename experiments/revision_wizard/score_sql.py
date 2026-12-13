"""Check generated derived bounds against an independent Pandas group-by oracle."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import duckdb
import pandas as pd

if __package__:
    from .generate_sql import (
        OUT,
        RESULTS,
        ROOT,
        SQL_TASKS,
        add_prompt_options,
        extract_sql,
        output_name,
    )
else:
    from generate_sql import (
        OUT,
        RESULTS,
        ROOT,
        SQL_TASKS,
        add_prompt_options,
        extract_sql,
        output_name,
    )


def load_tables():
    root = ROOT / "datasets/tcph_files"
    full = {
        name: pd.read_csv(root / (name + ".csv" + (".gz" if name == "lineitem" else "")))
        for name in ["customer", "orders", "supplier", "lineitem"]
    }
    fixture = {
        "customer": pd.DataFrame(
            {"CUSTKEY": [1, 2, 3, 4], "MKTSEGMENT": ["A", "A", "B", "B"], "ACCTBAL": [10, 7, 1, 8]}
        ),
        "orders": pd.DataFrame(
            {
                "CUSTKEY": [1, 1, 1, 2, 2, 3, 4, 4, 4, 4],
                "TOTALPRICE": [10, 30, 50, 150, 250, 9000, 400, 400, 400, 400],
                "ORDERSTATUS": ["F", "F", "F", "O", "O", "F", "X", "X", "X", "X"],
                "ORDERPRIORITY": ["low", "low", "high", "low", "low", "low", "low", "low", "low", "low"],
            }
        ),
        "supplier": pd.DataFrame({"SUPPKEY": [1, 2, 3], "NAME": ["S1", "S1", "S3"]}),
        "lineitem": pd.DataFrame(
            {
                "SUPPKEY": [1, 1, 1, 1, 2, 2, 3, 3],
                "QUANTITY": [10, 9, 8, 1, 9, 9, 8, 1],
                "SHIPMODE": ["AIR", "AIR", "TRUCK", "AIR", "AIR", "RAIL", "TRUCK", "RAIL"],
                "DISCOUNT": [0.02, 0.06, 0.8, 0.9, 0.1, 0.22, 0.95, 0.55],
            }
        ),
    }
    return {"full": full, "fixture": fixture}


def gold_bounds(task, tables, global_where=False):
    if task in ("complex_05", "complex_08"):
        joined = tables["orders"].merge(tables["customer"], on="CUSTKEY")
        if task == "complex_08" and not global_where:
            joined = joined[joined.ORDERSTATUS.isin(["F", "O"]) & (joined.ACCTBAL >= 5)]
        keys = ["MKTSEGMENT", "CUSTKEY"] if task == "complex_05" else ["MKTSEGMENT", "ORDERPRIORITY"]
        value = "TOTALPRICE"
    else:
        joined = tables["lineitem"].merge(tables["supplier"], on="SUPPKEY")
        if task == "complex_07" and not global_where:
            joined = joined[joined.SHIPMODE.isin(["AIR", "RAIL"]) & (joined.QUANTITY >= 5)]
        keys = ["NAME", "SUPPKEY"] if task == "complex_06" else ["NAME", "SHIPMODE"]
        value = "DISCOUNT"
    g = joined.groupby(keys, dropna=False)
    result = {}
    for target, s in [("count", g.size()), ("average", g[value].mean())]:
        result[target] = [float(s.min()), float(s.max())]
    return result


def legal_extrema(task, tables):
    candidates = []
    if task == "complex_07":
        joined = tables["supplier"].merge(tables["lineitem"], on="SUPPKEY")
        # Every shipmode subset is a union of disjoint supplier/shipmode groups.
        for q in range(11):
            grouped = joined[joined.QUANTITY >= q].groupby(["NAME", "SHIPMODE"])
            candidates.append((grouped.size(), grouped.DISCOUNT.mean()))
    else:
        joined = tables["customer"].merge(tables["orders"], on="CUSTKEY")
        for acct in range(11):
            for statuses in [["F"], ["O"], ["F", "O"]]:
                df = joined[joined.ORDERSTATUS.isin(statuses) & (joined.ACCTBAL >= acct)]
                grouped = df.groupby(["MKTSEGMENT", "ORDERPRIORITY"])
                candidates.append((grouped.size(), grouped.TOTALPRICE.mean()))
    return {
        kind: [float(min(s[i].min() for s in candidates)), float(max(s[i].max() for s in candidates))]
        for i, kind in enumerate(["count", "average"])
    }


def read_bounds(con, query):
    """Only execute one SELECT in the in-memory connection with external access disabled."""
    statements = con.extract_statements(query)
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise ValueError("Expected a single SELECT statement")
    return con.execute(query).fetchmany(2)


def main():
    parser = argparse.ArgumentParser()
    add_prompt_options(parser)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument(
        "--archived",
        action="store_true",
        help="Replay the checked-in 03b responses without calling a model.",
    )
    args = parser.parse_args()
    name = output_name(args.baseline)
    dest = args.output_dir
    if args.archived:
        archive = RESULTS / "03b_auxiliary_sql/generations.csv"
        with archive.open(encoding="utf-8", newline="") as stream:
            records = [
                dict(
                    task=row["task"],
                    target=row["target"],
                    rep=int(row["rep"]),
                    raw=row["raw_output"],
                    sql=row["sql"],
                )
                for row in csv.DictReader(stream)
                if row["prompt_version"] == name
            ]
        dest = dest / "archived"
        dest.mkdir(parents=True, exist_ok=True)
    else:
        records = [json.loads(p.read_text()) for p in sorted((dest / name).glob("*.json"))]
    if not records:
        parser.error(f"No saved responses for {name}. Run generate_sql.py or pass --archived.")
    sources = load_tables()
    references = {}
    outputs = []
    for dataset, tables in sources.items():
        con = duckdb.connect(config={"threads": 1, "enable_external_access": False})
        for table_name, df in tables.items():
            con.register(table_name, df)
        gold = {task: gold_bounds(task, tables) for task in SQL_TASKS}
        references[dataset] = gold
        for r in records:
            wanted = gold[r["task"]][r["target"]]
            blocks = re.findall(r"```(?:sql)?\s*\n(.*?)```", r.get("raw", ""), re.I | re.S)
            query = extract_sql(r.get("raw") or r.get("sql", ""))
            entry = dict(
                task=r["task"],
                target=r["target"],
                rep=r["rep"],
                dataset=dataset,
                expected=wanted,
                executed=False,
                correct=False,
                extracted_fence=bool(blocks),
                raw_executable=False,
                retained_having=bool(re.search(r"\bHAVING\b", query, re.I)),
            )
            if not r.get("sql"):
                entry["error"] = r.get("error", "no SQL")
            else:
                try:
                    # The original audit stripped an outer fence before testing executability.
                    original = re.sub(
                        r"^\s*```(?:sql)?\s*|\s*```\s*$", "", r.get("raw") or r["sql"], flags=re.I
                    ).strip()
                    if query != original:
                        try:
                            read_bounds(con, original)
                            entry["raw_executable"] = True
                        except (duckdb.Error, ValueError):
                            pass
                    actual = read_bounds(con, query)
                    if query == original:
                        entry["raw_executable"] = True
                    entry["executed"] = True
                    if len(actual) == 1 and len(actual[0]) == 2:
                        numbers = [float(n) if n is not None else None for n in actual[0]]
                        entry["observed"] = numbers
                        entry["correct"] = all(
                            v is not None and math.isclose(v, w, rel_tol=0.0, abs_tol=1e-8)
                            for v, w in zip(numbers, wanted)
                        )
                    else:
                        entry["error"] = "wrong result shape"
                except Exception as err:
                    entry["error"] = type(err).__name__ + ": " + str(err)
            outputs.append(entry)
        con.close()
    references["full_across_legal_where_settings"] = {
        task: legal_extrema(task, sources["full"]) for task in SQL_TASKS[-2:]
    }
    (dest / "sql_reference.json").write_text(json.dumps(references, indent=2) + "\n")
    (dest / (name + "_scores.json")).write_text(json.dumps(outputs, indent=2) + "\n")
    df = pd.DataFrame(outputs)
    print(df.groupby(["dataset", "task"])[["executed", "correct", "retained_having"]].sum())
    paired = df.groupby(["task", "target", "rep"]).correct.all()
    print(f"Correct on both: {paired.sum()}/{len(paired)}")
    print(references["full_across_legal_where_settings"])


if __name__ == "__main__":
    main()
