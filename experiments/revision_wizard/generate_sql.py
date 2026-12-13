"""Generate auxiliary SQL for the eight aggregate targets in experiment 03b."""

import argparse
import concurrent.futures
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from opro.opro_prompt_templates import AUXILIARY_SQL_BASELINE, AUXILIARY_SQL_TEMPLATE  # noqa: E402

OUT = ROOT / "output/revision_wizard"
RESULTS = ROOT / "results"
if not RESULTS.exists() and (ROOT / "output/github_results").is_dir():
    RESULTS = ROOT / "output/github_results"
SQL_TASKS = tuple(f"complex_{i:02d}" for i in range(5, 9))
MODEL = "gpt-4o-mini"  # Original 03b experiment settings.


def build_prompt(sql, target, *, baseline=False):
    """Format the prompt for a caller-supplied SQL aggregate expression."""
    template = AUXILIARY_SQL_BASELINE if baseline else AUXILIARY_SQL_TEMPLATE
    return template.format(sql=sql, target=target)


def load_queries():
    path = RESULTS / "00_benchmarks/tasks.csv"
    if path.exists():
        with path.open(newline="", encoding="utf-8") as stream:
            return {r["task_id"]: r["original_sql"] for r in csv.DictReader(stream)}
    # Older local experiment checkouts used the JSON task manifest.
    tasks = json.loads((ROOT / "experiments/EDBT_REVISION_WORKLOAD.json").read_text())["tasks"]
    return {key: task["original_sql"] for key, task in tasks.items()}


def extract_sql(content):
    """Recover the single SQL block, including when the model added a preamble."""
    blocks = re.findall(r"```(?:sql)?\s*\n(.*?)```", content, re.I | re.S)
    if len(blocks) == 1:
        return blocks[0].strip()
    return re.sub(r"^\s*```(?:sql)?\s*|\s*```\s*$", "", content, flags=re.I).strip()


def add_prompt_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--baseline", action="store_true", help="Use the original 03b control prompt.")
    group.add_argument("--explicit", action="store_true", help="Use the improved prompt (default).")


def output_name(baseline):
    return "sql" if baseline else "sql_explicit"


def generate_one(client, directory, task, target, rep, prompt):
    path = directory / f"{task}_{target}_{rep}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["prompt"] != prompt:
            raise ValueError(f"Cached prompt differs in {path}. Choose a fresh output directory.")
        if saved.get("sql"):
            return
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=1000,
    )
    choice = response.choices[0]
    raw = choice.message.content or ""
    result = dict(
        task=task,
        target=target,
        rep=rep,
        prompt=prompt,
        model=response.model,
        sql=extract_sql(raw),
        raw=raw,
        usage=response.usage.model_dump(),
        finish_reason=choice.finish_reason,
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_prompt_options(parser)
    parser.add_argument("--preview", action="store_true", help="Print prompts without calling the API.")
    parser.add_argument("--output-dir", type=Path, default=OUT, help="Parent of the two prompt caches.")
    args = parser.parse_args()
    queries = load_queries()
    jobs = []
    for task in SQL_TASKS:
        sql = queries[task]
        # Each of the four frozen 03b queries has one AVG expression and COUNT(*).
        avg = re.search(r"AVG\([^)]+\)", sql, re.I).group()
        for target, attr in (("count", "COUNT(*)"), ("average", avg)):
            prompt = build_prompt(sql, attr, baseline=args.baseline)
            if args.preview:
                print(f"--- {task} / {target} ---\n{prompt}")
            jobs.extend((task, target, rep, prompt) for rep in (1, 2, 3))
    if args.preview:
        return

    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(ROOT / ".env")
    directory = args.output_dir / output_name(args.baseline)
    directory.mkdir(parents=True, exist_ok=True)
    with OpenAI(timeout=45, max_retries=1) as client:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda job: generate_one(client, directory, *job), jobs))


if __name__ == "__main__":
    main()
