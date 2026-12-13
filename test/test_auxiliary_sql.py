"""Offline regression checks for the prompt and SQL extraction used by study 03b."""

import argparse
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from experiments.revision_wizard import generate_sql as aux


class AuxiliarySQLTest(unittest.TestCase):
    def test_default_prompt_and_original_control(self):
        sql = (
            "SELECT a, b, AVG(x) FROM t JOIN u USING (id) WHERE flag = 1 "
            "GROUP BY a, b HAVING COUNT(*) >= 2 AND AVG(x) < 10"
        )
        control = aux.build_prompt(sql, "AVG(x)", baseline=True)
        self.assertEqual(
            aux.build_prompt(sql, "AVG(x)"),
            (
                "Remove the entire HAVING clause, including conditions on other aggregates. "
                "Keep the original FROM, JOIN, WHERE and all GROUP BY keys. "
                "Materialize the target expression once per group in a subquery, then compute "
                "MIN and MAX of that subquery column in an outer SELECT.\n\n" + control
            ),
        )
        self.assertTrue(control.endswith("Derived attribute: AVG(x)\n\nOriginal query:\n" + sql))

    def test_default_and_explicit_use_the_same_cache(self):
        parser = argparse.ArgumentParser()
        aux.add_prompt_options(parser)
        for options, expected in [
            ([], "sql_explicit"),
            (["--explicit"], "sql_explicit"),
            (["--baseline"], "sql"),
        ]:
            self.assertEqual(aux.output_name(parser.parse_args(options).baseline), expected)

    def test_fenced_sql_and_cache(self):
        sql = "SELECT MIN(n), MAX(n) FROM (SELECT COUNT(*) AS n FROM t GROUP BY a)"
        raw = "Here is the query.\n```sql\n" + sql + "\n```\nExplanation."
        self.assertEqual(aux.extract_sql(sql), sql)
        client = Mock()
        call = client.chat.completions.create
        choice = SimpleNamespace(message=SimpleNamespace(content=raw), finish_reason="stop")
        call.return_value = SimpleNamespace(choices=[choice], model="mock", usage=Mock())
        call.return_value.usage.model_dump.return_value = {}
        prompt = aux.build_prompt("SELECT a FROM t GROUP BY a HAVING COUNT(*) > 1", "COUNT(*)")
        with TemporaryDirectory() as temp:
            args = (client, Path(temp), "complex_05", "count", 1)
            aux.generate_one(*args, prompt)
            aux.generate_one(*args, prompt)
            call.assert_called_once()
            self.assertEqual(call.call_args.kwargs["messages"], [{"role": "user", "content": prompt}])
            saved = json.loads((Path(temp) / "complex_05_count_1.json").read_text())
            self.assertEqual(saved["sql"], sql)
            self.assertEqual(saved["raw"], raw)
            with self.assertRaises(ValueError):
                aux.generate_one(*args, "different prompt")


if __name__ == "__main__":
    unittest.main()
