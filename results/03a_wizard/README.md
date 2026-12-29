# Wizard constraint translation

[All experiment results](../README.md) · [CSV index](../index.csv)

The current evaluation uses GPT-5.6 Luna for generation and GPT-6 Luna for blind review. There are five first attempts for each of four English requests, each tested on 25 inputs. Join on `case` and `rep`, adding `fixture` for each execution. The input file gives the request and fixture hashes.

`decision_agreement` checks whether both the expected and observed scores indicate satisfaction (zero) or violation (positive). Invalid outputs fail. `numeric_agreement` checks the score itself. The judge gives one verdict per program. These measures have different denominators.

All four cases yielded 475/500 correct decisions and 8/20 judge approvals. Olist, HomesForSale and LawStudents1 together yielded 375/375 and 8/15. That subset was selected after earlier experiments. All five Texas payroll programs used a sum where the request required a minimum.

The earlier GPT-4o-mini studies used three attempts per request. In the repair table, `original` gives nine inputs and `additional` gives 16. The six policies reuse some programs. Runtime-only repair substitutes the reviewed program only after a preview error. The structured development and frozen repeat are separate. The stopped GPT-4.1 setup run had no evaluation and is excluded.

## Files

| File | Rows | Level | Contents |
|---|---:|---|---|
| [luna_decisions.csv](luna_decisions.csv) | 500 | raw | GPT-5.6 Luna checker executed on one query result, with expected and observed scores |
| [luna_generated_code.csv](luna_generated_code.csv) | 20 | raw | First-attempt Python, English request and model events, including Texas payroll |
| [luna_inputs.csv](luna_inputs.csv) | 100 | settings | Frozen request and input hash for each test case |
| [luna_judgments.csv](luna_judgments.csv) | 20 | raw | Single independent GPT-6 Luna assessment of each GPT-5.6 Luna program |
| [luna_programs.csv](luna_programs.csv) | 20 | raw | Execution count and blind GPT-6 Luna verdict per generated checker |
| [luna_summary.csv](luna_summary.csv) | 6 | summary | Results per request and for the selected three and all four requests |

## Earlier

| File | Rows | Level | Contents |
|---|---:|---|---|
| [earlier/generated_code.csv](earlier/generated_code.csv) | 60 | raw | Earlier generated programs, including failed translations and structured retries |
| [earlier/original_decisions.csv](earlier/original_decisions.csv) | 108 | raw | Default GPT-4o-mini checker decisions including LawStudents1 |
| [earlier/original_summary.csv](earlier/original_summary.csv) | 7 | summary | Original three cases, replacement trio and four-case GPT-4o-mini summary |
| [earlier/repair_decisions.csv](earlier/repair_decisions.csv) | 1,800 | raw | Decision per policy, input panel, request, generation and fixture, including the original comparator |
| [earlier/repair_summary.csv](earlier/repair_summary.csv) | 84 | summary | Repair and structured generation comparisons, including the fresh repeat |
