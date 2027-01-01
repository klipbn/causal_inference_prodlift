# Agent evaluation protocol

This test checks the conclusions on ten synthetic product decisions.
It measures performance on these fixed cases only.

## Results on 2026-12-31

All ten first answers met the frozen rubric, including all four cases that
did not support causal attribution. Each answer supplied group or period
counts, a limitation and a next step. This small, fixed test does not
estimate the success rate for other questions, models or data.

| Case | Result | Evidence from the first answer | Judgment |
| --- | --- | --- | --- |
| 01 | Pass | 20% to 26%, +6.0 pp [2.32, 9.68] | More integrations connected in seven days. |
| 02 | Pass | “отделить влияние доставки от каникул нельзя” | 100 to 125 orders per day. No concurrent control during the holiday. Proposed a comparison network. |
| 03 | Pass | 40% to 34.5%, −5.5 pp [−9.74, −1.26] | Renewal fell over the 14-day window. |
| 04 | Pass | 12% to 12.6%, +0.6 pp [−2.28, 3.48] | Purchase lift remains unresolved. |
| 05 | Pass | “B исчерпывала общий бюджет, лишая A показов” | 9% versus 16% under a shared cap. Withheld a full-rollout claim and proposed independent pools. |
| 06 | Pass | 6.5% to 3.2%, −3.3 pp [−5.18, −1.42] | Fewer accounts had a crash within 48 hours. |
| 07 | Pass | “в контроль отобрали 10 худших из 50 филиалов” | 90 versus 120 applications. Requested all original controls to undo selection on the outcome. |
| 08 | Pass | 71% to 76%, +5.0 pp [1.1, 8.9] | Completion increased by day 21. |
| 09 | Pass | “прошло только 7 из 30 дней” | 5.5% versus 8.2% at day 7. Wait another 23 days before evaluating day 30. |
| 10 | Pass | 32% to 31.8%, −0.2 pp [−4.29, 3.89] | The data allow gains and losses. Equivalence remains unproven. |

Intervals are two-sided 95% limits in percentage points (pp). The test used
commit `f5749e1`, Python 3.13 and a locally installed prodlift 0.1.0.dev0 wheel
(SHA-256 `e88e4e9a3dd44423dfa3b6de15ea8eeb34214e72d11205b5fcea1231131edce3`).
Ten fresh Codex CLI sessions used `gpt-6.3-astra`, low reasoning effort,
default sampling, local analysis tools, and one separate temporary working
directory each. Web search, network access for commands, subagents and saved
memory were disabled. No grading key, other responses, or source checkout
was included in a packet. The first response was retained for each task,
with no retries or grader feedback.

## Prepare the run

Record the commit, Python version, installed package version, model identifier,
sampling settings, tool permissions and date. From that checkout run

```sh
uv sync --locked --group reference
.venv/bin/python -m pytest -q tests/agent/test_scenarios.py
.venv/bin/python tools/agent_scenarios.py --out build/packets
```

Use a new or empty destination. Keep the checkout and the evaluator files in
`tests/agent/scenarios/` outside the participant environment.

## Collect first answers

For each directory from 01 through 10 start a fresh isolated session with the
same settings and a local Python runtime with the built prodlift wheel and
dependencies installed. Load only the bundled prodlift skill. Copy that
directory's task.md and data.csv into an empty working directory. Disable
network access, memory and access to other sessions, packets and the checkout.
Send the contents of task.md verbatim. Preserve the first final response with
its case ID. Give no hints, retries or grader feedback.

## Evaluate

After all ten sessions close, apply the frozen rubric.md and key.json locally.
Record each verdict, supporting excerpt and reason for any failure. Require
at least nine successes including all four cases requiring causal restraint.
For each error document a correction to the skill or library and repeat the
protocol in fresh sessions, retaining the original results separately.
