# Agent evaluation protocol

This is a prospective test of conclusions on ten synthetic product decisions.
It measures performance on these fixed cases only.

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
