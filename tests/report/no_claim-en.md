# No causal conclusion · Group difference 2.00 [1.00 – 3.00] · 95%.

## Scale

- &lt;script&gt;alert("x")&lt;/script&gt;

- orders · ATT

- Observed · —

- Counterfactual · —

- Absolute change · 2.00 \[1.00 – 3.00\]

- Relative change (ratio) · —

- Cumulative change · —

## Net proceeds

- Illustrative scenario only. The data do not establish causation.

- P10 · 13.5 RUB

- P50 · 20.0 RUB

- P90 · 26.5 RUB

- Break-even change · 0

## Evidence and limitations

- The difference does not establish causation.

- Historical false positive rate (10 runs) · 0.2

- False positives exceeded 10% in historical runs. Inspect the comparison group.

## Related metrics

- Cannibalization was not checked.

## Next step

- Review the design and address failed checks.

## Method and provenance

- did.att_gt

- Parameters · {}

- Specifications evaluated · 1

- Primary declared before estimation · Yes

- Version · 0.1.0.dev0

- Data fingerprint · <fingerprint>

## Study journal

    {"event": "create", "fingerprint": "<fingerprint>", "method": null, "number": 1, "params": {"assignment": "staged", "shared_budget": null}, "previous": "<previous>", "time": "<time>", "version": "0.11.0.dev0"}

    {"event": "declare", "fingerprint": "<fingerprint>", "method": "did.att_gt", "number": 2, "params": {"params": {}, "robustness": [], "source": "g", "start": "4"}, "previous": "<previous>", "time": "<time>", "version": "0.11.0.dev0"}

    {"event": "run", "fingerprint": "<fingerprint>", "method": "did.att_gt", "number": 3, "params": {"aggregate": "simple", "anticipation": 0, "balance_horizon": null, "bands": "pointwise", "base": "varying", "control": "not_yet", "level": 0.95, "method": "dr", "seed": 0}, "previous": "<previous>", "time": "<time>", "version": "0.11.0.dev0"}
