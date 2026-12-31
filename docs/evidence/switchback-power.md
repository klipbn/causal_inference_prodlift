# Switchback carryover power at 12 blocks

The one-market target of power above 50% is unattainable for a valid 5%
randomization test in this scenario. `switchback.randomization_test` remains
experimental. A failure to reject cannot establish that carryover ends at lag one.

## Which observations distinguish the hypotheses?

Each independent market has 60 periods in 12 blocks. Labels are fair independent
coins or uniformly balanced within market. Before treatment, labels are zero.
The alternative is `Y[t] = D[t] + D[t-1] + D[t-2] + ε[t]` with independent
standard normal errors independent of assignment. The null allows arbitrary
time-specific responses to the current and previous labels, without anticipation.
Size must hold for every such fixed potential-outcome table, hence also for
any assignment-independent mixture of these tables.

At a block's first period the previous label gives the lag-two label. From
the third period onward the current label gives it. Only the second period
after each of 11 boundaries exposes an older label. Construct a null matching
the alternative everywhere else. At those 11 positions replace the lag-two
term by an independent normal draw of mean 0.5 and variance 0.25, fixed before
assignment. This is a valid null even with balanced assignment.

## Exact upper bound

Subtract the current and previous labels and 0.5 at each exposed position,
then multiply by the sign `2 D[t-2] - 1`. Conditional on any schedule the
resulting n coordinates X are independent N(0, 1.25) under this null and
N(0.5, 1) under the alternative (second parameter is variance). All other
likelihood factors cancel, including the schedule probability. Thus the same
likelihood ratio applies jointly, without assuming conditional size per schedule.

Completing the square gives `log L = constant - 0.1 S` with
`S = Σ (X - 2.5)²`. Under the null S/1.25 has a noncentral chi-square law
with n degrees of freedom and noncentrality 5n. Under the alternative S has
noncentrality 4n and the same degrees of freedom. By Neyman–Pearson even the
most powerful simple-vs-simple test rejects only in the lower tail. Writing
F for the noncentral chi-square CDF, every valid test has power at most

```text
F(n, 4n, 1.25 × quantile(n, 5n, 0.05)).
```

For n = 11 the quantile is 42.17084060 and the bound is 0.46216345.
The separate fair-coin mixture and rounded convolution in
`single_market_power_bound` give a consistent upper bound of 0.463645.
Neither calculation requires the implemented statistic or a two-sided test.
A null imposing a known stationary response would change the problem.

## Why six markets pass

Six markets provide 66 exposed positions. The bound rises to 0.992635,
which alone does not establish power. The implemented test holds alternate
blocks fixed and pools six free labels per market, giving 36 contrasts
instead of six. In one balanced market with k treated free blocks there are
only C(6,k) schedules. At k = 3 the complement ties, so the minimum possible
two-sided p across counts is 1/15. Independent markets multiply the numbers
of admissible schedules and add independent evidence.

With 2,000 repetitions, power was 8.65% (random) and 0% (balanced) for one
market, versus 64.25% and 67.65% for six. Reproduce both strict expected
failures, size checks and the analytic bound with

```sh
PRODLIFT_RUNS=2000 .venv/bin/pytest -qs tests/coverage/test_switchback_randomization.py
```
