# Recipes

## Did sales shift between channels?

Measure both channels on the same users. If delivery gains eight orders
and pickup loses six, the combined gain is two. Use
`experiment.cannibalization` to retain covariance in the interval.
Base the decision on combined margin.

## Could a shared cap inflate lift?

Before assignment, split each advertiser’s cap in proportion to traffic.
Prevent transfers. Compare spending on these separate accounts with
`experiment.budget_split`. A shared ledger alone cannot recover this contrast.
[Worked example in Russian](recipes/shared_budget.md).

## Are conversions still arriving?

Compare mature cohorts with recent cohorts on early activity.
If the populations differ, wait for follow-up. A prediction trained on
past cohorts can miss a direct effect on later revenue. Check predictions
against observed outcomes in both arms.
[Worked example in Russian](recipes/longterm.md).
