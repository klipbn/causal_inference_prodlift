# Panel estimates

The first four keys use mpdta.csv. The last three use other_panel.csv with the same definitions. Both are complete balanced panels. Unit i is countyreal, t is year, Y is lemp and G is first.treat with zero recoded conceptually to infinity. Treatment is absorbing, D_it = 1[t >= G_i]. M = sum D_it counts exposed observations. Each row has weight one. No covariates enter. Causal interpretations of the DiDs assume no anticipation, no spillovers and parallel untreated trends for the compared groups.

## Output order and sources

1. **did.att_gt**, position 1, overall ATT. For each finite g and t >= g, form changes C_i = Y_it − Y_i,g−1. Subtract mean C among G > t (including never treated) from mean C among G = g to get A_gt. Return sum over those pairs of n_g A_gt / M, where n_g counts units in cohort g. This weights longer exposure more heavily. See [Callaway and Sant’Anna, preprint, Assumption 5 and Theorem 1](https://arxiv.org/abs/1803.09015), with zero anticipation and the requested simple aggregation.
2. **did.two_by_two**, position 1, mean of Y_2006 − Y_2005 for G = 2006 minus the same mean for never-treated units. This is the unconditional panel DiD in [Sant’Anna and Zhao, preprint, section 2](https://arxiv.org/abs/1812.01723).
3. **did.imputation**, position 1, mean treated residual. Assume an additive untreated mean a_i + b_t and no anticipation. Minimize sum over D = 0 of (Y_it − a_i − b_t)² with first b fixed at zero. For given b, a_i is the untreated within-unit mean of Y_it − b_t. Substituting this into least squares gives the reduced period equations used in the script. Return sum over D = 1 of (Y_it − fitted a_i − fitted b_t) / M. See [Borusyak, Jaravel and Spiess, preprint, imputation representation](https://arxiv.org/abs/2108.12419).
4. **did.twfe**, position 1, full-panel treatment coefficient. For each of D and Y subtract both unit and period means and add the grand mean, obtaining x and z respectively. With S = sum x², return B = sum(xz)/S. This is the static fixed effects regression specified in the study. See [de Chaisemartin and D’Haultfœuille, article](https://doi.org/10.1257/aer.20181169). With heterogeneous effects this coefficient need not equal the exposed-cell ATT.

   Position 2 is the unit-clustered CR1 standard error. Let s_i = sum over t of x_it (z_it − B x_it). For U units, T periods and N = UT rows, return sqrt[(U/(U−1)) ((N−1)/(N−K)) sum_i s_i²] / S. The study specifies K = 1 + T, excluding nested unit effects. Clusters are assumed independent with arbitrary within-unit dependence.
5. **other:did.att_gt**, position 1, overall ATT as in 1.
6. **other:did.imputation**, position 1, mean treated residual as in 3.
7. **other:did.twfe**, positions 1 and 2, coefficient and CR1 standard error as in 4.
