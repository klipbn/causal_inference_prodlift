# Trial calculations

Positions are one-based. For both files let T indicate nonzero treat, Y be re78,
X be re75 and D be educ. Write ΔV for the treated mean minus the control
mean. Absolute means a signed difference in original units. Both arms must
have observations. Each row receives equal weight.

## Output order

1. `experiment.mean` gives (1) ΔY and (2) Welch SE
   √(s₁²/n₁ + s₀²/n₀), adding independent arm mean variances.
   Each sample variance uses nₐ−1 degrees of freedom.
2. `experiment.ratio` gives (1) (Σ₁Y)/(Σ₁D) − (Σ₀Y)/(Σ₀D).
   Both denominator totals must be nonzero.
3. `experiment.cuped` gives (1) ΔY − θΔX. Minimizing pooled squared
   residuals with an intercept gives θ = Σ(X−X̄)(Y−Ȳ)/Σ(X−X̄)².
   Subtracting θ(X−X̄) from each outcome cancels the common centering
   term in the contrast. The slope uses all rows before arm splitting.
4. `experiment.cace` gives (1) ΔY/ΔE with exposure E=T for NSW.
   Under random assignment, exclusion, no interference and monotonicity,
   ΔE estimates the complier fraction and ΔY estimates that fraction
   times the complier effect. The first stage must be nonzero.
5. `experiment.cluster` gives (1) ΔY and (2) CR1 SE.
   Regressing Y on an intercept and T gives arm means as fitted values.
   For each cluster sum the signed residuals
   h_g = Σᵢ∈g (2Tᵢ−1)(Yᵢ−Ȳ_Tᵢ)/n_Tᵢ.
   These are the cluster contributions to the slope after applying the
   inverse design cross-product. For G independent clusters and N rows,
   SE = √[G(N−1)Σh_g²/((G−1)(N−2))]. Each NSW row forms a cluster.
6. `design.srm` gives (1) the upper-tail probability for Pearson's
   statistic S = Σ(O−50350)²/50350 with O equal to 50000 and 50700.
   The fixed equal split leaves one degree of freedom, giving erfc(√(S/2)).
7. `uplift.qini` gives (1) normalized Qini AUC and (2) normalized AUUC.
   Let B indicate Y>0. Sort descending by −X and include the origin and
   every complete tie block endpoint. At prefix size k let rₐ be the
   fraction with B=1 in arm a, zero for an absent arm. Qini height is
   n₁(k)(r₁−r₀) and uplift height is k(r₁−r₀). For either curve H use
   trapezoid area minus NH(N)/2, divided by the same excess area for
   its perfect ranking. Perfect Qini sorts by B(2T−1), allowing negative
   effects. Perfect uplift sorts by 2·I(B=T)+L, where L=B if control
   responders outnumber treated nonresponders and L=T otherwise.
   Both ideal rankings use descending scores and the same tie rule.
8. The final five keys are `other:experiment.mean`, `other:experiment.ratio`,
   `other:experiment.cuped`, `other:experiment.cace` and
   `other:experiment.cluster`, with positions as in items 1–5.
   Refit all quantities on other_trial using exposed for E and group
   for clusters. Assignment still defines both arms.

## Sources and access

Consulted the [delta method preprint](https://ar5iv.labs.arxiv.org/html/1803.06336)
for metric context, the [cluster inference preprint, equation 8](https://arxiv.org/html/2205.03285)
for CR1, the [IV working paper abstract](https://www.nber.org/papers/t0136)
for causal interpretation, and official [Welch docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html)
and [Pearson docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chisquare.html)
for test definitions.

The following supplied references were inaccessible for direct formula
verification. The calculations above use the study specifications and
standard definitions, including the stated assumptions for perfect rankings.

- [Welch article](https://doi.org/10.1093/biomet/34.1-2.28)
- [CUPED article](https://doi.org/10.1145/2433396.2433413)
- [IV article](https://doi.org/10.2307/2951620)
- [SRM article](https://doi.org/10.1145/3292500.3330722)
- [Qini docs](https://www.scikit-uplift.org/en/latest/api/metrics/qini_auc_score.html)
  and [uplift docs](https://www.scikit-uplift.org/en/latest/api/metrics/uplift_auc_score.html)
