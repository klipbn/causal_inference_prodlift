# Independent study calculations

Positions below are one-based and follow results.json. Inputs are the supplied CSV and the constants in study.txt. The links identify the definitions consulted directly. Several original DOI pages were inaccessible, so the derivations also use public preprints and method documentation.

## sens.ovb

Use all 1,276 complete observations with equal weights. Let y be peacefactor and X contain directlyharmed first, then age, farmer_dar, herder_dar, pastvoted, hhsize_darfur and female. Subtract each village's column means from y and X to obtain Y and Z. This projects out the intercept and all village contrasts. The residual degrees of freedom are d = 1276 − 486 − rank(Z) = 783.

1. The directlyharmed coefficient b is the first entry of the least-squares solution β minimizing ‖Y − Zβ‖².
2. The classical standard error s is the square root of the first diagonal entry of (ZᵀZ)⁻¹ times the residual mean square, with both factors inside the square root. The mean square is ‖Y − Zβ‖²/d. This assumes homoskedastic, uncorrelated errors.
3. The robustness value is the common partial R² strength of a confounder with treatment given controls and with outcome given treatment and controls sufficient to erase the point estimate. Use q = 1 with no significance adjustment. Write F = (b/s)²/d. Equating the squared bias factor v²/(1−v) to F gives v = (√(F²+4F)−F)/2.
4. The outcome partial R² is F/(1+F), the fraction of residual variation after controls explained by directlyharmed. For a single added regressor, the decrease in residual sum of squares divided by the full residual sum of squares equals F.

Sources include [Cinelli and Hazlett, author preprint, equation 18](https://carloscinelli.com/files/Cinelli%20and%20Hazlett%20%282020%29%20-%20Making%20Sense%20of%20Sensitivity.pdf), [robustness value docs](https://carloscinelli.com/sensemakr/reference/robustness_value.html) and [partial R² docs](https://carloscinelli.com/sensemakr/reference/partial_r2.html).

## sens.evalue

[Ding and VanderWeele, preprint, result 1](https://arxiv.org/pdf/1507.03984) gives the joint risk-ratio bound AB/(A+B−1). Setting both association strengths to u gives u²/(2u−1) = R for a null ratio of 1. The root ≥ 1 is E(R) = R + √(R(R−1)). The [EValue method docs](https://rdrr.io/cran/EValue/man/evalues.RR.html) specify the confidence limit closest to the null.

1. E(3.9) for the point estimate.
2. E(1.8) for the nearer confidence limit, assuming the interval lies above 1.

## explain.kitagawa

Use the weighted rate w·r, with shares w₀ = (.6,.4), w₁ = (.4,.6) and rates r₀ = (.1,.3), r₁ = (.11,.29). Average the two paths that change shares first or rates first. Each change is thus evaluated at the mean of the other quantity's endpoints. The cross terms cancel on addition. Values are absolute rate differences.

1. Composition equals (w₁−w₀)·(r₁+r₀)/2.
2. Rate equals (r₁−r₀)·(w₁+w₀)/2. Opposite rate changes cancel exactly in decimal arithmetic. The saved residual reflects binary rounding.

Source is the [Uruguay decomposition preprint, Kitagawa method](https://arxiv.org/pdf/2612.34878). The extracted equations had incomplete mathematical formatting, so the symmetric split is derived above.

## explain.lmdi

For positive factors x = (1000,.02,5) and y = (1200,.018,5.5), let A and B be their respective products. Since ln(B/A) = Σ ln(yᵢ/xᵢ), scaling every term by L = (B−A)/ln(B/A) gives additive contributions in product units. Use L = A when A = B.

1. First factor, L ln(1200/1000).
2. Second factor, L ln(.018/.02).
3. Third factor, L ln(5.5/5).

Source is [Mei and Lin, preprint, equation 4](https://arxiv.org/html/2606.21539v1).

## explain.shapley

Use the same factors. Define V(S) as the product with after values for indices in S and before values elsewhere. For each of the six equally likely permutations, let S be the indices preceding i. Average V(S ∪ {i}) − V(S) across permutations. Each subset receives weight |S|!(2−|S|)!/3! because its predecessors and successors can be ordered independently. Each path telescopes to B−A.

1. Mean product change for 1000 to 1200.
2. Mean product change for .02 to .018.
3. Mean product change for 5 to 5.5.

Source is [Lundberg and Lee, preprint, section 2.4](https://arxiv.org/pdf/1705.07874), using the Shapley subset weights with the deterministic product defined here.
