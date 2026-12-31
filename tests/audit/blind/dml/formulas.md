# Five-fold DML2

Source for both methods — Chernozhukov et al., [arXiv preprint](https://arxiv.org/pdf/1608.00060), Definition 3.2 (3.4), Theorem 3.2 and scores (4.4) and (5.3). The study specifies the learners and deterministic split.

Use Y = net_tfa, D = e401 and X = (age, inc, educ, fsize, marr, twoearn, db, pira, hown) in CSV order and double precision. Each row i (starting at zero) belongs to fold i modulo 5. Fit each model on the four other folds and predict on the held-out fold. All OLS fits include an intercept.

Write M for the mean over all N rows, equivalent here to averaging five equal-sized fold means. For score b − aθ, setting its pooled mean to zero gives θ̂ = M(b)/M(a). The mean score derivative is −M(a), so the orthogonal standard error is

    SE = sqrt(M((b − aθ̂)²) / N) / |M(a)|.

This assumes independent observations, a nonzero mean derivative and adequate nuisance estimation. There is no degrees-of-freedom adjustment. Causal interpretations assume consistency, conditional exchangeability given X and overlap.

## obs.dml_plr

Fit separate OLS regressions of Y and D on X to obtain ℓ and m. Leave the treatment regression unbounded. With v = D − m, use a = v² and b = v(Y − ℓ).

1. Partialling-out coefficient θ̂ for eligibility under the partially linear model E[Y|D,X] = θD + g(X).
2. Orthogonal SE of this coefficient using the formula above.

## obs.dml_irm

Fit OLS for Y on X separately within each training group D = 0 and D = 1, yielding g₀ and g₁. Fit StandardScaler on training X, then LogisticRegression(C=1e6, max_iter=5000, tol=1e-10) on scaled training controls with D as response. Apply the same scaler at prediction. Interpret trimming as clipping predicted Pr(D=1|X) to [0.01, 0.99] to obtain p, retaining every row. Use unnormalized weights.

    a = 1
    b = g₁ − g₀ + D(Y − g₁)/p − (1 − D)(Y − g₀)/(1 − p)

1. Average treatment effect of eligibility on net financial assets, M(b), allowing effects to vary with X.
2. Orthogonal SE of this average, sqrt(M((b − M(b))²)/N).
