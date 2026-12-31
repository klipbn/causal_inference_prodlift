# Honest inference for 2014

Rambachan and Roth, [A More Credible Approach to Parallel Trends](https://doi.org/10.1093/restud/rdad018) (published article, [author-hosted article PDF](https://www.jonathandroth.com/assets/files/HonestParallelTrends_Main.pdf)), §2.4.3 and §4.1, equations (17)–(18). The sample and CR1 convention come from the study.

## Output

One-based positions in `did.honest`, in units of dins (fractions).

|Positions|Meaning|
|---|---|
|1, 2|95% lower, upper limits for horizon zero at M = 0|
|3, 4|95% lower, upper limits for horizon zero at M = 0.01|
|5–11|Event coefficients for 2008, 2009, 2010, 2011, 2012, 2014, 2015 respectively|
|12–18|State-clustered CR1 standard errors in the same year order|

## Regression

Use 2008–2015, excluding 2015 adopters. Treat 2014 adopters and use every other retained state including missing adoption years as controls. Weight each state-year equally. State is both the panel and cluster unit. Demean dins and all regressors within state. X contains seven year indicators (omit 2008) and seven treated-by-year indicators (omit 2013). With A = (X'X)⁻¹, estimate b = AX'y and residuals u = y − Xb. For G = 43 states, N = 344 observations and K = 14, use

    V = [G/(G−1)] [(N−1)/(N−K)] A [Σ_g (X_g'u_g)(X_g'u_g)'] A.

Take the event block and square roots of its diagonal for diagnostics.

## Honest contrasts

Let s = year − 2013. The expected event coefficient is δ_s + τ_s, where δ is the untreated group gap relative to 2013, δ_0 = 0, and τ_s = 0 for s ≤ 0 (no anticipation). Target τ_1. Require

    |δ_(s+1) − 2δ_s + δ_(s−1)| ≤ M for s = −4,…,1.

Both post effects are unrestricted, forcing weights 1 and 0 on 2014 and 2015. Thus use the first six estimates r and their covariance S. The last curvature constraint can always be satisfied by extending the gap linearly. Symmetry makes zero intercept optimal.

At M = 0 the gap is linear through zero. With H = [(-5,-4,-3,-2,-1,1)', e_6], unbiasedness requires H'w = (0,1)'. Minimizing w'Sw gives Sw = Hλ by differentiation, hence

    w = S⁻¹H(H'S⁻¹H)⁻¹(0,1)'.

Use w'r ± Φ⁻¹(.975) √(w'Sw).

For positive M, D takes the five consecutive second differences from 2008 through 2014 with 2013 inserted as zero. Its rows span all contrasts annihilating the slope. Write w = D'z with z_5 = 1 to retain the target. Curvatures vary independently in [−M,M], so maximum absolute bias B = M Σ|z_j|. Treat S as fixed in the Gaussian approximation. For σ = √(w'Sw), t = B/σ, solve Φ(q−t)+Φ(q+t) = 1.95. Minimize σq and report w'r ± σq. This gives nominal coverage under the plug-in normal model.

SLSQP bounds each free absolute loading by an auxiliary variable and minimizes the half-length scaled by 1000. Implicit differentiation gives q' = tanh(qt), q'' = (1−q'²)(q+tq') ≥ 0. Thus the perspective σq(B/σ) is convex and increasing in B and σ (q > t), making the constrained minimization convex.
