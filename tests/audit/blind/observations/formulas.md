# Full-sample average treatment effects

The contrast is treatment 1 minus treatment 0. The first three keys use all
1,566 NHEFS observations with D = qsmk and Y = wt82_71. The design X has an
intercept, indicators for each observed level except the lowest of sex, race,
education, exercise and active, and age, smokeintensity, smokeyrs and wt71
with their individual squares. The last three keys use all 1,500 observations
in other_obs.csv with D = d, Y = y and an intercept plus linear x and v.
Each nonconstant column is centered and scaled after construction, preserving
the model space. All fits and predictions use the same sample without folds
or trimming.

For each arm a, minimize the sum of squared residuals over rows with D = a
and predict m_a = X beta_a on every row. Fit an unpenalized logistic model
by solving Xᵀ(D − p) = 0 with p = expit(X gamma). Define rowwise weights
w1 = D/p and w0 = (1 − D)/(1 − p), and c = m_1 − m_0.

## Output positions in JSON order

1. **obs.aipw** — Position 1 is the mean of s = c + w1(Y − m_1) − w0(Y − m_0).
   Position 2 is its estimated standard error,
   sqrt(sum((s − mean(s))²) / (n(n − 1))), using the sample SD divided by
   sqrt(n). The residual weights are unnormalized.
   [Chernozhukov et al., preprint, section 5.1](https://arxiv.org/pdf/1608.00060)
   supplies the ATE score. The full-sample fitting and sample SD convention
   follow the study.
2. **obs.regression** — Position 1 is mean(c), equivalently the difference
   of the two fitted linear responses at the pooled mean design vector.
   [Lin, article hosted on arXiv](https://arxiv.org/pdf/1208.2301)
   describes the separate-arm adjustment for randomized experiments.
   Here it is applied as observational standardization.
3. **obs.ipw** — Position 1 is sum(w1 Y)/sum(w1) − sum(w0 Y)/sum(w0).
   This is the Hájek contrast with separate arm denominators and target
   tilting function h = 1 in [Li, Morgan and Zaslavsky, preprint, equation (6)](https://arxiv.org/pdf/1404.1785).
4. **other:obs.aipw** — Position 1 is mean(s) and position 2 is its sample SD-based standard error on other_obs.
5. **other:obs.regression** — Position 1 is mean(c) on other_obs.
6. **other:obs.ipw** — Position 1 is the Hájek contrast on other_obs.

Causal interpretation assumes consistency, no interference, conditional
exchangeability given the controls and positivity. Standardization relies
on correct conditional means and IPW on correct propensities. AIPW is
consistent under regularity conditions if either model family is correct.
The score SE assumes independent observations and sufficiently accurate
nuisance fits, as under correct regular parametric models for both.
