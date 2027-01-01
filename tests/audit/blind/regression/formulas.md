# Replication definitions

Positions start at 1. Each panel has one observation per unit per year and complete follow-up within its calendar range. Use equal unit weights, absorbing treatment and no covariates. Causal interpretations generally require parallel untreated trends and no anticipation. Comparisons using already treated controls can also reflect changes in their effects.

For mpdta, let g be first.treat (0 denotes never), n_g the number of counties and Y_gt the mean lemp in year t. Balanced observations allow replacing unit fixed effects by group intercepts for regressors constant within group and year. Within-group deviations then contribute nothing to the slope equations.

## did.etwfe

[Wooldridge, article](https://doi.org/10.1007/s00181-025-02807-z) and [ETWFE method documentation](https://grantmcdermott.com/etwfe/reference/etwfe.html).

Position 1 is the Gaussian identity-link ATT. Use all untreated observations including not-yet-treated counties. Each exposed cell (0 < g ≤ t) has its own treatment coefficient, hence zero fitted mean residual. Equivalently minimize Σ n_g (Y_gt − α_g − λ_t)² over untreated cells, setting λ_2003 = 0. Return Σ n_g (Y_gt − α_g − λ_t) / Σ n_g with both sums over exposed cells. Longer exposure contributes more observations.

## did.interaction_weighted

[Sun and Abraham, preprint](https://arxiv.org/abs/1804.05785).

Positions 1–7 correspond to event years −4, −3, −2, 0, 1, 2, 3. The omitted −1 is zero by normalization. Positions 4–7 are the full post sequence. Position 8 is their unweighted arithmetic mean.

Write G_gt = Y_gt − Y_0t. Saturating cohort by event year except −1 gives the contrast G_g,g+k − G_g,g−1. Average these contrasts with weights n_g / Σ n_h over treated cohorts observed at k. Support varies with k.

## did.stacked

[Wing, Freedman and Hollingsworth, working paper](https://doi.org/10.3386/w32054).

Positions 1 and 2 are common event coefficients at 0 and +1 relative to −1. Position 3 is the common binary post coefficient, their equal mean in this balanced window.

Keep stacks a = 2004, 2006 with all three years. Controls have g = 0 or g > a+1, so 2007 contributes only as an eligible control. Let m_a count controls. Give exposed rows weight 1 and controls weight (n_a / Σ n) / (m_a / Σ m), summing across stacks with repeated controls counted each time. With stack-specific unit and time effects, each stack's effective comparison weight is the product of weighted group sizes divided by their sum, proportional to n_a. Thus for gap D_ak between exposed and control means at a+k, return Σ n_a (D_ak − D_a,−1) / Σ n_a at each k.

## did.bacon

[Goodman-Bacon, article](https://doi.org/10.1016/j.jeconom.2021.03.014) and [working paper](https://www.nber.org/papers/w25018).

Use castle exclusively. Average natural log homicide by first positive post year and year, treating states without onset as never treated. Positions 1–3 give total weight in the following order. Positions 4–6 give corresponding within-type weighted estimates. Position 7 gives the dot product of the two triples.

1. Treated a versus never, before a and from a onward.
2. Earlier a versus later b, before a and from a through b−1.
3. Later b versus earlier a, from a through b−1 and from b onward.

For every comparison take the first group's mean minus the second group's mean in the second window, less the same gap in the first window. For group sizes u,v and window lengths p,q the raw weight is uvpq. This follows by multiplying squared subpanel size by residualized treatment variance uvpq / [(u+v)²(p+q)²]. Normalize across all pairs and windows together. Divide each type's sum of weighted contrasts by its total weight for its estimate.
