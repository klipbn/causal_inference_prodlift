# Senate cutoff at zero

All contrasts subtract the left limit (negative margins) from the right
limit (nonnegative margins). For bandwidth d and degree p let R have rows
(1,x/d,...,(x/d)^p) and W be diagonal with entries max(1−|x/d|,0)
on the selected side and zero elsewhere. Define

    L(s,d,p,k) = d^(-k) e_k' (R' W R)^(-1) R' W

where indexing starts at zero. This row extracts the coefficient of x^k
in a weighted least squares fit. The implementation uses QR.

## rdd.sharp

Source consulted [Robust bias correction, preprint, p. 6](https://arxiv.org/pdf/1809.00236#page=6).
The original method is cited there [2014 journal article](https://doi.org/10.3982/ECTA11757).

Use complete margin and vote pairs (x,y). For each side s set
A = L(s,17.75439819268528,1,0) and B = L(s,28.028088587700314,2,2).

1. Conventional jump in vote units. Difference of A y across sides.
2. Bias-corrected jump in vote units. Difference of A y − (A x²)(B y)
   across sides, with elementwise squares. The intercept reproduces
   constants and annihilates x. Thus the first remaining Taylor term
   contributes (A x²) times half the one-sided second derivative.
   B y estimates that half-derivative directly. Higher terms are omitted.

## rdd.density

Source consulted [Simple Local Polynomial Density Estimators, preprint, sections 2 and 4](https://arxiv.org/pdf/1811.11512).

1. Signed standardized density jump under a zero-jump null.

Use all n observed margins. Set h = 2.5 min(population SD, IQR/1.349)
n^(-0.2) with linearly interpolated quartiles. At each distinct t use
F(t) = sum_i 1{x_i ≤ t}/n. Each tied row keeps its full weight and
receives the cumulative rank at the end of the tie divided by n.
Let a(t) sum the entries of L(right,h,2,1) − L(left,h,2,1) at t.
Then D = sum_t a(t) F(t) estimates the density difference.

For the study's linearization hold h and the fitted slope weights fixed.
Replacing F by (1−ε)F + ε 1{x_i ≤ t} gives derivative g_i − D,
where g_i = sum_{t ≥ x_i} a(t). The pooled mean of g equals D.
Return D / sqrt(sum_i (g_i − mean(g))² / [n(n−1)]).
This uses the joint sample variance over independent observations,
including those outside the window. It approximates sampling uncertainty
through the empirical CDF alone and omits variation in the design weights
and bandwidth. No further density bias adjustment is applied.
