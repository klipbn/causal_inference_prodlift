# Blind calculations

Rows are sorted years. Let y be California consumption and X the matrix of all other states, in packs per capita. A and B denote the pre and post rows of X, with n and h periods respectively. Exposure starts in 1989 for prop99 and in period 32 for other_synth. All effects are observed minus estimated untreated consumption, averaged equally across exposed periods. Donors are assumed unaffected.

## synth.sc and other:synth.sc

Position 1 is mean(y_post − Bw). Minimize ||Aw − y_pre||² over nonnegative w summing to one. The study specifies equal predictor weights, all pre outcomes and no intercept. This assumes the fitted donor combination continues to represent untreated California.

See the [SC article](https://doi.org/10.1198/jasa.2009.ap08746) and the [SC and SDID preprint](https://arxiv.org/html/1812.09970).

## synth.sdid and other:synth.sdid

Position 1 is mean(g_post) − λᵀg_pre with g = y − Xw. This allows an additive gap estimated from weighted pre periods. Let L(M,b,z) minimize

    mean((Mu + c − b)²) + z² ||u||²

over simplex u and free scalar c, returning u. Centering each residual column removes c. With s the pooled sample standard deviation of all within-donor first differences of A, use

    w = L(A, y_pre, h^(1/4) s)
    λ = L(Aᵀ, column means of B, 10^(-6) s).

The [preprint](https://arxiv.org/html/1812.09970) defines the weighted contrast and unit scaling. I use [official method docs](https://synth-inference.github.io/synthdid/reference/synthdid_estimate.html) for the sample divisor (number of differences minus one) and tiny time penalty. The paper uses the number of differences and unpenalized time fitting. Both synthetic methods use affine least squares on active simplex faces, moving to the boundary for negative coordinates and adding the smallest-gradient coordinate until the convex optimality gap is below 1e-10 for the summed half squared objective.

## series.its

Following the [segmented regression article](https://doi.org/10.1093/ije/dyw098), regress California alone by OLS on Z with rows (1,t,I[t≥n],max(t−n,0)), starting at t=0. Positions 1–4 are initial level, pre slope, immediate level change and slope change. Positions 5–8 are their standard errors in that order. The post trend starts at zero on exposure. Attribution assumes continuation of the pre trend without concurrent shocks.

For T observations, let S have rows Z_t times the corresponding residual. Define C_j as the sum of outer products of score t with score t−j over available pairs. With H=(ZᵀZ)⁻¹, take square roots of the diagonal of

    T/(T−4) H [C_0 + Σ(j=1,2) (1−j/3)(C_j+C_jᵀ)] H.

This uses the regression degrees-of-freedom correction and Bartlett lag two [HAC docs](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html).

## series.structural

Positions 1–3 are mean post forecast error, final observation forecast standard error and maximized pre log likelihood excluding the diffuse first observation. The [structural model preprint](https://arxiv.org/html/1506.00356) motivates the random walk and contemporaneous regression. The study specifies Gaussian MLE. With x the row mean of X, assume y_t = l_t + βx_t + e_t and l_t = l_(t−1) + u_t with independent white Gaussian noises of variances r and q respectively, a flat initial level and stable β.

Let D be the first difference matrix for pre observations, m=n−1, f=q/(q+r), C=fI+(1−f)DDᵀ. Differencing removes the initial level with unit Jacobian conditional on the first observation. For a=Dy_pre and b=Dx_pre, use

    β = (bᵀC⁻¹a)/(bᵀC⁻¹b)
    d = a−βb, v = dᵀC⁻¹d/m
    log L = −[m(1+log(2πv)) + log det C]/2.

Search f on [0,1] with a grid and bounded scalar refinement around local maxima, including both boundaries. Set q=fv and r=(1−f)v. The last pre observation error has covariance r with the final difference and zero with earlier differences. Gaussian conditioning gives the final pre level estimate

    l = y_last_pre − βx_last_pre − (r/v)(C⁻¹d)_m.

Forecast each post value as l+βx_t using observed donors. The final SE is sqrt(hq + 2r − (r²/v)(C⁻¹)_mm), including filtered level uncertainty and new observation noise, conditional on fitted parameters.
