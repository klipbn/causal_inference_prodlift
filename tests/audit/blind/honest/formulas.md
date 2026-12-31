# did.honest

Rambachan and Roth, *A More Credible Approach to Parallel Trends*,
[journal article](https://doi.org/10.1093/restud/rdad018),
[author-hosted article PDF](https://www.jonathandroth.com/assets/files/HonestParallelTrends_Main.pdf).
Sections 2.4.3 and 4.1, especially equation (18) and example 4.1.1.
The sample and CR1 conventions come from the study.

## Event regression

Use unweighted observations before 2016, dropping 2015 adopters only.
Compare 2014 adopters with every other retained state including missing
adoption dates. The balanced panel has 43 states and 344 observations.
Cluster by state, the specified unit. For each state form the vector
$x_i$ of dins minus its 2013 value in years 2008–2012, 2014 and 2015.
With state and year effects and treatment interactions for all seven
years, differencing fitted group means against 2013 cancels state effects.
Subtracting across groups cancels year effects, giving
$\hat\beta=\bar x_T-\bar x_C$.
The cluster contributions are $u_i=\pm(x_i-\bar x_g)/n_g$ with plus
for treated and minus for controls, since each group mean weights each
state equally. The covariance is
$S=\frac{43}{42}\frac{343}{344-15}\sum_i u_i u_i'$.
The count includes eight time parameters and seven interactions.

## First treatment year

Write the population event vector as untreated group gap changes
$\delta$ plus unrestricted treatment effects in 2014 and 2015 only.
Assume no anticipation. Normalize $\delta_{2013}=0$ and impose
$|\delta_{t+1}-2\delta_t+\delta_{t-1}|\le M$ for every center
2009 through 2014 inclusive. The article's period 1 is horizon 0 here.

At zero curvature the gap is linear. Set $X=[r,e_6,e_7]$ with
$r=(-5,-4,-3,-2,-1,1,2)'$ and one-based coordinate vectors.
Unbiasedness for the first effect requires $X'v=e_2$.
Minimizing $v'Sv$ gives $Sv=X\lambda$ by stationarity, hence
$v=S^{-1}X(X'S^{-1}X)^{-1}e_2$. Use $v'\hat\beta$ plus or minus
$\Phi^{-1}(.975)\sqrt{v'Sv}$.

For positive M, finite bias still requires zero loading on the free slope
and post weights (1,0). Let D contain the five second differences centered
in 2009–2013 with the 2013 column removed. These independent rows annihilate
the slope and ignore 2015, so all feasible contrasts are $v=D'q$ with
$q_5=1$. The last curvature centered in 2014 can always be satisfied by
choosing the untreated 2015 gap. Earlier curvatures vary independently
in the box, so worst absolute bias is $B=M\sum_j |q_j|$.
Symmetry makes zero intercept optimal. With plug-in Gaussian noise
$s=\sqrt{v'Sv}$, solve
$\Phi((h-B)/s)+\Phi((h+B)/s)=1.95$.
Minimize h over the four free weights using positive and negative parts.
Overlap only increases B. The derivatives are
$h_B=\tanh(hB/s^2)$ and $h_s=(h-Bh_B)/s$.
Return $v'\hat\beta\pm h$. Coverage uses the Gaussian approximation
with estimated covariance.

## Positions (one-based)

| Position | Quantity |
|---|---|
|1, 2|95% lower, upper at M = 0|
|3, 4|95% lower, upper at M = 0.01|
|5, 6, 7, 8, 9, 10, 11|Coefficients for 2008, 2009, 2010, 2011, 2012, 2014, 2015 respectively|
|12, 13, 14, 15, 16, 17, 18|Square roots of the corresponding diagonal entries of S in the same year order|
