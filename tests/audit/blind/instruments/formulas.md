# Single-instrument replication

Read with round-trip precision and retain complete rows on the listed variables.
Use an intercept in X throughout. The unprefixed outputs use lwage, educ,
nearc4 as outcome, treatment and instrument with exper, black, south, married,
smsa in X. For `other:` use y, d, z with x in X. Assume independent rows,
full column rank, instrument exogeneity and exclusion, and a nonzero sample
first stage. Allow heteroskedasticity.

Below y,d,z denote residuals after projecting each variable off X by QR.
Write A=z'y, B=z'd, S=z'z, P=zz'/S, M=I-P and h=n/(n-columns(X)-1).

## Output lists in order

1. `iv.tsls` gives [treatment coefficient, HC0 standard error].
   Projecting d onto z gives b=(d'Py)/(d'Pd)=A/B.
   The moment z'(y-bd)=0 has derivative -B. Summing squared individual
   moments gives standard error sqrt(sum_i z_i²(y_i-b d_i)²)/|B|.
2. `iv.liml` gives [treatment coefficient, HC0 standard error].
   For r=y-t d, LIML minimizes r'r/(r'Mr)=1+(z'r)²/(S r'Mr)
   with positive denominator. At t=A/B the minimum is one, so the
   k-class coefficient at k=1 equals 2SLS. The estimators coincide as
   sample functions and use the same HC0 moment variance here.
3. `iv.effective_f` gives [HC1 effective first-stage F].
   Put u=z elementwise times (y-z A/S), v=z elementwise times (d-z B/S).
   With one instrument the fitted first-stage sum of squares B²/S
   divided by the robust noise trace h v'v/S gives B²/(h v'v).
   Equivalently this is the squared HC1 t statistic for B/S.
4. `iv.anderson_rubin` gives [lower, upper] inclusive 95% bounds.
   Regress outcome minus t times treatment on X and the instrument.
   The instrument coefficient is (A-tB)/S and its HC1 variance is
   h ||u-t v||²/S². Accept when (A-tB)² <= c ||u-t v||² with
   c=h times the 0.95 quantile of chi-square(1). For s=t-b and w=u-bv,
   solve (B²-c v'v)s² + 2c(w'v)s - c w'w <= 0 and add b to both roots.
   Both inputs have positive leading coefficient. The code raises for
   unbounded sets because two finite endpoints cannot represent them.

## Sources

The supplied article links below identify the original references. DOI
access was blocked. Definitions were checked in the linked documentation
and public preprint. HC choices and cutoff follow the study instructions.

- [Staiger and Stock, article](https://doi.org/10.2307/2951620) and
  [ivregress, official documentation](https://www.stata.com/manuals/rivregress.pdf)
  for 2SLS and LIML.
- [Anderson and Rubin, article](https://doi.org/10.1214/aoms/1177730090)
  for limited information estimation and testing, with the robust statistic in
  [ivregress postestimation, official documentation](https://www.stata.com/manuals/rivregresspostestimation.pdf).
- [Montiel Olea and Pflueger, article](https://doi.org/10.1080/00401706.2013.806694)
  and [Windmeijer, public preprint](https://arxiv.org/pdf/2309.01637)
  for effective F and robust first-stage inference.
