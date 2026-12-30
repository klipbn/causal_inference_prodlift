"""Calibrate a media channel from a synthetic revenue experiment."""

from prodlift import Effect, Interval, bridge

experiment = Effect(
    "experiment.mean",
    "revenue",
    "total",
    Interval(120, 61.2, 178.8),
    se=30,
    meta={"period": "2025-05", "geo": "US"},
)
window = {"mmm_period": "2025-05", "mmm_geo": "US"}
prior = bridge.mmm.roi_prior(experiment, 40, **window)
mu, sigma = prior
print("Meridian roi_m", {"loc": mu, "scale": sigma}, prior.attrs)
table = bridge.mmm.lift_tests([experiment], "tv", x=0, delta_x=40, **window)
print(table, table.attrs)

# Revenue and SE in currency units imply an ROI mean of 48 and SD of 4.8.
large = Effect(
    "experiment.mean",
    "revenue",
    "total",
    Interval(4_800_000, 3_859_200, 5_740_800),
    se=480_000,
)
print("Meridian (loc, scale)", bridge.mmm.roi_prior(large, 100_000))
