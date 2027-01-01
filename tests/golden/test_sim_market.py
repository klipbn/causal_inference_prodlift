import numpy as np

from prodlift import sim


def test_budget():
    results = []
    for seed in range(30):
        s = sim.market(seed=seed, lift=0.1)
        f = s.data.data
        a, b = f.groupby("d")[["y", "split"]].sum().to_numpy()
        results.append([s.truth["relative"], *(b / a - 1)])
    means = np.mean(results, axis=0)
    print(means)
    np.testing.assert_allclose(means, [0.018, 0.10, 0.018], atol=0.005, rtol=0)
