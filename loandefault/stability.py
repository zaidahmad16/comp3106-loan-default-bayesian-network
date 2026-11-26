from collections import Counter

import numpy as np

STABLE = 0.8
SEED = 3106


def arrow_counts(make_model, x, y, samples, fraction):
    rng = np.random.default_rng(SEED)
    counts = Counter()
    size = int(round(fraction * len(x)))
    for i in range(samples):
        rows = np.sort(rng.choice(len(x), size=size, replace=False))
        model = make_model()
        model.fit(x.iloc[rows], y.iloc[rows])
        for child in model.net.parents:
            for parent in model.net.parents[child]:
                counts[(parent, child)] += 1
    return counts


def summarize_arrows(counts, samples):
    frequencies = [counts[arrow] / samples for arrow in counts]
    stable = [f for f in frequencies if f >= STABLE]
    return {
        "arrows_per_network": sum(counts.values()) / samples,
        "distinct_arrows": len(frequencies),
        "mean_frequency": sum(frequencies) / len(frequencies),
        "stable_arrows": len(stable),
    }