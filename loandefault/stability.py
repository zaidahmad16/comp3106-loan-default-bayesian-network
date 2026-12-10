from collections import Counter

import numpy as np

# an arrow counts as "stable" if it shows up in at least 80% of the resampled networks
STABLE = 0.8
SEED = 3106


# relearns the network a bunch of times on random subsets of the training rows
# and counts how often each (parent, child) arrow shows up. if an arrow keeps
# coming back no matter what subset we use, its probably a real pattern not noise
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


# turns the raw counts into a little summary (avg arrows per network, how many
# distinct arrows ever showed up, how many of those were actually stable)
def summarize_arrows(counts, samples):
    frequencies = [counts[arrow] / samples for arrow in counts]
    stable = [f for f in frequencies if f >= STABLE]
    return {
        "arrows_per_network": sum(counts.values()) / samples,
        "distinct_arrows": len(frequencies),
        "mean_frequency": sum(frequencies) / len(frequencies),
        "stable_arrows": len(stable),
    }
