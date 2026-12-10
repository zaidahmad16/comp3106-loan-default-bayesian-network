import sys

import pandas as pd

from loandefault.experiment import load_experiment, make_search_model
from loandefault.ordering import make_order_rule
from loandefault.search import any_arrow
from loandefault.stability import arrow_counts, summarize_arrows

# usage: python run_stability.py german   (or credit)
# checks how often each arrow comes back when you relearn on random samples of the
# training rows, both with and without the ordering rules on, at whatever weights we use
name = sys.argv[1]
settings, order, x, y, x_test, y_test = load_experiment(name)
samples = settings["stability_samples"]
fraction = settings["stability_fraction"]
weights = sorted(set([settings["no_rules_weight"], settings["rules_weight"]]))
variants = {"no_rules": any_arrow, "with_rules": make_order_rule(order)}

rows = []
for weight in weights:
    for variant in variants:
        make_model = make_search_model(settings, variants[variant], weight)
        counts = arrow_counts(make_model, x, y, samples, fraction)
        row = summarize_arrows(counts, samples)
        row["network"] = variant
        row["weight"] = weight
        rows.append(row)
        print(variant, "weight", weight, "most common arrows (parent -> child, share of samples)")
        for arrow, count in counts.most_common(8):
            print("  ", arrow[0], "->", arrow[1], round(count / samples, 2))

print()
print("samples:", samples, "fraction of training rows:", fraction)
columns = ["network", "weight", "arrows_per_network", "distinct_arrows", "mean_frequency", "stable_arrows"]
print(pd.DataFrame(rows)[columns].round(2).to_string(index=False))
