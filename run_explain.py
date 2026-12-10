import sys

import pandas as pd

from loandefault.blanket import markov_blanket, tree_features
from loandefault.directions import count_moves
from loandefault.discretize import apply_discretizer
from loandefault.experiment import load_experiment, make_baseline_makers, make_network_makers

SEED = 3106

# usage: python run_explain.py german   (or credit)
# runs the 2 explainability checks (what-if direction + markov blanket vs tree) for
# all 3 networks on this dataset
name = sys.argv[1]
settings, order, x, y, x_test, y_test = load_experiment(name)

networks = {}
for model_name, make_model in make_network_makers(settings, order).items():
    networks[model_name] = make_model().fit(x, y)

print("CHECK 2: do what-if answers move the right way?")
print("each step raises one feature by one range; up = risk rises, flat = no change, down = risk falls")
rows = []
for model_name, model in networks.items():
    binned = apply_discretizer(x, model.rules)
    size = min(len(binned), settings["whatif_rows"])
    borrowers = binned.sample(n=size, random_state=SEED).to_dict("records")
    counts = count_moves(model.net, borrowers, settings["direction_features"])
    for feature in counts:
        up, flat, down = counts[feature]
        rows.append({"network": model_name, "feature": feature, "up": up, "flat": flat, "down": down})
table = pd.DataFrame(rows)
table["share_up"] = table["up"] / (table["up"] + table["flat"] + table["down"])
print(table.round(3).to_string(index=False))

print()
print("CHECK 3: does the Markov blanket of default match the tree splits?")
tree = make_baseline_makers(settings)["decision_tree"]().fit(x, y)
used = tree_features(tree, list(x.columns))
print("tree splits on:", sorted(used))
for model_name, model in networks.items():
    blanket = markov_blanket(model.net, "default")
    both = blanket & used
    either = blanket | used
    print(model_name)
    print("  blanket:", sorted(blanket))
    print("  in both:", sorted(both))
    print("  overlap (in both / in either):", round(len(both) / len(either), 2))
