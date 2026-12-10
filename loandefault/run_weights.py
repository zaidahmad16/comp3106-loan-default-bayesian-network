import pandas as pd

from loandefault.data import load_german, load_split
from loandefault.evaluate import cross_validate, make_folds
from loandefault.network import NetworkModel
from loandefault.ordering import ORDER, make_order_rule
from loandefault.search import any_arrow, make_search

WEIGHTS = [1.0, 0.5, 0.25, 0.1, 0.05]
VARIANTS = {"no_rules": any_arrow, "with_rules": make_order_rule(ORDER)}


def make_network(allowed, weight):
    def make_model():
        return NetworkModel(5, make_search(allowed, weight))
    return make_model


# sweeps the bic penalty weight to find one that doesnt starve the "default" node
# of parents, plain weight 1.0 was learning basically nothing into default
features, default = load_german("data/german.data")
train, test = load_split("data/german_split.json")
x = features.iloc[train].reset_index(drop=True)
y = default.iloc[train].reset_index(drop=True)
folds = make_folds(y)

table = []
for name in VARIANTS:
    for weight in WEIGHTS:
        make_model = make_network(VARIANTS[name], weight)
        results = cross_validate(make_model, x, y, folds)
        fitted = make_model().fit(x, y)
        table.append({
            "network": name,
            "weight": weight,
            "auc": results["auc"].mean(),
            "auc_std": results["auc"].std(),
            "default_parents": fitted.net.parents["default"],
        })

print(pd.DataFrame(table).round(3).to_string(index=False))
