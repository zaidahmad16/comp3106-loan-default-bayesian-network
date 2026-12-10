import pandas as pd

from loandefault.data import load_credit, load_split
from loandefault.evaluate import cross_validate, make_folds
from loandefault.network import NetworkModel, naive_parents
from loandefault.ordering import CREDIT_ORDER, make_order_rule
from loandefault.search import any_arrow, make_search

BINS = [3, 5, 8]
SCORES = ["accuracy", "precision", "recall", "f1", "auc"]


def make_naive_network(n_bins):
    def make_model():
        return NetworkModel(n_bins, naive_parents)
    return make_model


def make_learned_network(n_bins):
    def make_model():
        return NetworkModel(n_bins, make_search(any_arrow))
    return make_model


def make_ruled_network(n_bins):
    def make_model():
        return NetworkModel(n_bins, make_search(make_order_rule(CREDIT_ORDER)))
    return make_model


def summarize(name, setting, results):
    row = {"model": name, "setting": setting}
    for score in SCORES:
        row[score] = results[score].mean()
        row[score + "_std"] = results[score].std()
    return row


# scratch script to pick the bin count for the networks on give me some credit, run
# once then the winning bin count got hardcoded into experiment.py
features, default = load_credit("data/cs-training.csv")
train, test = load_split("data/credit_split.json")
x = features.iloc[train].reset_index(drop=True)
y = default.iloc[train].reset_index(drop=True)
folds = make_folds(y)

table = []
for n_bins in BINS:
    results = cross_validate(make_naive_network(n_bins), x, y, folds)
    table.append(summarize("naive_network", "bins=" + str(n_bins), results))
    results = cross_validate(make_learned_network(n_bins), x, y, folds)
    table.append(summarize("learned_no_rules", "bins=" + str(n_bins), results))
    results = cross_validate(make_ruled_network(n_bins), x, y, folds)
    table.append(summarize("learned_with_rules", "bins=" + str(n_bins), results))

print(pd.DataFrame(table).round(3).to_string(index=False))

# also print the arrows for the rules version so we can eyeball they look sensible
fitted = NetworkModel(5, make_search(make_order_rule(CREDIT_ORDER))).fit(x, y)
print("with rules")
for node in fitted.net.parents:
    if fitted.net.parents[node]:
        print(node, "<-", fitted.net.parents[node])
print("default parents:", fitted.net.parents["default"])
print("default children:", fitted.net.children["default"])
