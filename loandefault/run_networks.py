import pandas as pd

from loandefault.data import load_german, load_split
from loandefault.evaluate import cross_validate, make_folds
from loandefault.models import NB_BINS, NaiveBayesModel
from loandefault.network import NetworkModel, naive_parents
from loandefault.ordering import ORDER, make_order_rule
from loandefault.search import NO_RULES_WEIGHT, RULES_WEIGHT, any_arrow, make_search

SCORES = ["accuracy", "precision", "recall", "f1", "auc", "cost"]


def make_naive_network(n_bins):
    def make_model():
        return NetworkModel(n_bins, naive_parents)
    return make_model


def make_naive_bayes(n_bins):
    def make_model():
        return NaiveBayesModel(n_bins)
    return make_model


def make_learned_network(n_bins):
    def make_model():
        return NetworkModel(n_bins, make_search(any_arrow, NO_RULES_WEIGHT))
    return make_model


def make_ruled_network(n_bins):
    def make_model():
        return NetworkModel(n_bins, make_search(make_order_rule(ORDER), RULES_WEIGHT))
    return make_model


def summarize(name, setting, results):
    row = {"model": name, "setting": setting}
    for score in SCORES:
        row[score] = results[score].mean()
        row[score + "_std"] = results[score].std()
    return row


# the og scratch script for picking bin count on german credit, also checks our
# handwritten naive network matches sklearn's naive bayes closely (it should, same math)
features, default = load_german("data/german.data")
train, test = load_split("data/german_split.json")
x = features.iloc[train].reset_index(drop=True)
y = default.iloc[train].reset_index(drop=True)
folds = make_folds(y)

table = []
for n_bins in NB_BINS:
    results = cross_validate(make_naive_network(n_bins), x, y, folds)
    table.append(summarize("naive_network", "bins=" + str(n_bins), results))
    results = cross_validate(make_naive_bayes(n_bins), x, y, folds)
    table.append(summarize("sklearn_naive_bayes", "bins=" + str(n_bins), results))
    results = cross_validate(make_learned_network(n_bins), x, y, folds)
    table.append(summarize("learned_no_rules", "bins=" + str(n_bins), results))
    results = cross_validate(make_ruled_network(n_bins), x, y, folds)
    table.append(summarize("learned_with_rules", "bins=" + str(n_bins), results))

print(pd.DataFrame(table).round(3).to_string(index=False))

fitted = NetworkModel(5, make_search(any_arrow, NO_RULES_WEIGHT)).fit(x, y)
print("no rules")
for node in fitted.net.parents:
    if fitted.net.parents[node]:
        print(node, "<-", fitted.net.parents[node])

fitted = NetworkModel(5, make_search(make_order_rule(ORDER), RULES_WEIGHT)).fit(x, y)
print("with rules")
for node in fitted.net.parents:
    if fitted.net.parents[node]:
        print(node, "<-", fitted.net.parents[node])

print("default parents:", fitted.net.parents["default"])
print("default children:", fitted.net.children["default"])
