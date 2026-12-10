from loandefault.data import load_credit, load_german, load_split
from loandefault.models import KNNModel, NaiveBayesModel, TreeModel
from loandefault.network import NetworkModel, naive_parents
from loandefault.ordering import CREDIT_ORDER, ORDER, make_order_rule
from loandefault.search import any_arrow, make_search

# all the final settings for each dataset, picked using cross validation on the
# train rows only (never touched the test set to get these numbers)
SETTINGS = {
    "german": {
        "network_bins": 5,
        "no_rules_weight": 0.5,
        "rules_weight": 0.25,
        "bayes_bins": 8,
        "tree_depth": 4,
        "neighbours": 31,
        "column": "cost",
        "lowest": True,
        "scores": ["cutoff", "accuracy", "precision", "recall", "f1", "auc", "cost"],
        "stability_samples": 50,
        "stability_fraction": 0.8,
        "whatif_rows": 800,
        "direction_features": ["duration_months", "credit_amount"],
        "demo_cutoff": 0.2,
    },
    "credit": {
        "network_bins": 8,
        "no_rules_weight": 1.0,
        "rules_weight": 1.0,
        "bayes_bins": 8,
        "tree_depth": 6,
        "neighbours": 31,
        "column": "f1",
        "lowest": False,
        "scores": ["cutoff", "accuracy", "precision", "recall", "f1", "auc"],
        "stability_samples": 20,
        "stability_fraction": 0.3,
        "whatif_rows": 500,
        "direction_features": [
            "NumberOfTime30-59DaysPastDueNotWorse",
            "NumberOfTime60-89DaysPastDueNotWorse",
            "NumberOfTimes90DaysLate",
            "RevolvingUtilizationOfUnsecuredLines",
        ],
        "demo_cutoff": 0.1,
    },
}


# loads everything needed for one dataset: the settings, the arrow order, and the
# already-split train/test rows
def load_experiment(name):
    settings = SETTINGS[name]
    if name == "german":
        features, default = load_german("data/german.data")
        train, test = load_split("data/german_split.json")
        order = ORDER
    else:
        features, default = load_credit("data/cs-training.csv")
        train, test = load_split("data/credit_split.json")
        order = CREDIT_ORDER
    x = features.iloc[train].reset_index(drop=True)
    y = default.iloc[train].reset_index(drop=True)
    x_test = features.iloc[test].reset_index(drop=True)
    y_test = default.iloc[test].reset_index(drop=True)
    return settings, order, x, y, x_test, y_test


# builds the 3 network variants we compare: naive, learned with no rules on the
# arrows, and learned with the ordering rules on
def make_network_makers(settings, order):
    bins = settings["network_bins"]

    def make_naive_network():
        return NetworkModel(bins, naive_parents)

    def make_learned_no_rules():
        return NetworkModel(bins, make_search(any_arrow, settings["no_rules_weight"]))

    def make_learned_with_rules():
        return NetworkModel(bins, make_search(make_order_rule(order), settings["rules_weight"]))

    return {
        "naive_network": make_naive_network,
        "learned_no_rules": make_learned_no_rules,
        "learned_with_rules": make_learned_with_rules,
    }


# builds the 3 comparison models from sklearn
def make_baseline_makers(settings):
    def make_naive_bayes():
        return NaiveBayesModel(settings["bayes_bins"])

    def make_tree():
        return TreeModel(settings["tree_depth"])

    def make_knn():
        return KNNModel(settings["neighbours"])

    return {
        "naive_bayes": make_naive_bayes,
        "decision_tree": make_tree,
        "nearest_neighbour": make_knn,
    }


# helper for scripts that want to try a custom allowed-rule/weight combo outside
# of the fixed SETTINGS above (used when sweeping weights etc)
def make_search_model(settings, allowed, weight):
    def make_model():
        return NetworkModel(settings["network_bins"], make_search(allowed, weight))
    return make_model
