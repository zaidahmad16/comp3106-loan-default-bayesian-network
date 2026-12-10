from loandefault.data import load_german, load_split
from loandefault.evaluate import choose_cutoff, cutoff_table, fold_probabilities, make_folds
from loandefault.network import NetworkModel, naive_parents
from loandefault.ordering import ORDER, make_order_rule
from loandefault.search import NO_RULES_WEIGHT, RULES_WEIGHT, any_arrow, make_search

COLUMNS = ["cutoff", "accuracy", "precision", "recall", "f1", "auc", "cost"]


def make_naive():
    return NetworkModel(5, naive_parents)


def make_learned():
    return NetworkModel(5, make_search(any_arrow, NO_RULES_WEIGHT))


def make_ruled():
    return NetworkModel(5, make_search(make_order_rule(ORDER), RULES_WEIGHT))


# same as run_cutoffs_credit.py but for german credit, picks by lowest cost instead of f1
features, default = load_german("data/german.data")
train, test = load_split("data/german_split.json")
x = features.iloc[train].reset_index(drop=True)
y = default.iloc[train].reset_index(drop=True)
folds = make_folds(y)

makers = {
    "naive_network": make_naive,
    "learned_no_rules": make_learned,
    "learned_with_rules": make_ruled,
}

for name in makers:
    pieces = fold_probabilities(makers[name], x, y, folds)
    table = cutoff_table(pieces)
    best = choose_cutoff(table, "cost", True)
    print(name, "best cutoff by cost:", best)
    print(table[table["cutoff"].isin([best, 0.5])][COLUMNS].round(3).to_string(index=False))
