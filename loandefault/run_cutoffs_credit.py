from loandefault.data import load_credit, load_split
from loandefault.evaluate import choose_cutoff, cutoff_table, fold_probabilities, make_folds
from loandefault.network import NetworkModel, naive_parents
from loandefault.ordering import CREDIT_ORDER, make_order_rule
from loandefault.search import any_arrow, make_search

COLUMNS = ["cutoff", "accuracy", "precision", "recall", "f1", "auc"]


def make_naive():
    return NetworkModel(5, naive_parents)


def make_learned():
    return NetworkModel(5, make_search(any_arrow))


def make_ruled():
    return NetworkModel(5, make_search(make_order_rule(CREDIT_ORDER)))


# scratch script, prints the scores at the best f1 cutoff vs the default 0.5 so we
# can see how much picking a cutoff actually helps on this dataset
features, default = load_credit("data/cs-training.csv")
train, test = load_split("data/credit_split.json")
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
    best = choose_cutoff(table, "f1", False)
    print(name, "best cutoff by f1:", best)
    print(table[table["cutoff"].isin([best, 0.5])][COLUMNS].round(3).to_string(index=False))
