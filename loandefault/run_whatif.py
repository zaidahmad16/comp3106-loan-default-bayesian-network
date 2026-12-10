from loandefault.data import load_german, load_split
from loandefault.discretize import apply_discretizer
from loandefault.network import NetworkModel
from loandefault.ordering import ORDER, make_order_rule
from loandefault.search import make_search
from loandefault.whatif import what_if

# just a quick manual check of what_if() on one borrower, before it got wired into
# run_explain.py properly
features, default = load_german("data/german.data")
train, test = load_split("data/german_split.json")
x = features.iloc[train].reset_index(drop=True)
y = default.iloc[train].reset_index(drop=True)

model = NetworkModel(5, make_search(make_order_rule(ORDER))).fit(x, y)
binned = apply_discretizer(x, model.rules)
borrower = binned.iloc[0].to_dict()

print(borrower)
print("actual label:", y.iloc[0])
print("current chance:", model.net.chance_of_default(borrower))
for feature in ["duration_months", "credit_amount", "checking_status"]:
    print(feature, what_if(model.net, borrower, feature))
print("default parents:", model.net.parents["default"])
