from loandefault.data import load_german, load_split
from loandefault.discretize import apply_discretizer, fit_discretizer
from loandefault.network import add_default, get_domains
from loandefault.search import any_arrow, learn_parents, score_node

# checks which single feature gives the biggest score improvement if added as a
# parent of default by itself, just to sanity check the search is picking sensible stuff
features, default = load_german("data/german.data")
train, test = load_split("data/german_split.json")
x = features.iloc[train].reset_index(drop=True)
y = default.iloc[train].reset_index(drop=True)

rules = fit_discretizer(x, 5)
data = add_default(apply_discretizer(x, rules), y)
domains = get_domains(rules)

base = score_node(data, domains, "default", [])
gains = []
for column in x.columns:
    gains.append((score_node(data, domains, "default", [column]) - base, column))
gains.sort(reverse=True)
for gain, column in gains:
    print(column, round(gain, 1))

parents = learn_parents(data, domains, any_arrow)
print("parents of default:", parents["default"])
print("children of default:", [node for node in parents if "default" in parents[node]])
