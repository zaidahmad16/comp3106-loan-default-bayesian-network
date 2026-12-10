from loandefault.data import load_german, load_split
from loandefault.discretize import apply_discretizer, fit_discretizer
from loandefault.network import (
    add_default, count_cases, get_domains, get_probability,
)

# another sanity check, makes sure get_probability matches counting it by hand and
# that all the probabilities for a node actually add up to 1
features, default = load_german("data/german.data")
train, test = load_split("data/german_split.json")
x = features.iloc[train].reset_index(drop=True)
y = default.iloc[train].reset_index(drop=True)

rules = fit_discretizer(x, 5)
data = add_default(apply_discretizer(x, rules), y)
domains = get_domains(rules)

size = len(domains["savings"])
counts, totals = count_cases(data, "savings", [])
total = 0
for value in domains["savings"]:
    p = get_probability(counts, totals, size, (), value)
    print(value, round(p, 4))
    total += p
print("sum", round(total, 6))

n = (data["savings"] == "A61").sum()
print("by hand A61", round((n + 1) / (800 + size), 4))

counts, totals = count_cases(data, "default", ["savings"])
for key in domains["savings"]:
    row = 0
    for value in domains["default"]:
        row += get_probability(counts, totals, 2, (key,), value)
    print(key, round(row, 6))
