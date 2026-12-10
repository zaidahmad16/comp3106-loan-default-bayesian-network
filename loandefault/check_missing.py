from loandefault.data import load_credit
from loandefault.discretize import apply_discretizer, fit_discretizer

# checks how the discretizer handles the missing values in monthlyincome/dependents,
# just eyeballing the counts look right
features, default = load_credit("data/cs-training.csv")
rules = fit_discretizer(features, 5)
binned = apply_discretizer(features, rules)

print(binned["MonthlyIncome"].value_counts())
print(binned["NumberOfDependents"].value_counts())
print(rules["MonthlyIncome"]["keep"])
