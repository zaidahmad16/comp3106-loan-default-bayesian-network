from loandefault.data import load_credit

# quick look at the credit dataset shape, default rate and how much is missing
features, default = load_credit("data/cs-training.csv")
print(features.shape)
print(default.mean())
print(features.isna().sum())
