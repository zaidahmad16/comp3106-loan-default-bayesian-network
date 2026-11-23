from loandefault.data import load_credit

features, default = load_credit("data/cs-training.csv")
print(features.shape)
print(default.mean())
print(features.isna().sum())