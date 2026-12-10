from loandefault.data import load_credit, make_split, save_split

# one time script to build the locked train/test split for give me some credit and
# save it to json, so we dont have to re-download/resplit every time we run stuff
features, default = load_credit("data/cs-training.csv")
train, test = make_split(default)
save_split("data/credit_split.json", train, test)

print(len(train), len(test))
print(default.iloc[train].mean(), default.iloc[test].mean())
print(len(set(train) & set(test)))
