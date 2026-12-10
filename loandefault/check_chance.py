from loandefault.data import load_german, load_split
from loandefault.discretize import apply_discretizer, fit_discretizer
from loandefault.network import BayesNet, add_default, get_domains

# just a sanity check script, builds a tiny 3 node network by hand and checks that
# chance_of_default() gives the same number as multiplying it out ourselves
features, default = load_german("data/german.data")
train, test = load_split("data/german_split.json")
x = features.iloc[train].reset_index(drop=True)
y = default.iloc[train].reset_index(drop=True)

rules = fit_discretizer(x, 5)
data = add_default(apply_discretizer(x, rules), y)
domains = get_domains(rules)

parents = {
    "default": [],
    "savings": ["default"],
    "checking_status": ["default"],
}
net = BayesNet(parents, domains).fit(data)

row = data.iloc[0].to_dict()
print("row", row["savings"], row["checking_status"])
num = {}
for d in ["0", "1"]:
    case = dict(row)
    case["default"] = d
    p_d = net.lookup("default", case)
    p_s = net.lookup("savings", case)
    p_c = net.lookup("checking_status", case)
    num[d] = p_d * p_s * p_c
    print(d, round(p_d, 4), round(p_s, 4), round(p_c, 4), "product", round(num[d], 6))
print("by hand", round(num["1"] / (num["0"] + num["1"]), 4))
print("method", round(net.chance_of_default(row), 4))
