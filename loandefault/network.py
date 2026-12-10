import numpy as np
from loandefault.discretize import RARE, apply_discretizer, fit_discretizer

# how much we add to every count so nothin ever ends up exactly 0 probability
ALPHA = 1.0
DEFAULT = "default"

# works out all the possible values for every column (domain = what values a thing can take)
# plus the "other" bucket from the discretizer
def get_domains(rules):
    domains = {}
    for column in rules:
        domains[column]=list(rules[column]["keep"])+[RARE]
    domains[DEFAULT]=["0","1"]
    return domains

# sticks the label column onto the binned features, turn it into string so it matches domain
def add_default(binned, default):
    data = binned.copy()
    data[DEFAULT] = np.array(default).astype(int).astype(str)
    return data

# counts how many times each (combo of parent values, node value) shows up in the data
# this is basically just a big tally, nothing smart going on
def count_cases(data, node, parents):
    counts = {}
    totals = {}
    values = data[node].tolist()
    columns = []
    for parent in parents:
        columns.append(data[parent].tolist())
    for i in range(len(values)):
        key = []
        for column in columns:
            key.append(column[i])
        key = tuple(key)
        counts[(key, values[i])] = counts.get((key, values[i]), 0) + 1
        totals[key] = totals.get(key, 0) + 1
    return counts, totals


# turns raw counts into an actual probability. the ALPHA smoothing means we never
# get a flat 0 or divide by 0 even if we never saw that combo before
def get_probability(counts, totals, domain_size, key, value):
    top = counts.get((key, value), 0) + ALPHA
    bottom = totals.get(key, 0) + ALPHA * domain_size
    return top / bottom

# the actual bayes net, just a dict of parents plus the counted up probability tables
class BayesNet:
    def __init__(self, parents, domains):
        self.parents = parents
        self.domains = domains
        self.children = {}
        for node in parents:
            self.children[node] = []
        # flip the parents dict round so we also know who the children of each node are
        for node in parents:
            for parent in parents[node]:
                self.children[parent].append(node)

    # go thru every node one at a time and count up its table from the training data
    def fit(self, data):
        self.counts = {}
        self.totals = {}
        for node in self.parents:
            self.counts[node], self.totals[node] = count_cases(
                data, node, self.parents[node])
        return self

    # look up P(node | its parents) for a single row (case is a dict of value for every col)
    def lookup(self, node, case):
        key = []
        for parent in self.parents[node]:
            key.append(case[parent])
        key = tuple(key)
        size = len(self.domains[node])
        return get_probability(
            self.counts[node], self.totals[node], size, key, case[node])

    # works out P(default | everything else) by trying both 0 and 1 for default and normalizing
    # this only works because we always have every single feature filled in already,
    # theres no actual "inference" happening here with missing stuff
    def chance_of_default(self, evidence):
        scores = {}
        for value in self.domains[DEFAULT]:
            case = dict(evidence)
            case[DEFAULT] = value
            score = self.lookup(DEFAULT, case)
            for child in self.children[DEFAULT]:
                score *= self.lookup(child, case)
            scores[value] = score
        return scores["1"] / (scores["0"] + scores["1"])
    
# the dumb/naive version, default causes every feature and features dont talk to eachother
def naive_parents(data,domains):
    parents = {DEFAULT: []}
    for column in data.columns:
        if column != DEFAULT:
            parents[column] = [DEFAULT]
    return parents


# wraps BayesNet up so it looks like a normal sklearn style model, fit() then predict_proba()
class NetworkModel:
    def __init__(self, n_bins, get_parents):
        self.n_bins = n_bins
        self.get_parents = get_parents

    def fit(self, features, default):
        self.rules = fit_discretizer(features, self.n_bins)
        data = add_default(apply_discretizer(features, self.rules), default)
        domains = get_domains(self.rules)
        parents = self.get_parents(data, domains)
        self.net = BayesNet(parents, domains).fit(data)
        return self

    # bin the new rows the same way as training then just ask the net for the chance
    def predict_proba(self, features):
        binned = apply_discretizer(features, self.rules)
        probabilities = []
        for row in binned.to_dict("records"):
            p = self.net.chance_of_default(row)
            probabilities.append([1 - p, p])
        return np.array(probabilities)
