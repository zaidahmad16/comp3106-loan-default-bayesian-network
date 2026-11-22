import numpy as np
from loandefault.discretize import RARE, apply_discretizer, fit_discretizer
ALPHA = 1.0
DEFAULT = "default"

def get_domains(rules):
    domains = {}
    for column in rules:
        domains[column]=list(rules[column]["keep"])+[RARE]
    domains[DEFAULT]=["0","1"]
    return domains

def add_default(binned, default):
    data = binned.copy()
    data[DEFAULT] = np.array(default).astype(int).astype(str)
    return data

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


def get_probability(counts, totals, domain_size, key, value):
    top = counts.get((key, value), 0) + ALPHA
    bottom = totals.get(key, 0) + ALPHA * domain_size
    return top / bottom

class BayesNet:
    def __init__(self, parents, domains):
        self.parents = parents
        self.domains = domains
        self.children = {}
        for node in parents:
            self.children[node] = []
        for node in parents:
            for parent in parents[node]:
                self.children[parent].append(node)

    def fit(self, data):
        self.counts = {}
        self.totals = {}
        for node in self.parents:
            self.counts[node], self.totals[node] = count_cases(
                data, node, self.parents[node])
        return self

    def lookup(self, node, case):
        key = []
        for parent in self.parents[node]:
            key.append(case[parent])
        key = tuple(key)
        size = len(self.domains[node])
        return get_probability(
            self.counts[node], self.totals[node], size, key, case[node])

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
    
def naive_parents(data,domains):
    parents = {DEFAULT: []}
    for column in data.columns:
        if column != DEFAULT:
            parents[column] = [DEFAULT]
    return parents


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

    def predict_proba(self, features):
        binned = apply_discretizer(features, self.rules)
        probabilities = []
        for row in binned.to_dict("records"):
            p = self.net.chance_of_default(row)
            probabilities.append([1 - p, p])
        return np.array(probabilities)