import math

from loandefault.network import count_cases

MAX_PARENTS = 3
MIN_GAIN = 1e-9
NO_RULES_WEIGHT = 0.5
RULES_WEIGHT = 0.25


def any_arrow(parent, child):
    return True


def score_node(data, domains, node, parents, weight=1.0):
    counts, totals = count_cases(data, node, parents)
    loglik = 0.0
    for (key, value), count in counts.items():
        loglik += count * math.log(count / totals[key])
    rows = 1
    for parent in parents:
        rows *= data[parent].nunique()
    penalty = weight * 0.5 * math.log(len(data)) * (data[node].nunique() - 1) * rows
    return loglik - penalty


def is_ancestor(parents, ancestor, node):
    stack = list(parents[node])
    seen = set()
    while stack:
        current = stack.pop()
        if current == ancestor:
            return True
        if current not in seen:
            seen.add(current)
            stack.extend(parents[current])
    return False


def learn_parents(data, domains, allowed, weight=1.0):
    nodes = list(data.columns)
    parents = {}
    for node in nodes:
        parents[node] = []
    cache = {}

    def local(node, chosen):
        key = (node, tuple(sorted(chosen)))
        if key not in cache:
                        cache[key] = score_node(data, domains, node, list(key[1]), weight)
        return cache[key]

    while True:
        best_gain = MIN_GAIN
        best_move = None
        for a in nodes:
            for b in nodes:
                if a == b:
                    continue
                if a in parents[b]:
                    without = [p for p in parents[b] if p != a]
                    removal = local(b, without) - local(b, parents[b])
                    if removal > best_gain:
                        best_gain = removal
                        best_move = ("remove", a, b)
                    if len(parents[a]) < MAX_PARENTS and allowed(b, a):
                        trial = dict(parents)
                        trial[b] = without
                        if not is_ancestor(trial, a, b):
                            flip = removal + local(a, parents[a] + [b]) - local(a, parents[a])
                            if flip > best_gain:
                                best_gain = flip
                                best_move = ("flip", a, b)
                else:
                    if len(parents[b]) < MAX_PARENTS and allowed(a, b):
                        if not is_ancestor(parents, b, a):
                            gain = local(b, parents[b] + [a]) - local(b, parents[b])
                            if gain > best_gain:
                                best_gain = gain
                                best_move = ("add", a, b)
        if best_move is None:
            break
        kind, a, b = best_move
        if kind == "add":
            parents[b] = parents[b] + [a]
        else:
            parents[b] = [p for p in parents[b] if p != a]
            if kind == "flip":
                parents[a] = parents[a] + [b]
    return parents


def make_search(allowed, weight=1.0):
    def get_parents(data, domains):
        return learn_parents(data, domains, allowed, weight)
    return get_parents