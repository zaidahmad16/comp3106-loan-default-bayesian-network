import math

from loandefault.network import count_cases

# dont let a node have more than 3 parents, keeps the tables from blowing up in size
MAX_PARENTS = 3
# smallest improvement we count as actually better, basically just avoid float noise
MIN_GAIN = 1e-9
NO_RULES_WEIGHT = 0.5
RULES_WEIGHT = 0.25


# when there is no ordering rule, let any arrow happen between any two nodes
def any_arrow(parent, child):
    return True


# scores how good this node's table is given these parents.
# loglik = how well it fits the data, penalty = BIC-ish cost for the table being bigger
# weight just scales the penalty up/down, used to tune how many arrows we end up with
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


# walks up the parent chain to check if "ancestor" is somewhere above "node"
# need this so we dont add an arrow that would make a loop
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


# greedy hill climbing search for the arrows. keeps trying add/remove/flip one
# arrow at a time and takes whichever move helps the most, until nothing helps anymore
def learn_parents(data, domains, allowed, weight=1.0):
    nodes = list(data.columns)
    parents = {}
    for node in nodes:
        parents[node] = []
    cache = {}

    # cache scores so we dont recompute the same thing a million times, this is slow otherwise
    def local(node, chosen):
        key = (node, tuple(sorted(chosen)))
        if key not in cache:
                        cache[key] = score_node(data, domains, node, list(key[1]), weight)
        return cache[key]

    while True:
        best_gain = MIN_GAIN
        best_move = None
        # just brute force every possible pair and see what the best single move is
        for a in nodes:
            for b in nodes:
                if a == b:
                    continue
                if a in parents[b]:
                    # a is already a parent of b, check if removing (or flipping) it helps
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
                    # a is not a parent yet, check if adding it would help (and its allowed + no cycle)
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


# just bundles up the allowed-rule + weight into a function that matches what NetworkModel expects
def make_search(allowed, weight=1.0):
    def get_parents(data, domains):
        return learn_parents(data, domains, allowed, weight)
    return get_parents
