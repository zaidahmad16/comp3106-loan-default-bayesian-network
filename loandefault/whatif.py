from loandefault.discretize import RARE


# takes one borrower (evidence) and asks "what if this one feature was a different
# value, everything else the same" for every possible value of that feature.
# skips RARE cos thats not a real value, just the leftover bucket
def what_if(net, evidence, feature):
    results = {}
    for value in sorted(net.domains[feature]):
        if value == RARE:
            continue
        case = dict(evidence)
        case[feature] = value
        results[value] = net.chance_of_default(case)
    return results
