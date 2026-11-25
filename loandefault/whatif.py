from loandefault.discretize import RARE


def what_if(net, evidence, feature):
    results = {}
    for value in sorted(net.domains[feature]):
        if value == RARE:
            continue
        case = dict(evidence)
        case[feature] = value
        results[value] = net.chance_of_default(case)
    return results