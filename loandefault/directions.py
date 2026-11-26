from loandefault.discretize import MISSING
from loandefault.whatif import what_if

FLAT = 1e-12


def count_moves(net, borrowers, features):
    counts = {}
    for feature in features:
        up = 0
        flat = 0
        down = 0
        for borrower in borrowers:
            answers = what_if(net, borrower, feature)
            values = [value for value in sorted(answers) if value != MISSING]
            for i in range(len(values) - 1):
                change = answers[values[i + 1]] - answers[values[i]]
                if abs(change) < FLAT:
                    flat += 1
                elif change > 0:
                    up += 1
                else:
                    down += 1
        counts[feature] = (up, flat, down)
    return counts