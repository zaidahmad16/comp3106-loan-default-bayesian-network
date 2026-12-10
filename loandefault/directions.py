from loandefault.discretize import MISSING
from loandefault.whatif import what_if

# anything smaller than this we just call "no real change" (flat), avoids float noise
FLAT = 1e-12


# checks a bunch of borrowers, for each one steps the feature up one range at a time
# and counts if the risk went up, down, or stayed flat. flat basically means this
# feature isnt even in the markov blanket so it cant actually change the answer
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
