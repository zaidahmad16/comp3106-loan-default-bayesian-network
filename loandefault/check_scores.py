from loandefault.evaluate import get_scores

default = [1, 1, 0, 0, 0, 1]
probabilities = [0.9, 0.2, 0.6, 0.1, 0.3, 0.7]
print(get_scores(default, probabilities))