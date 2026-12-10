import sys

from loandefault.evaluate import make_folds, run_final
from loandefault.experiment import load_experiment, make_baseline_makers, make_network_makers

# usage: python run_final.py german   (or credit)
# this is the real/final numbers that go in the README, scored once on the locked test set
name = sys.argv[1]
settings, order, x, y, x_test, y_test = load_experiment(name)
folds = make_folds(y)

makers = make_baseline_makers(settings)
makers.update(make_network_makers(settings, order))

table = run_final(makers, x, y, folds, x_test, y_test, settings["column"], settings["lowest"])
columns = ["model"] + settings["scores"] + ["tp", "fp", "fn", "tn"]
print(table[columns].round(3).to_string(index=False))
