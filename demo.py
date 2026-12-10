import sys

import pandas as pd

from loandefault.blanket import markov_blanket
from loandefault.discretize import NUMERIC, apply_discretizer
from loandefault.experiment import load_experiment, make_network_makers
from loandefault.whatif import what_if

# turns a bin code back into something human readable, like "up to 25.0" instead of "0"
def describe(rules, feature, code):
    edges = rules[feature]["edges"]
    if edges is None or not code.isdigit():
        return code
    i = int(code)
    if i == 0:
        return "up to " + str(round(edges[0], 2))
    if i == len(edges):
        return "above " + str(round(edges[-1], 2))
    return str(round(edges[i - 1], 2)) + " to " + str(round(edges[i], 2))


# usage: python demo.py german   (or credit)
name = sys.argv[1]
settings, order, x, y, x_test, y_test = load_experiment(name)
model = make_network_makers(settings, order)["learned_with_rules"]().fit(x, y)
# only ask about stuff that actually matters for default, no point asking everything
features = sorted(markov_blanket(model.net, "default"))
typical = x.mode().iloc[0]

print("The model uses these features to judge default risk:", ", ".join(features))
print("Press enter to keep the typical value in brackets.")
row = typical.copy()
for feature in features:
    if feature in NUMERIC:
        hint = "number"
    else:
        hint = "one of " + ", ".join(sorted(x[feature].astype(str).unique()))
    text = input(feature + " (" + hint + ") [" + str(typical[feature]) + "]: ").strip()
    if text:
        row[feature] = float(text) if feature in NUMERIC else text

# bin whatever the user typed the same way training data was binned, then just ask the net
evidence = apply_discretizer(pd.DataFrame([row]), model.rules).iloc[0].to_dict()
chance = model.net.chance_of_default(evidence)
cutoff = settings["demo_cutoff"]

print()
print("predicted chance of default:", round(chance, 3))
if chance >= cutoff:
    print("decision: flag as likely default (cutoff " + str(cutoff) + ")")
else:
    print("decision: approve (cutoff " + str(cutoff) + ")")

print()
print("what drives it: change one feature, keep the rest the same")
drivers = {}
for feature in features:
    drivers[feature] = what_if(model.net, evidence, feature)
# rank features by how much they can swing the chance, biggest swing first
ranked = sorted(features, key=lambda f: max(drivers[f].values()) - min(drivers[f].values()), reverse=True)
for feature in ranked:
    answers = drivers[feature]
    swing = max(answers.values()) - min(answers.values())
    print(feature, "(swing " + str(round(swing, 3)) + ")")
    for value in answers:
        marker = "   <- this borrower" if value == evidence[feature] else ""
        print("   ", describe(model.rules, feature, value), ":", round(answers[value], 3), marker)
