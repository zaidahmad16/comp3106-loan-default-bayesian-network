# the markov blanket is just: a node's parents, its children, and the other parents
# of its children. its the smallest set of stuff you need to know to predict the node
def markov_blanket(net, node):
    blanket = set(net.parents[node]) | set(net.children[node])
    for child in net.children[node]:
        blanket |= set(net.parents[child])
    blanket.discard(node)
    return blanket


# figures out which original columns the decision tree actually used, by looking at
# which one-hot columns got nonzero importance and mapping them back to the real name
def tree_features(model, columns):
    pipeline = model.model
    names = pipeline[0].get_feature_names_out()
    importances = pipeline[-1].feature_importances_
    used = set()
    for name, importance in zip(names, importances):
        if importance <= 0:
            continue
        name = name.split("__", 1)[1]
        for column in columns:
            if name == column or name.startswith(column + "_") or name == "missingindicator_" + column:
                used.add(column)
    return used
