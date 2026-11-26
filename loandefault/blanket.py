def markov_blanket(net, node):
    blanket = set(net.parents[node]) | set(net.children[node])
    for child in net.children[node]:
        blanket |= set(net.parents[child])
    blanket.discard(node)
    return blanket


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