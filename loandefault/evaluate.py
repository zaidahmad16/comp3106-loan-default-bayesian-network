import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
N_FOLDS = 5
N_REPEATS = 5
SEED = 3106
CUTOFF = 0.5
FALSE_NEGATIVE_COST = 5
FALSE_POSITIVE_COST = 1

def make_folds(default):
    default = np.array(default)
    folds = []
    for repeat in range(N_REPEATS):
        rng = np.random.default_rng(SEED + repeat)
        groups = []
        for k in range(N_FOLDS):
            groups.append([])
        for label in [0, 1]:
            indices = np.where(default == label)[0]
            rng.shuffle(indices)
            for position in range(len(indices)):
                groups[position % N_FOLDS].append(int(indices[position]))
        for k in range(N_FOLDS):
            train = []
            for j in range(N_FOLDS):
                if j != k:
                    train.extend(groups[j])
            folds.append((np.array(sorted(train)), np.array(sorted(groups[k]))))
    return folds


def get_scores(default, probabilities, cutoff=CUTOFF):
    default = np.array(default)
    probabilities = np.array(probabilities)
    predicted = (probabilities >= cutoff).astype(int)
    false_negatives = int(((default == 1) & (predicted == 0)).sum())
    false_positives = int(((default == 0) & (predicted == 1)).sum())
    return {
        "accuracy": accuracy_score(default, predicted),
        "precision": precision_score(default, predicted, zero_division=0),
        "recall": recall_score(default, predicted, zero_division=0),
        "f1": f1_score(default, predicted, zero_division=0),
        "auc": roc_auc_score(default, probabilities),
        "cost": FALSE_NEGATIVE_COST * false_negatives + FALSE_POSITIVE_COST * false_positives,
    }


def cross_validate(make_model, features, default, folds):
    default = np.array(default)
    rows = []
    for i in range(len(folds)):
        train, test = folds[i]
        model = make_model()
        model.fit(features.iloc[train], default[train])
        probabilities = model.predict_proba(features.iloc[test])[:, 1]
        scores = get_scores(default[test], probabilities)
        scores["repeat"] = i // N_FOLDS
        scores["fold"] = i % N_FOLDS
        rows.append(scores)
    return pd.DataFrame(rows)

CUTOFFS = [round(0.02 * i, 2) for i in range(1, 50)]


def fold_probabilities(make_model, features, default, folds):
    default = np.array(default)
    pieces = []
    for train, test in folds:
        model = make_model()
        model.fit(features.iloc[train], default[train])
        probabilities = model.predict_proba(features.iloc[test])[:, 1]
        pieces.append((default[test], probabilities))
    return pieces


def cutoff_table(pieces):
    rows = []
    for cutoff in CUTOFFS:
        scores = pd.DataFrame([get_scores(d, p, cutoff) for d, p in pieces])
        row = scores.mean().to_dict()
        row["cutoff"] = cutoff
        rows.append(row)
    return pd.DataFrame(rows)


def choose_cutoff(table, column, lowest):
    if lowest:
        index = table[column].idxmin()
    else:
        index = table[column].idxmax()
    return table.loc[index, "cutoff"]

def run_final(makers, x, y, folds, x_test, y_test, column, lowest):
    actual = np.array(y_test)
    rows = []
    for name in makers:
        pieces = fold_probabilities(makers[name], x, y, folds)
        table = cutoff_table(pieces)
        cutoff = choose_cutoff(table, column, lowest)
        model = makers[name]()
        model.fit(x, y)
        probabilities = model.predict_proba(x_test)[:, 1]
        scores = get_scores(actual, probabilities, cutoff)
        predicted = (probabilities >= cutoff).astype(int)
        scores["model"] = name
        scores["cutoff"] = cutoff
        scores["tp"] = int(((actual == 1) & (predicted == 1)).sum())
        scores["fp"] = int(((actual == 0) & (predicted == 1)).sum())
        scores["fn"] = int(((actual == 1) & (predicted == 0)).sum())
        scores["tn"] = int(((actual == 0) & (predicted == 0)).sum())
        rows.append(scores)
    return pd.DataFrame(rows)