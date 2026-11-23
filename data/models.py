import numpy as np
import pandas as pd
from sklearn.naive_bayes import CategoricalNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from .discretize import RARE, apply_discretizer, fit_discretizer

NB_BINS = [3, 5, 8]
TREE_DEPTHS = [3, 5, 8]
KNN_NEIGHBOURS = [5, 15, 31]
MIN_LEAF = 10
SEED = 3106


def to_numbers(features, columns):
    dummies = pd.get_dummies(features)
    return dummies.reindex(columns=columns, fill_value=0).astype(float).to_numpy()


class NaiveBayesModel:
    def __init__(self, n_bins):
        self.n_bins = n_bins

    def encode(self, features):
        binned = apply_discretizer(features, self.rules)
        codes = []
        for column in features.columns:
            categories = self.rules[column]["keep"] + [RARE]
            column_codes = []
            for label in binned[column]:
                column_codes.append(categories.index(label))
            codes.append(column_codes)
        return np.array(codes).T

    def fit(self, features, default):
        self.rules = fit_discretizer(features, self.n_bins)
        sizes = []
        for column in features.columns:
            sizes.append(len(self.rules[column]["keep"]) + 1)
        self.model = CategoricalNB(alpha=1.0, min_categories=sizes)
        self.model.fit(self.encode(features), default)
        return self

    def predict_proba(self, features):
        return self.model.predict_proba(self.encode(features))


class TreeModel:
    def __init__(self, max_depth):
        self.max_depth = max_depth

    def fit(self, features, default):
        self.columns = pd.get_dummies(features).columns
        self.model = DecisionTreeClassifier(
            max_depth=self.max_depth, min_samples_leaf=MIN_LEAF, random_state=SEED
        )
        self.model.fit(to_numbers(features, self.columns), default)
        return self

    def predict_proba(self, features):
        return self.model.predict_proba(to_numbers(features, self.columns))


class KNNModel:
    def __init__(self, k):
        self.k = k

    def fit(self, features, default):
        self.columns = pd.get_dummies(features).columns
        matrix = to_numbers(features, self.columns)
        self.mean = matrix.mean(axis=0)
        self.std = matrix.std(axis=0)
        self.std[self.std == 0] = 1
        self.model = KNeighborsClassifier(n_neighbors=self.k)
        self.model.fit((matrix - self.mean) / self.std, default)
        return self

    def predict_proba(self, features):
        matrix = to_numbers(features, self.columns)
        return self.model.predict_proba((matrix - self.mean) / self.std)