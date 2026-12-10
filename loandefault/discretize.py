import numpy as np
import pandas as pd

# which columns are actual numbers and need to get cut into ranges, everything else
# is already categorical so we leave it alone
NUMERIC = [
    "duration_months", "credit_amount", "installment_rate", "residence_since",
    "age", "existing_credits", "people_liable",
    "RevolvingUtilizationOfUnsecuredLines", "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio", "MonthlyIncome", "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate", "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfDependents",
]

# if a category shows up less than 1% of the time just lump it into "other", avoids
# tiny categories wrecking the probability tables
RARE_FRACTION = 0.01
RARE = "other"
MISSING = "missing"


# turns raw values into string labels, either the range index (if edges given) or just str()
def make_labels(values, edges):
    if edges is None:
        return values.astype(str)
    codes = np.searchsorted(edges, values.to_numpy(dtype=float), side="left")
    return pd.Series(codes, index=values.index).astype(str)


# works out the cut points for every numeric column (using quantiles so bins are
# roughly even sized) and which labels are common enough to keep vs lump into "other"
def fit_discretizer(features, n_bins):
    rules = {}
    min_count = max(2, int(np.ceil(RARE_FRACTION * len(features))))

    for column in features.columns:
        values = features[column]
        edges = None
        if column in NUMERIC and values.nunique() > n_bins:
            cut_points = []
            for i in range(1, n_bins):
                cut_points.append(values.quantile(i / n_bins))
            edges = sorted(set(cut_points))

        labels = make_labels(values, edges)
        counts = labels.value_counts()
        keep = []
        for label in counts.index:
            if counts[label] >= min_count:
                keep.append(label)

        rules[column] = {"edges": edges, "keep": keep}
    return rules


# applies the rules from fit_discretizer to actual data (train or test, doesnt matter)
# anything not in "keep" gets turned into RARE, even if its a brand new value we never saw
def apply_discretizer(features, rules):
    result = pd.DataFrame(index=features.index)
    for column in features.columns:
        rule = rules[column]
        labels = make_labels(features[column], rule["edges"])
        result[column] = labels.where(labels.isin(rule["keep"]), RARE)
    return result


# NOTE: this overwrites the make_labels above, this one is the real one that gets used
# cos it also handles NaN -> MISSING, the first one up top doesnt actually get called
def make_labels(values, edges):
    if edges is None:
        labels = values.astype(str)
    else:
        codes = np.searchsorted(edges, values.to_numpy(dtype=float), side="left")
        labels = pd.Series(codes, index=values.index).astype(str)
    return labels.where(values.notna(), MISSING)
