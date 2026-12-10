import json
import numpy as np
import pandas as pd

# column names for german credit, the raw file has no header so we gotta supply these
COLUMNS = [
    "checking_status", "duration_months", "credit_history", "purpose", "credit_amount",
    "savings", "employment_since", "installment_rate", "personal_status_sex", "other_debtors",
    "residence_since", "property", "age", "other_installment_plans", "housing",
    "existing_credits", "job", "people_liable", "telephone", "foreign_worker",
]

TEST_SIZE = 0.2
SEED = 3106


# loads the raw german credit txt file and splits into features + the default label.
# label is coded 1/2 in the raw data, 2 means bad/default so we turn that into 0/1
def load_german(path):
    column_names = COLUMNS + ["label"]
    data = pd.read_csv(path, sep=r"\s+", header=None, names=column_names)

    if data.shape != (1000, 21):
        raise ValueError("expected 1000 rows and 21 columns, got " + str(data.shape))
    if data.isna().any().any():
        raise ValueError("german credit should have no missing values")

    default = (data["label"] == 2).astype(int)
    features = data.drop(columns=["label"])
    return features, default


# splits rows into train/test, keeping the same ratio of defaults in both (stratified)
# seed is fixed so this is the same split every single time we run it
def make_split(default):
    rng = np.random.default_rng(SEED)
    default = np.array(default)
    train = []
    test = []
    for label in [0, 1]:
        indices = np.where(default == label)[0]
        rng.shuffle(indices)
        test_count = int(round(len(indices) * TEST_SIZE))
        test.extend(indices[:test_count].tolist())
        train.extend(indices[test_count:].tolist())
    return np.array(sorted(train)), np.array(sorted(test))


# just dumps the split to json so we can reuse the exact same train/test rows later,
# dont want the split changing every time someone reruns the code
def save_split(path, train_indices, test_indices):
    split = {"train": train_indices.tolist(), "test": test_indices.tolist()}
    with open(path, "w") as file:
        json.dump(split, file)


def load_split(path):
    with open(path) as file:
        split = json.load(file)
    return np.array(split["train"]), np.array(split["test"])

# loads the give me some credit csv (the kaggle one), first col is just a row id so
# we use it as the index and ignore it
def load_credit(path):
    data = pd.read_csv(path, index_col=0)

    if data.shape != (150000, 11):
        raise ValueError("expected 150000 rows and 11 columns, got " + str(data.shape))

    default = data["SeriousDlqin2yrs"].astype(int)
    features = data.drop(columns=["SeriousDlqin2yrs"])
    return features, default
