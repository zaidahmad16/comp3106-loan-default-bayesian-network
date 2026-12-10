# Explainable Bayesian Networks for Loan Default

COMP 3106 (Introduction to AI), Carleton University, Fall 2026. Zaid Ahmad.

## What this project is

Banks have to predict who is likely to default on a loan, and they also have to explain
that prediction to someone. A Bayesian network is a graph where each node is something we
know about the borrower (income, loan amount, credit history) and the arrows show which
things influence which. Every node has a probability table, so you can ask what happens to
a person's risk if the loan is shorter and get a real number back.

## Objectives

1. Learn Bayesian networks on two public credit datasets and compare them with other
   models from class on accuracy and cost.
2. Test whether limiting which arrows the network can learn (for example, a loan cannot
   cause someone's age) keeps accuracy while making the network easier to trust.
3. Put numbers on how explainable the networks are, instead of judging the graphs by eye.
4. Build a small demo: enter a borrower, see the predicted risk and what drives it.

## Methods

The Bayesian network code (arrow search, probability tables and inference) is written from
scratch in Python. scikit-learn is used only for the comparison models and the scores.

- **Data preparation:** number columns such as income are turned into ranges (3, 5 or 8,
  chosen on validation data). Very rare categories are merged, and a missing value becomes
  its own category.
- **Three networks:**
  1. Naive Bayes: the outcome points to every feature and the features do not connect.
  2. Learned network without rules: a search that starts with no arrows and tries adding,
     removing or flipping one, keeping a change if the network fits the data better.
  3. Learned network with rules: the same search, but features are put in an order
     (fixed traits, then financial history, then loan terms, then default) and arrows can
     only point forward. Each node has at most 3 incoming arrows.
- **Arrow score:** the search keeps a change if the data fit improves by more than a penalty for
  the extra table entries it adds (BIC). The penalty has a weight: 1.0 is plain BIC. On German
  Credit, plain BIC learned too few arrows into `default`, so smaller weights (0.5 without rules,
  0.25 with rules) were picked by cross-validation AUC. Give Me Some Credit uses 1.0.
- **Probabilities and questions:** tables are filled by counting, with a small added count
  so nothing ends up with probability zero. Questions are answered with variable
  elimination. A borrower is predicted to default when the chance is above a cutoff chosen
  on validation data.
- **Models to compare against:** Naive Bayes, a decision tree and nearest neighbour.

## Datasets

- German Credit: https://archive.ics.uci.edu/dataset/144 (1,000 borrowers). The files are already in `data/`.
- Give Me Some Credit: https://www.kaggle.com/c/GiveMeSomeCredit (150,000 borrowers). The file is not
  included in this repo. Download `cs-training.csv` from Kaggle and put it in `data/`.

German Credit's categorical columns are coded (`A11`, `A30`, `A61`, ...) rather than spelled out; the
full key is in `data/german.doc`. `checking_status`, the feature both learned networks end up relying
on most, is:

- `A11`: checking account balance below 0 DM (overdrawn)
- `A12`: 0 to 200 DM
- `A13`: 200 DM or more, or salary assignments for at least a year
- `A14`: no checking account at all

## Validation

For each dataset, 20% of the rows are kept aside as a test set and not touched until the
end. The other 80% is used to pick settings with 5-fold cross-validation, repeated 5 times.
Every split keeps the same share of defaults.

- **Prediction:** accuracy, precision, recall, F1 and AUC, plus the 5-to-1 cost on German
  Credit. On Give Me Some Credit the focus is precision, recall, F1 and AUC, because the
  classes are so uneven.

- **Explainability:** how often each arrow shows up when the network is relearned on random
  samples of the training rows (50 samples of 80% on German Credit, 20 samples of 30% on Give Me
  Some Credit; an arrow counts as stable if it shows up in at least 80% of the samples), whether
  what-if answers move in the obvious direction, and whether the Markov blanket of the default node
  matches the features the decision tree splits on.


## Results

All numbers below are on the locked 20% test set, scored once. The cutoff for each model was
chosen on the cross-validation folds, never on the test rows. German Credit picks the cutoff with the
lowest cost; Give Me Some Credit picks the highest F1.

Final settings (chosen on the training part only):

| | German Credit | Give Me Some Credit |
|---|---|---|
| Ranges for the networks | 5 | 8 |
| Penalty weight (no rules / rules) | 0.5 / 0.25 | 1.0 / 1.0 |
| Naive Bayes ranges | 8 | 8 |
| Decision tree depth | 4 | 6 |
| Nearest neighbour | 31 neighbours | 31 neighbours |

### Prediction

**German Credit** (200 test borrowers, 60 of them bad). Cost is 5 for each missed defaulter and
1 for each good borrower turned away. Rejecting everyone would cost 140 and approving everyone
would cost 300.

| Model | Cutoff | Precision | Recall | AUC | Cost |
|---|---:|---:|---:|---:|---:|
| Naive Bayes (scikit-learn) | 0.12 | 0.421 | 0.883 | 0.775 | 108 |
| Decision tree | 0.08 | 0.359 | 0.917 | 0.719 | 123 |
| Nearest neighbour | 0.18 | 0.392 | 0.933 | 0.755 | 107 |
| Naive network (ours) | 0.12 | 0.417 | 0.883 | 0.780 | 109 |
| Learned, no rules (ours) | 0.16 | 0.442 | 0.883 | 0.745 | 102 |
| Learned, with rules (ours) | 0.20 | 0.417 | 0.917 | 0.756 | 102 |

**Give Me Some Credit** (30,000 test borrowers, 2,005 of them defaults, 6.7%).

| Model | Cutoff | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| Naive Bayes (scikit-learn) | 0.36 | 0.380 | 0.458 | 0.416 | 0.844 |
| Decision tree | 0.20 | 0.377 | 0.469 | 0.418 | 0.841 |
| Nearest neighbour | 0.14 | 0.319 | 0.350 | 0.334 | 0.749 |
| Naive network (ours) | 0.36 | 0.380 | 0.458 | 0.416 | 0.844 |
| Learned, no rules (ours) | 0.18 | 0.345 | 0.509 | 0.411 | 0.842 |
| Learned, with rules (ours) | 0.22 | 0.357 | 0.453 | 0.399 | 0.833 |

What to take from these:

- On Give Me Some Credit the network with rules is 0.011 AUC below the best model
  (0.833 vs 0.844). That is inside the 0.02 target from the proposal.
- On German Credit the network with rules is 0.024 AUC below the best model (0.756 vs
  0.780), which is just outside the 0.02 target. Both learned networks have the lowest cost
  (102 vs 107 to 123 for the others), but with only 200 test rows that is a difference of a few
  borrowers, so it should not be read as a win.
- The chosen German cutoffs are between 0.08 and 0.20, close to the
  1/6 (about 0.17) that a 5-to-1 cost predicts.
- Our naive network gives exactly the same counts as scikit-learn's Naive Bayes on Give Me Some
  Credit (918, 1495, 1087, 26500 in every cell). That is a check that the from-scratch tables and
  inference are right.
- Nearest neighbour is clearly the weakest model on Give Me Some Credit (AUC 0.749).

### Explainability

**Arrow stability** (`outputs/stability_*.txt`). Each network is relearned on random samples of the
training rows, and we count how many arrows show up in at least 80% of the samples. Both networks
are compared at the same penalty weight.

| Dataset | Weight | Network | Distinct arrows seen | Stable arrows |
|---|---|---|---:|---:|
| German Credit | 0.25 | no rules | 174 | 8 |
| German Credit | 0.25 | with rules | 64 | 24 |
| German Credit | 0.5 | no rules | 82 | 6 |
| German Credit | 0.5 | with rules | 31 | 16 |
| Give Me Some Credit | 1.0 | no rules | 40 | 9 |
| Give Me Some Credit | 1.0 | with rules | 20 | 18 |

With rules, the same arrows come back much more often in every setting. Part of this is simply
that the rules fix the direction of each arrow, so a pair of features cannot flip direction from
sample to sample. The rules also remove many possible arrows.

**What-if direction** (`outputs/explain_*.txt`). We raise one feature one range at a time and count
how often the chance of default goes up, stays flat or goes down. "Flat" means the feature is outside
the Markov blanket of `default`, so it cannot change the answer.

- On Give Me Some Credit the late-payment counts raise the risk in 99.6% to 100% of steps whenever
  they are in the blanket. The one exception is the 60 to 89 days late count in the network with
  rules, which is flat because that network does not use it.
- Utilization of unsecured credit raises the risk in about 85% of steps in all three networks,
  including the naive one, so the steps that go the other way come from the data and the ranges, not
  from the rules.
- On German Credit the network with rules raises the risk for a longer loan in only 57% of steps,
  and the loan amount is flat. That network only uses `checking_status` and `duration_months`.

**Markov blanket vs the decision tree** (`outputs/explain_*.txt`). Every feature in a network's
blanket is also a feature the decision tree splits on, in all three networks on both datasets. The
overlap score (shared features divided by features in either) is low for the networks with rules
(0.25 on German Credit, 0.3 on Give Me Some Credit) only because the tree uses many more features
than the network needs. On Give Me Some Credit the network with rules uses three features: 30 to 59
days late, 90 days late and utilization. That is the 3-parent limit, so the limit may be holding it
back.

### Limits

- The German Credit test set is small (200 rows), and everything was run with one split (seed 3106).
- Arrows show which features the network lets influence which. They are not a claim about cause.
- The stability comparison is fair on weight but not fully equal: the rules change what arrows are
  allowed, not only which ones are found.

## How to run

Set up:

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put `cs-training.csv` from Kaggle in `data/` (see Datasets). The German Credit files and both locked
splits (`data/german_split.json`, `data/credit_split.json`) are already in the repo. To rebuild the
Give Me Some Credit split from the seed: `python -m loandefault.make_credit_split`.

Full pipeline (writes everything in `outputs/`):

```
mkdir -p outputs
python run_explain.py german | tee outputs/explain_german.txt
python run_explain.py credit | tee outputs/explain_credit.txt
python run_stability.py german | tee outputs/stability_german.txt
python run_stability.py credit | tee outputs/stability_credit.txt
python run_final.py german | tee outputs/final_german.txt
python run_final.py credit | tee outputs/final_credit.txt
```

The German Credit commands are the quick ones. The Give Me Some Credit commands are slow (nearest
neighbour alone is about 14 minutes on the full table), so start them when you can leave them.

Demo (press enter at a prompt to keep the typical value shown in brackets):

```
python demo.py german
python demo.py credit
```

It asks only for the features in the Markov blanket of `default`, then prints the predicted chance,
the decision at the cutoff, and a ranked what-if table.

## Project layout

- `loandefault/network.py`, `search.py`, `ordering.py`: the Bayesian network, the arrow search and
  the ordering rules.
- `loandefault/discretize.py`, `data.py`: ranges, rare and missing values, loading and splits.
- `loandefault/evaluate.py`, `models.py`: cross-validation, scores, cutoff search and the comparison
  models.
- `loandefault/stability.py`, `whatif.py`, `directions.py`, `blanket.py`: the explainability checks.
- `loandefault/experiment.py`: the final settings for each dataset.
- `run_*.py` and `demo.py`: the scripts above. The ones in `loandefault/` (`run_networks.py`,
  `run_weights.py`, `run_cutoffs_*.py`, `run_credit_networks.py`, `run_whatif.py`) were used to pick
  settings; run them with `python -m loandefault.<name>`. Their saved output is in `outputs/`
  (`credit_baselines_output.txt`, `credit_cutoffs_output.txt`, `credit_networks_bins358.txt`).
- `loandefault/check_*.py`: hand-check scripts for tables, chances and arrow gains.