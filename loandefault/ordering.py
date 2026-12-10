# the order features go in for german credit. idea is stuff like age cant be
# "caused" by stuff that happens later like the loan amount, so arrows only go forward
ORDER = [
    "age", "personal_status_sex", "foreign_worker", "people_liable",
    "checking_status", "savings", "credit_history", "existing_credits",
    "employment_since", "job", "housing", "property", "residence_since",
    "telephone", "other_installment_plans",
    "purpose", "credit_amount", "duration_months", "installment_rate",
    "other_debtors",
    "default",
]

# same idea but for the give me some credit dataset
CREDIT_ORDER = [
    "age", "NumberOfDependents",
    "MonthlyIncome", "NumberRealEstateLoansOrLines", "NumberOfOpenCreditLinesAndLoans",
    "DebtRatio", "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "default",
]

# turns the list above into a function the search can use to check if an arrow is allowed
# basicaly just says "parent has to come before child in the list"
def make_order_rule(order):
    position = {}
    for i in range(len(order)):
        position[order[i]] = i

    def allowed(parent, child):
        return position[parent] < position[child]
    return allowed
