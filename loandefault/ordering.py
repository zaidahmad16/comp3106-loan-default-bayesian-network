ORDER = [
    "age", "personal_status_sex", "foreign_worker", "people_liable",
    "checking_status", "savings", "credit_history", "existing_credits",
    "employment_since", "job", "housing", "property", "residence_since",
    "telephone", "other_installment_plans",
    "purpose", "credit_amount", "duration_months", "installment_rate",
    "other_debtors",
    "default",
]

CREDIT_ORDER = [
    "age", "NumberOfDependents",
    "MonthlyIncome", "NumberRealEstateLoansOrLines", "NumberOfOpenCreditLinesAndLoans",
    "DebtRatio", "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "default",
]

def make_order_rule(order):
    position = {}
    for i in range(len(order)):
        position[order[i]] = i

    def allowed(parent, child):
        return position[parent] < position[child]
    return allowed