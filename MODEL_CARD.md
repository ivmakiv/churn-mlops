# Model card for churn-classifier v2

## Model details

Logistic regression in a scikit-learn pipeline with ratio features, scaling, and one-hot encoding.
Trained 2026-12-09 with C = 1.0. Registry alias **@champion**.
MLflow run **ba2f1afbfb444a459d8a656b173e7c55**. Git commit **e55ce9c**.

## Intended use

Rank residential customers by risk of cancelling next month so the retention team can prioritize
about 300 calls per week. An agent reviews the score before deciding how to contact a customer.

## Out-of-scope uses

Pricing, credit, fully automated decisions, business accounts, and decisions about customers
with no subscription history fall outside the evaluated scope.

## Training and evaluation data

Synthetic TelcoNova CRM export, DVC tag **data-v1**. After removing duplicates, the stratified
split used 4,000 customers for training and held out 1,000 for evaluation.
Churn prevalence was 27.3% in training and 27.3% in evaluation.
Model tuning used cross-validation within the training data.

## Metrics

Precision and recall use threshold 0.5.

| Split | Customers | ROC AUC | Precision | Recall |
|---|---:|---:|---:|---:|
| Test overall | 1000 | 0.8571 | 0.6976 | 0.5238 |
| Senior customers | 169 | 0.8440 | 0.7500 | 0.5455 |
| Other customers | 831 | 0.8592 | 0.6848 | 0.5183 |

## Limitations

These results come from one synthetic export. Changes to pricing, offers, or support may change
performance. The scores were evaluated for ranking and are unsuitable for financial forecasts
without further calibration and validation. ROC AUC and profit at a fixed call capacity can
favor different models.

## Ethical considerations

The pipeline uses the age-group flag **is_senior**. Review performance and offer outcomes by
age group, and give seniors the same access to retention offers. Pseudonymize and restrict
access to real customer records.

## Owners and contact

Course scenario owners are the TelcoNova ML team (ml-team@telconova.example) and the head of retention.
