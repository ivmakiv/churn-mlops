# Model card for churn-classifier v3

## Model details

Logistic regression in a scikit-learn pipeline with ratio features, scaling, and one-hot encoding.
Trained 2026-12-15 with C = 1.0. Registry alias **@champion**.
MLflow run **67cd9c61f75545559556f0d2f9c84966**. Git commit **60c5d23**.

## Intended use

Rank residential customers by risk of cancelling next month so the retention team can prioritize
about 300 calls per week. An agent reviews the score before deciding how to contact a customer.

## Out-of-scope uses

Pricing, credit, fully automated decisions, business accounts, and decisions about customers
with no subscription history fall outside the evaluated scope.

## Training and evaluation data

Synthetic TelcoNova CRM export after the price increase, DVC tag **data-v2**. After removing duplicates,
the stratified split used 4,000 customers for training and held out 1,000 for evaluation.
Churn prevalence was 31.1% in training and 31.1% in evaluation.
The separate 600-customer week was used for promotion.

## Metrics

Precision and recall use threshold 0.5.

| Split | Customers | ROC AUC | Precision | Recall |
|---|---:|---:|---:|---:|
| Test overall | 1000 | 0.8714 | 0.6961 | 0.6334 |
| Senior customers | 159 | 0.8801 | 0.6481 | 0.7447 |
| Other customers | 841 | 0.8702 | 0.7074 | 0.6136 |
| Post-increase promotion week | 600 | 0.8942 | 0.7403 | 0.6826 |

## Rollback

Move `@champion` to version 2 with `python -m churn.registry alias champion 2`.
Run `make export` and rebuild the API image with `docker compose up --build -d api`.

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
