# Production readiness review

| Area | Question | Where in the project | Evidence |
| --- | --- | --- | --- |
| Reproducibility | Can anyone rebuild this exact model from a commit? | Git, `uv.lock`, DVC, `dvc.lock` | `make pipeline` runs the locked prepare, train and evaluate stages. The `data-v2` tag identifies the retraining data pointer. |
| Data | Is the input validated, versioned and documented? | Pandera, Pydantic, DVC | `src/churn/schema.py` validates training data, `src/churn/api.py` validates inference inputs, and `data/raw/customers.csv.dvc` tracks the input. The batch exercise accepted 999 rows and quarantined one. |
| Quality | Does the model pass its gate, beat a baseline and behave sensibly on slices? | Evaluation and model tests | `reports/metrics.json` contains the holdout results. The [deliberate failing CI run](https://github.com/ivmakiv/churn-mlops/actions/runs/49521620028) rejected a model against a 0.95 ROC-AUC gate. |
| Lineage | Can a prediction be traced to its model, run, data and code? | Prediction version, registry tags, MLflow | `/model` exposes version and run ID. `models/metadata.json`, the registry and `MODEL_CARD.md` record the model lineage. |
| Delivery | Is delivery automated, and can it be rolled back? | GitHub Actions, GHCR, Kubernetes, MLflow aliases | The [main workflow](https://github.com/ivmakiv/churn-mlops/actions/runs/49520987534) published an image that was pulled and run locally. The Kubernetes rollout and rollback passed under load with 108,205 successful requests and zero failures in the recheck. The canary handled 246 of 1,000 customers and rolled back to version 2 without a client error when version 3 was stopped. Required-check enforcement has no evidence. GitHub returned 403 when configuring branch protection on the private repository. |
| Operations | Can operators see latency, errors, inputs and predictions? Who is alerted? | Prometheus, Grafana, alert rules | `ChurnRateShift` and `ApiDown` each reached `firing` in Lab 4.1. The dashboard was provisioned and the Prometheus scrape target was up. Evidence is in `reports/monitoring/` locally. Notification delivery has no evidence because the stack has no Alertmanager. |
| Drift | Can the team detect degradation and retrain? | Drift reports, retraining and promotion | `src/churn/monitoring.py`, `tests/test_monitoring.py`, and `docs/workflows/drift-check.example.yml` cover detection and the review workflow. For version 2, the post-increase week flagged drift in monthly charges and support calls. Holdout ROC AUC was 0.8571 and dropped to 0.7960 on that week, prompting retraining. On that same recent window, the promoted v3 scored 0.8942 with no monitored feature drift or degradation; local results are in `reports/drift-week8-v3.json`. |
| Documentation | Is there a model card with intended and out-of-scope uses? | `MODEL_CARD.md` | The card records the training dataset, metrics, intended use and limitations. |
| Responsibility | Have risks to people and human oversight been considered? | Classroom assessment below and `MODEL_CARD.md` | The use cases below document proposed oversight. Evidence from a production fairness audit or legal review is none. |

## Shadow monitoring

The disagreement share uses `rate(churn_shadow_disagreements_total[5m]) / rate(churn_shadow_abs_diff_count[5m])`. The mean absolute probability difference uses `rate(churn_shadow_abs_diff_sum[5m]) / rate(churn_shadow_abs_diff_count[5m])`. Both use only customers scored successfully by the shadow model. An empty interval produces no actionable comparison. Investigation should use the shadow log alongside the aggregate metrics.

## Container findings

The release image's Python dependency audit reported zero known findings. Trivy identified nine fixable high-severity findings in the Debian base image. The local evidence is in `reports/image-vulnerabilities.json` and `reports/sbom.json`. The exercise retained the upstream base image and recorded OS patching and rescanning as open release work.

## AI Act classroom assessment

Scenarios assessed on 15 December 2026 using the intended purpose and the [EU AI Act, Annex III](https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng). Review the classifications and safeguards with legal and compliance before live deployment.

| Scenario | Deployment and guardrails | Risk and governance |
| --- | --- | --- |
| Retention-call ranking | Start with shadow if the features change, then use a canary. Monitor latency, errors, predicted churn share and retention against a control group. | Likely minimal risk for the stated human-assisted marketing use. Limit collection and retention of personal data, keep the call decision with staff, and check treatment of older customers. |
| Consumer instalment eligibility | Compare in shadow first, then use a controlled canary with human review of refusals. Monitor errors, denial rates and approval disparities. | High risk for creditworthiness assessment. Document the data and decision process, log decisions, provide explanations and enable meaningful human intervention and contestation. |
| CV shortlisting | Start in shadow with a fairness audit. Compare selection rates by relevant group, monitor missed qualified candidates and require human review of rejections before any live use. | High risk for recruitment. Document validation, inform candidates, and keep a way to challenge outcomes. Stop deployment if the controls cannot support fair and reliable review. |
