# LendingClub credit risk modelling

I built this project to compare loan charge-off classifiers on historical LendingClub loans and to test whether a richer feature set or oversampling improved forecasts for a later origination cohort. The analysis uses Python and reports both ranking performance and the precision–recall trade-off at a validation-selected threshold.

## Results on the 2015 test cohort

The **L1 logistic model** ranked first on validation average precision (0.203). On the held-out 2015 cohort it reached **0.632 ROC-AUC** and **0.219 average precision**, compared with **0.589** and **0.193** for the three-feature logistic baseline. The highest-scored 10% of test loans had a **25.8% charge-off rate**, compared with **14.9%** across the test cohort. This corresponds to **1.74× top-decile lift**.

| Model | Test ROC-AUC | Test average precision | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|
| Logistic baseline | 0.589 | 0.193 | 18.6% | 56.1% | 0.279 |
| L1 logistic regression | **0.632** | **0.219** | **20.8%** | **57.2%** | **0.305** |
| L1 logistic regression + SMOTENC | 0.614 | 0.212 | 20.6% | 50.9% | 0.293 |

Precision, recall and F1 use each model's validation-selected cutoff. The SMOTENC variant scored lower than the regular L1 model on validation and test average precision. The improvement over the simple baseline combines the expanded feature set and L1 regularisation.

The [full metrics](results/metrics.json) include the selection criteria, cohort counts, and confusion matrices. The [test CSV](results/test_metrics.csv) provides the same test results in spreadsheet-friendly form.

![ROC and precision–recall curves for the 2015 loan cohort](results/test_curves.png)

## Data and target

The input is a historical LendingClub accepted-loans CSV. A public source is Nathan George's [LendingClub archive](https://www.kaggle.com/datasets/wordsforthewise/lending-club). The results here use the local `lending_club_loans.csv` extract, which contains 2,260,668 raw records. The script accepts that extract or a compatible accepted-loans CSV with the same required columns.

I focus on **36-month loans originated from 2007 through 2015** to allow more time for repayment outcomes to resolve. The positive outcome is `Charged Off`, and the negative outcome is `Fully Paid`. The cohort audit counts loans with other statuses, including unresolved loans, separately. Predictors are restricted to loan and borrower attributes available around origination. I extract years of employment from the text field and calculate credit-history length as of the issue month. The model features omit repayment and collection information, loan grades, and interest rates.

The timing split uses loans issued **through 2013** for training, **2014** for model and threshold selection, and **2015** for testing. All three models use the same cohorts. The median imputers, robust scaling, and categorical encoder are fitted on training data. SMOTENC, which can resample mixed numerical and categorical inputs, is applied within the training cohort only. [SMOTENC documentation](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html)

| Cohort | Origination dates | Resolved loans | Charge-offs | Charge-off rate |
|---|---|---:|---:|---:|
| Train | June 2007–December 2013 | 172,988 | 21,508 | 12.4% |
| Validation | January–December 2014 | 162,570 | 22,315 | 13.7% |
| Test | January–December 2015 | 282,853 | 42,048 | 14.9% |

The term and vintage filters leave 621,169 records. Of these, 618,411 have one of the two target statuses. The other 2,758 include 320 unresolved loans and 2,438 loans with legacy credit-policy status codes.

## Model comparison

| Model | Design |
|---|---|
| Logistic baseline | L2 logistic regression using annual income, debt-to-income ratio, and loan amount |
| L1 logistic regression | Regularised logistic regression with credit-history, employment, utilisation, inquiry, and categorical features alongside the baseline features |
| L1 logistic regression + SMOTENC | Same feature set and regularisation as the L1 model, with training-only oversampling to reach a 1:2 charge-off-to-paid ratio |

I select the model with the highest validation average precision. I select a cutoff for each model by maximising F1 on validation and carry those cutoffs into the test cohort. **Average precision** summarises precision and recall across thresholds. The test charge-off rate provides the reference level for an uninformative ranking. **Top-decile lift** divides the observed charge-off rate among the highest-scored 10% of loans by the charge-off rate across the test cohort. [Scikit-learn average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

## Limitations

- The target describes the recorded final status of **funded, resolved loans** in this snapshot. The sample excludes unresolved cases, with coverage limited to these borrowers and historical vintages.
- The chronological test compares loans issued later. The static snapshot lacks a history of when each label became observable, so the split gives a retrospective check on later vintages. A point-in-time lending backtest would require historical status snapshots and a fixed outcome horizon.
- Scores are evaluated as rankings. The F1 cutoff gives precision and recall equal weight, and a lending decision threshold would require explicit cost assumptions and calibration.

## Reproduce

Use Python 3.12 and provide the compatible loan extract as a local file. The package contains the analysis code and aggregate results.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python model_pipeline.py --data data/lending_club_loans.csv --output results
```

The command writes `metrics.json`, `test_metrics.csv`, and `test_curves.png` to the output directory.
