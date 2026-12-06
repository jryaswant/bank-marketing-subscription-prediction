# Bank Marketing – Who Will Sign Up?

**Python · pandas · scikit-learn · Jupyter** | RMIT Machine Learning course project, Semester 1 2026 (High Distinction) | Team of 3

A model that predicts which bank customers are likely to open a term deposit, so a marketing team can **call the most promising customers first** instead of everyone on the list.

![Model comparison](images/model_comparison.png)

---

## The business problem

A Portuguese bank ran phone campaigns to sell term deposits. **Only about 11% of customers said yes**, so most calls were wasted. The goal was to rank customers by how likely they are to subscribe.

## Data

- **UCI Bank Marketing dataset** (Moro et al., 2014): 41,188 campaign calls with customer details (age, job, loans), campaign history and economic indicators.
- **Cleaning:** removed 12 duplicate rows and 4 calls that never happened (duration = 0). "Unknown" values were kept as their own category, because missing information can itself be a signal.
- **Modelling sample:** 5,000 rows, stratified so it keeps the same 11% yes-rate.

## Approach

1. **Stopped a data leak.** Dropped `duration` (call length). It predicts the outcome almost perfectly, but it is only known *after* the call ends, so a real marketer can't use it to decide who to call.
2. **Prepared the data properly.** One-hot encoding, an 80/20 stratified split, and scaling and feature selection (top 15 features) **fitted on training data only**, so no test data leaked in.
3. **Tuned six models:** Logistic Regression, KNN, Decision Tree, Random Forest, Naive Bayes and Gradient Boosting, using 5-fold stratified cross-validation. Models were **scored on F1, not accuracy**, with class weighting turned on where supported.
4. **Compared them fairly** with paired t-tests on cross-validation F1 scores.

```python
# Score on F1 (not accuracy) and balance the classes, because only ~11% of customers say yes
grid_rf = GridSearchCV(
    RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1),
    param_grid_rf, cv=cv_splitter, scoring="f1", n_jobs=-1
)
```

## Results (test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree | 0.830 | 0.346 | 0.566 | **0.430** | 0.753 |
| **Random Forest** | 0.824 | 0.339 | **0.584** | 0.429 | 0.744 |
| Logistic Regression | 0.826 | 0.339 | 0.566 | 0.424 | **0.761** |
| Naive Bayes | 0.872 | 0.427 | 0.389 | 0.407 | 0.737 |
| Gradient Boosting | **0.892** | 0.542 | 0.283 | 0.372 | 0.724 |
| KNN | 0.878 | 0.426 | 0.230 | 0.299 | 0.648 |

## What it means

- **Accuracy is a trap here.** A model that says "no" to everyone would score about 89%. The most accurate model (Gradient Boosting, 89.2%) found only **28%** of real subscribers. Class-weighted Random Forest found **58%**.
- **Random Forest had the best cross-validation F1 (0.440).** It was significantly better than KNN (p = 0.049) and Gradient Boosting (p = 0.037).
- **But it was statistically tied with Logistic Regression** (p = 0.74). Logistic Regression is much easier to explain to a marketing manager, so it is a sound practical choice.
- **Top predictors:** economic conditions (number employed, Euribor rate, employment variation rate) and **past campaign success**. Customers who said yes before are far more likely to say yes again.

| Strongest features | ROC curves |
|---|---|
| ![Feature scores](images/feature_scores.png) | ![ROC curves](images/roc_curves.png) |

## Limitations

- The data comes from one bank between 2008 and 2010, so the model should be re-checked on current campaign data before real use.
- Results come from a 5,000-row sample, so small differences between models aren't meaningful (hence the t-tests).

## Team

Pavan Suryesh Ramesh Santhini, Purna Bahadur Karki Ram Bahadur and Yaswant Jayalakshmi Raghulraj.

*This is a summary of a graded RMIT assessment. The full notebook isn't published, to respect academic integrity rules. I'm happy to walk through the code in an interview.*
