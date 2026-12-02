# Ensemble Classifiers: Random Forest, Boosting and Stacking

## Learning objectives
This practical implements and compares:
- Decision Tree (single-model baseline)
- Random Forest (bagging-based ensemble)
- AdaBoost
- Gradient Boosting
- XGBoost
- Stacking (Decision Tree, KNN and SVM base learners with Logistic Regression as the meta-model)

## Dataset
The Breast Cancer Wisconsin dataset bundled with scikit-learn. It has 569 observations and 30 numeric features. The target is binary:
- `0`: malignant
- `1`: benign

This is an educational dataset exercise, not a medical diagnostic system.

## Requirements
Python 3.10 or later is recommended.

Create and activate a virtual environment (Windows PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you do not want to install XGBoost, remove `xgboost` from `requirements.txt`. The script will also skip XGBoost if it is not installed.

## Run

From the repository root:

```powershell
python src/ensemble_classifiers.py
```

The script prints classification reports and saves:
- `outputs/model_comparison.csv`
- `outputs/performance_comparison.png`
- confusion matrices for each model
- `outputs/random_forest_feature_importance.png`

The `outputs/` folder is excluded from Git by `.gitignore`. Remove `outputs/` from `.gitignore` if you want to commit generated results.

## Evaluation metrics
- Accuracy: proportion of all predictions that are correct.
- Precision: proportion of predicted positive cases that are actually positive.
- Recall: proportion of actual positive cases correctly identified.
- F1: harmonic mean of precision and recall.
- ROC-AUC: ranking/discrimination ability across classification thresholds.

In this dataset, scikit-learn label `1` means benign. Consider class-specific precision and recall in the printed classification report, rather than relying on accuracy alone.

## Questions for students
1. Compare Random Forest with the Decision Tree baseline.
2. Explain why Random Forest uses random bootstrap samples and random feature subsets.
3. Explain how AdaBoost changes sample weights after errors.
4. Explain how Gradient Boosting adds models sequentially to reduce a loss function.
5. What does XGBoost add to gradient boosting in terms of regularisation and computational efficiency?
6. Explain how Stacking uses predictions from base models as inputs to a meta-model.
7. Compare precision, recall, F1 and ROC-AUC. Which metric would you prioritise for a particular application, and why?
8. Does adding more estimators always improve generalisation?

## Concept summary
- **Bias**: error from overly simple assumptions; high bias is associated with underfitting.
- **Variance**: sensitivity to the training data; high variance is associated with overfitting.
- **Bagging / Random Forest**: trains learners on resampled data (and, for Random Forest, random feature subsets) and aggregates predictions; often helps reduce variance.
- **Boosting**: trains learners sequentially, with later learners focusing on remaining errors or gradients; often helps reduce bias.
- **Stacking**: combines predictions from different base learners using a trained meta-learner.

Results depend on the dataset, split, features and hyperparameters. Do not assume one ensemble method always wins.
