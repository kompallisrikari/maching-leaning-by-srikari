"""
Ensemble Classifiers Practical
Random Forest, AdaBoost, Gradient Boosting, XGBoost and Stacking.

Dataset: Breast Cancer Wisconsin (built into scikit-learn)
Run:
    python src/ensemble_classifiers.py

The target labels are malignant (0) and benign (1).
This is an educational classification experiment, not a diagnostic tool.
"""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def build_models():
    """Create baseline and ensemble classifiers."""
    # Scaling is included inside pipelines for KNN/SVM base estimators.
    # Tree-based models do not require feature scaling.
    base_estimators = [
        ("decision_tree", DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)),
        ("knn", make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5)
        )),
        ("svm", make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)
        )),
    ]

    models = {
        "Decision Tree (baseline)": DecisionTreeClassifier(
            max_depth=4, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
            n_estimators=100,
            learning_rate=0.5,
            random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            random_state=RANDOM_STATE
        ),
        "Stacking": StackingClassifier(
            estimators=base_estimators,
            final_estimator=LogisticRegression(max_iter=2000),
            stack_method="predict_proba",
            cv=5,
            n_jobs=-1
        ),
    }

    # XGBoost is an optional external package. The script continues if it
    # is unavailable, and prints the exact installation command.
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    except ImportError:
        print("XGBoost not installed; skipping it. Install with: pip install xgboost")

    return models


def main():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")

    print("Dataset:", data.DESCR.splitlines()[0])
    print("Rows and features:", X.shape)
    print("Class counts (0=malignant, 1=benign):")
    print(y.value_counts().sort_index())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    results = []
    fitted_models = build_models()

    for name, model in fitted_models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        # All included models expose predict_proba.
        probabilities = model.predict_proba(X_test)[:, 1]

        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1": f1_score(y_test, predictions, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, probabilities),
        }
        results.append(row)

        print(classification_report(
            y_test, predictions,
            target_names=data.target_names,
            zero_division=0
        ))

        cm = confusion_matrix(y_test, predictions)
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=data.target_names,
            yticklabels=data.target_names
        )
        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted label")
        plt.ylabel("Actual label")
        plt.tight_layout()
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        plt.savefig(OUTPUT_DIR / f"confusion_matrix_{safe_name}.png", dpi=150)
        plt.close()

    results_df = pd.DataFrame(results).sort_values("F1", ascending=False)
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\nMODEL COMPARISON (sorted by F1)")
    print(results_df.round(4).to_string(index=False))

    ax = results_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]].plot(
        kind="bar", figsize=(13, 6), ylim=(0, 1.05), rot=20
    )
    ax.set_title("Ensemble Classifier Performance Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("Classifier")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "performance_comparison.png", dpi=150)
    plt.show()

    # Random Forest feature importance
    rf = fitted_models["Random Forest"]
    importance = pd.Series(
        rf.feature_importances_, index=data.feature_names
    ).sort_values(ascending=False).head(15)

    plt.figure(figsize=(9, 6))
    sns.barplot(x=importance.values, y=importance.index)
    plt.title("Random Forest: Top 15 Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "random_forest_feature_importance.png", dpi=150)
    plt.show()

    print(f"\nResults and charts saved in: {OUTPUT_DIR.resolve()}")
    print("\nInterpretation prompts:")
    print("1. Which classifier has the highest F1 score and ROC-AUC?")
    print("2. Does Random Forest outperform the single Decision Tree?")
    print("3. Compare AdaBoost and Gradient Boosting.")
    print("4. How does Stacking combine different model predictions?")
    print("5. Why should recall be considered important in this dataset?")
    print("6. Do not assume the best model will be the same for every dataset.")


if __name__ == "__main__":
    main()
