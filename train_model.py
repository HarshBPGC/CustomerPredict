"""
Train and evaluate three classifiers on the customer purchase dataset.
  1. Random Forest
  2. Logistic Regression
  3. K-Nearest Neighbours (KNN)

Saves the best model, scaler, and evaluation artefacts to the models/ folder.
"""

import os
import json
import warnings

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────
DATA_PATH = "data/customer_data.csv"
MODEL_DIR = "models"
PLOT_DIR = "plots"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# ── 1. Load data ──────────────────────────────────────────────────────
print("Loading data …")
df = pd.read_csv(DATA_PATH)
print(f"  Rows: {len(df)},  Columns: {df.shape[1]}")

feature_cols = [c for c in df.columns if c != "PurchaseMade"]
X = df[feature_cols]
y = df["PurchaseMade"]

# ── 2. Train / test split & scaling ──────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
print("  Scaler saved  →  models/scaler.pkl")

# ── 3. Define models ─────────────────────────────────────────────────
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_split=5,
        random_state=42, n_jobs=-1
    ),
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=42
    ),
    "KNN": KNeighborsClassifier(n_neighbors=7),
}

# ── 4. Train & evaluate ──────────────────────────────────────────────
results = {}

for name, model in models.items():
    print(f"\n{'='*50}")
    print(f"  Training: {name}")
    print(f"{'='*50}")

    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    y_proba = (
        model.predict_proba(X_test_sc)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

    cv_scores = cross_val_score(model, X_train_sc, y_train, cv=5, scoring="accuracy")

    results[name] = {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4) if auc else None,
        "cv_mean": round(cv_scores.mean(), 4),
        "cv_std": round(cv_scores.std(), 4),
    }

    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    if auc:
        print(f"  ROC AUC   : {auc:.4f}")
    print(f"  CV Acc    : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"\n{classification_report(y_test, y_pred)}")

    # ── Confusion matrix plot ────────────────────────────────────────
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No Purchase", "Purchase"],
                yticklabels=["No Purchase", "Purchase"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix – {name}")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"cm_{name.lower().replace(' ', '_')}.png"), dpi=150)
    plt.close(fig)

# ── 5. ROC curves (all models) ───────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
for name, model in models.items():
    y_proba = (
        model.predict_proba(X_test_sc)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )
    if y_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{name}  (AUC = {auc_val:.3f})")

ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves – Model Comparison")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, "roc_curves.png"), dpi=150)
plt.close(fig)

# ── 6. Feature importance (Random Forest) ────────────────────────────
rf_model = models["Random Forest"]
importances = rf_model.feature_importances_
feat_imp = pd.Series(importances, index=feature_cols).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 5))
feat_imp.plot.barh(ax=ax, color="#4C72B0")
ax.set_title("Feature Importance – Random Forest")
ax.set_xlabel("Importance")
fig.tight_layout()
fig.savefig(os.path.join(PLOT_DIR, "feature_importance.png"), dpi=150)
plt.close(fig)

# ── 7. Save best model & results ─────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["accuracy"])
best_model = models[best_name]
joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))

# Also save all trained models for comparison in the app
for name, model in models.items():
    fname = name.lower().replace(" ", "_") + ".pkl"
    joblib.dump(model, os.path.join(MODEL_DIR, fname))

# Save results JSON
with open(os.path.join(MODEL_DIR, "results.json"), "w") as f:
    json.dump(results, f, indent=2)

# Save feature columns list
with open(os.path.join(MODEL_DIR, "feature_cols.json"), "w") as f:
    json.dump(feature_cols, f)

print(f"\n{'='*50}")
print(f"  🏆  Best model: {best_name}  (Accuracy = {results[best_name]['accuracy']})")
print(f"{'='*50}")
print("  All artefacts saved to  models/  and  plots/")
