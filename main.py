import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_curve, auc
import matplotlib.pyplot as plt

df = pd.read_csv("processed_dataset.csv")

y = df["Transported"].astype(int)

X = df.drop(columns=["Transported"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

rf = RandomForestClassifier( #Random Forest с OOB
    n_estimators=100,
    oob_score=True,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]

print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))
print("OOB Accuracy:", rf.oob_score_)
print("OOB Error:", 1 - rf.oob_score_)

ada = AdaBoostClassifier( #Ada Boost
    n_estimators=100,
    random_state=42
)

ada.fit(X_train, y_train)

ada_pred = ada.predict(X_test)
ada_proba = ada.predict_proba(X_test)[:, 1]

print("AdaBoost Accuracy:", accuracy_score(y_test, ada_pred))

gb = GradientBoostingClassifier( #Gradient Boosting
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)

gb.fit(X_train, y_train)

gb_pred = gb.predict(X_test)
gb_proba = gb.predict_proba(X_test)[:, 1]

print("Gradient Boosting Accuracy:", accuracy_score(y_test, gb_pred))

plt.figure()

# Random Forest
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {auc(fpr_rf, tpr_rf):.3f})")

# AdaBoost
fpr_ada, tpr_ada, _ = roc_curve(y_test, ada_proba)
plt.plot(fpr_ada, tpr_ada, label=f"AdaBoost (AUC = {auc(fpr_ada, tpr_ada):.3f})")

# Gradient Boosting
fpr_gb, tpr_gb, _ = roc_curve(y_test, gb_proba)
plt.plot(fpr_gb, tpr_gb, label=f"Gradient Boosting (AUC = {auc(fpr_gb, tpr_gb):.3f})")

plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend()
plt.show()