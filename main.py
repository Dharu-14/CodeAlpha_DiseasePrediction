import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

# ============================
# LOAD DATASET
# ============================

df = pd.read_csv("data/data.csv")

print("=" * 60)
print("Original Dataset Shape:", df.shape)

# Remove unnecessary column if present
if "Unnamed: 32" in df.columns:
    df.drop("Unnamed: 32", axis=1, inplace=True)

# Remove ID column
if "id" in df.columns:
    df.drop("id", axis=1, inplace=True)

# Encode target column
encoder = LabelEncoder()
df["diagnosis"] = encoder.fit_transform(df["diagnosis"])

X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================
# TRAIN MODELS
# ============================

lr = LogisticRegression(max_iter=5000)
rf = RandomForestClassifier(random_state=42)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

pred_lr = lr.predict(X_test)
pred_rf = rf.predict(X_test)

acc_lr = accuracy_score(y_test, pred_lr)
acc_rf = accuracy_score(y_test, pred_rf)

print("\n" + "=" * 60)
print("MODEL ACCURACY")
print("=" * 60)
print(f"Logistic Regression : {acc_lr*100:.2f}%")
print(f"Random Forest       : {acc_rf*100:.2f}%")

# Best Model
if acc_rf > acc_lr:
    best_model = rf
    best_pred = pred_rf
    best_name = "Random Forest"
    best_acc = acc_rf
else:
    best_model = lr
    best_pred = pred_lr
    best_name = "Logistic Regression"
    best_acc = acc_lr

print("\nBest Model :", best_name)
print(f"Accuracy   : {best_acc*100:.2f}%")

# ============================
# SAVE MODEL
# ============================

joblib.dump(best_model, "models/disease_prediction.pkl")

# ============================
# CONFUSION MATRIX
# ============================

cm = confusion_matrix(y_test, best_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()

plt.savefig("images/confusion_matrix.png")
plt.close()

# ============================
# ACCURACY GRAPH
# ============================

models = ["Logistic Regression", "Random Forest"]
accuracy = [acc_lr * 100, acc_rf * 100]

plt.figure(figsize=(6,5))
plt.bar(models, accuracy)
plt.ylabel("Accuracy (%)")
plt.title("Model Accuracy Comparison")

for i, v in enumerate(accuracy):
    plt.text(i, v + 0.5, f"{v:.2f}%")

plt.savefig("images/accuracy_comparison.png")
plt.close()

# ============================
# REPORT
# ============================

print("\nClassification Report")
print(classification_report(y_test, best_pred))

print("\nPROJECT COMPLETED SUCCESSFULLY")
print("Graphs Saved:")
print("✔ images/accuracy_comparison.png")
print("✔ images/confusion_matrix.png")
print("\nSaved Model:")
print("✔ models/disease_prediction.pkl")