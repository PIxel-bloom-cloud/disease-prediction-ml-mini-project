import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# -----------------------------
# STEP 1: LOAD DATASET
# -----------------------------
data = pd.read_csv("disease.csv")

# -----------------------------
# STEP 2: ENCODE DATA
# -----------------------------
le = LabelEncoder()
for col in data.columns:
    data[col] = le.fit_transform(data[col])

# -----------------------------
# STEP 3: SPLIT DATA
# -----------------------------
X = data.drop("Disease", axis=1)
y = data["Disease"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# STEP 4: TRAIN MODELS
# -----------------------------
dt = DecisionTreeClassifier()
nb = GaussianNB()

dt.fit(X_train, y_train)
nb.fit(X_train, y_train)

# -----------------------------
# STEP 5: PREDICTIONS
# -----------------------------
dt_pred = dt.predict(X_test)
nb_pred = nb.predict(X_test)

# -----------------------------
# STEP 6: ACCURACY
# -----------------------------
dt_acc = accuracy_score(y_test, dt_pred)
nb_acc = accuracy_score(y_test, nb_pred)

print("Decision Tree Accuracy:", dt_acc)
print("Naive Bayes Accuracy:", nb_acc)

# -----------------------------
# STEP 7: ACCURACY GRAPH
# -----------------------------
models = ['Decision Tree', 'Naive Bayes']
accuracy = [dt_acc, nb_acc]

plt.figure()
plt.bar(models, accuracy)
plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.show()

# -----------------------------
# STEP 8: FEATURE IMPORTANCE (Decision Tree)
# -----------------------------
importance = dt.feature_importances_
features = X.columns

plt.figure()
plt.barh(features, importance)
plt.title("Feature Importance (Symptoms)")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()