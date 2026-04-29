import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression, SGDRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, confusion_matrix, roc_curve, auc
)

# ================= LOAD DATA =================
df = pd.read_csv("StudentsPerformance.csv")

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# ================= PREPROCESSING =================
df = df.dropna()

le = LabelEncoder()
for col in df.select_dtypes(include=['object','string']):
    df[col] = le.fit_transform(df[col])

# Feature Engineering
df["avg_score"] = (df["math score"] + df["reading score"] + df["writing score"]) / 3

# ================= EDA PLOTS =================
sns.pairplot(df[['math score', 'reading score', 'writing score']])
plt.show()

plt.figure()
sns.heatmap(df.corr(), annot=True)
plt.title("Correlation Matrix")
plt.show()

# ================= FEATURES =================
df["final_score"] = df["avg_score"]
X = df.drop("final_score", axis=1)
y = df["final_score"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ================= REGRESSION =================
print("\n========== REGRESSION ==========")

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Residual Plot
residuals = y_test - y_pred
plt.scatter(y_pred, residuals)
plt.axhline(y=0)
plt.title("Residual Plot")
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.show()

# Regression Line Plot
plt.scatter(y_test, y_pred)
plt.plot(y_test, y_test, color='red')
plt.title("Actual vs Predicted")
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.show()

# ================= SGD REGRESSION =================
sgd = SGDRegressor(max_iter=1000)
sgd.fit(X_train, y_train)
sgd_pred = sgd.predict(X_test)

print("SGD MSE:", mean_squared_error(y_test, sgd_pred))

# ================= CLASSIFICATION =================
print("\n========== CLASSIFICATION ==========")

y_class = (y > 40).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_class, test_size=0.2)

clf = LogisticRegression()
clf.fit(X_train, y_train)

y_pred_class = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred_class))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_class)
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.show()

# ROC Curve
y_prob = clf.predict_proba(X_test)[:,1]
fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.plot(fpr, tpr, label="ROC Curve")
plt.plot([0,1], [0,1], linestyle='--')
plt.title("ROC Curve")
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.legend()
plt.show()

# ================= CLUSTERING =================
print("\n========== CLUSTERING ==========")

kmeans = KMeans(n_clusters=3)
clusters = kmeans.fit_predict(X_scaled)

df["Cluster"] = clusters

# Cluster Plot
plt.scatter(X_scaled[:,0], X_scaled[:,1], c=clusters)
plt.title("Cluster Visualization")
plt.show()

# Elbow Method
wcss = []
for i in range(1, 8):
    km = KMeans(n_clusters=i)
    km.fit(X_scaled)
    wcss.append(km.inertia_)

plt.plot(range(1,8), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Clusters")
plt.ylabel("WCSS")
plt.show()

# ================= DISTRIBUTIONS =================
df.hist(figsize=(10,8))
plt.suptitle("Feature Distributions")
plt.show()

# ================= FINAL OUTPUT =================
print("\n========== FINAL INSIGHTS ==========")
print("Regression predicts student scores.")
print("Classification predicts pass/fail.")
print("Clustering groups students into categories.")