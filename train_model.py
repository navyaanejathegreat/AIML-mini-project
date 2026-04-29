import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
import pickle

# Load data

df = pd.read_csv("StudentsPerformance.csv")

# Clean data

df = df.dropna()

# Encode categorical columns

le_dict = {}
for col in df.select_dtypes(include=["object","string"]):
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# ---- TARGET: Predict math score ----

y = df["math score"]

# Features (remove math score)

X = df.drop("math score", axis=1)

# Scale

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)

# Train model

model = LinearRegression()
model.fit(X_train, y_train)

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# After training
y_pred = model.predict(X_test)

print("\n=== MODEL PERFORMANCE ===")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Save everything

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(le_dict, open("encoders.pkl", "wb"))

print("Model trained to predict MATH score.")
