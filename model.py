import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
import pickle

# Load data
df = pd.read_csv("StudentsPerformance.csv")

# Remove missing values
df = df.dropna()

# ✅ CREATE final_score FIRST (IMPORTANT)
df["final_score"] = (
    df["math score"] +
    df["reading score"] +
    df["writing score"]
) / 3

# ✅ Encode categorical columns (FIX WARNING HERE)
le = LabelEncoder()
for col in df.select_dtypes(include=["object"]):   # <-- FIXED
    df[col] = le.fit_transform(df[col])

# Features and target
X = df.drop("final_score", axis=1)
y = df["final_score"]

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = LinearRegression()
model.fit(X_scaled, y)

# Save
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("Model trained and saved successfully.")