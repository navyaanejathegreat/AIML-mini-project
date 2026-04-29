import pickle
import numpy as np

# Load files
print("Loading model...")
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))
print("Model loaded successfully.\n")

# Show encodings
print("=== ENCODING OPTIONS ===")
encoding_maps = {}

for col, encoder in encoders.items():
    classes = list(encoder.classes_)
    print(f"\n{col}:")
    
    mapping = {}
    for i, val in enumerate(classes):
        print(f"{i} = {val}")
        mapping[i] = val
    
    encoding_maps[col] = mapping

# Input function
def get_input(column_name):
    max_val = len(encoding_maps[column_name]) - 1
    while True:
        try:
            value = int(input(f"\nEnter {column_name} (0-{max_val}): "))
            if 0 <= value <= max_val:
                return value
            else:
                print("Invalid number.")
        except:
            print("Enter a valid integer.")

print("\n=== ENTER DATA ===")

# Inputs
gender = get_input("gender")
race = get_input("race/ethnicity")
parent_edu = get_input("parental level of education")
lunch = get_input("lunch")
test_prep = get_input("test preparation course")

reading = float(input("\nEnter reading score (0-100): "))
writing = float(input("Enter writing score (0-100): "))

# Show raw input
print("\nRaw Input:", gender, race, parent_edu, lunch, test_prep, reading, writing)

# Prepare data
new_data = np.array([[gender, race, parent_edu, lunch, test_prep, reading, writing]])
print("Shape of input:", new_data.shape)

# Scale
new_data_scaled = scaler.transform(new_data)
print("Scaled data:", new_data_scaled)

# Predict
prediction = model.predict(new_data_scaled)

# OUTPUT
print("\n=== FINAL OUTPUT ===")
print("Predicted Math Score:", float(prediction[0]))

# Decode input
print("\n=== DECODED INPUT ===")
print("Gender:", encoding_maps["gender"][gender])
print("Race:", encoding_maps["race/ethnicity"][race])
print("Parental Education:", encoding_maps["parental level of education"][parent_edu])
print("Lunch:", encoding_maps["lunch"][lunch])
print("Test Prep:", encoding_maps["test preparation course"][test_prep])
print("Reading:", reading)
print("Writing:", writing)
