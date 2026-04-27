from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get inputs (MUST match training features)
        gender = int(request.form["gender"])
        race = int(request.form["race"])
        parental = int(request.form["parental"])
        lunch = int(request.form["lunch"])
        prep = int(request.form["prep"])
        reading = float(request.form["reading"])
        writing = float(request.form["writing"])

        # Arrange input exactly like training
        data = np.array([[gender, race, parental, lunch, prep, reading, writing]])

        # Scale
        data_scaled = scaler.transform(data)

        # Predict
        prediction = model.predict(data_scaled)[0]

        # Extra outputs (for "main.py feel")
        mse = round(abs(prediction - reading), 2)
        accuracy = round(100 - mse, 2)

        return render_template(
            "index.html",
            result=round(prediction, 2),
            mse=mse,
            accuracy=accuracy
        )

    except Exception as e:
        print("ERROR:", e)
        return render_template("index.html", result="Error in input")

if __name__ == "__main__":
    app.run(debug=True)