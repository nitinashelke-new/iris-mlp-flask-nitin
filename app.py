from flask import Flask, render_template, request
import numpy as np
import pickle
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load model and encoder
model = load_model("dnn.h5")

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        features = [
            float(request.form["sepal_length"]),
            float(request.form["sepal_width"]),
            float(request.form["petal_length"]),
            float(request.form["petal_width"])
        ]

        features = np.array(features).reshape(1, -1)
        pred = model.predict(features)
        class_index = np.argmax(pred)

        prediction = le.inverse_transform([class_index])[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
