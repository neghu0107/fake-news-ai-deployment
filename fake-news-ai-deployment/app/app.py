from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Load model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/")
def home():
    return "Fake News API Running 🚀"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["text"]
    vector = vectorizer.transform([data])
    prediction = model.predict(vector)[0]

    return jsonify({"prediction": int(prediction)})

if __name__ == "__main__":
    print("🚀 Server starting...")
    app.run(host="0.0.0.0", port=5000)