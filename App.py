from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load model
model, vectorizer = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form["text"]

    text_vector = vectorizer.transform([text])
    prediction = model.predict(text_vector)

    return render_template("index.html", result=prediction[0])

if __name__ == "__main__":
    app.run(debug=True)