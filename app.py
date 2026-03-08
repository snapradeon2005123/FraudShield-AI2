from flask import Flask, render_template, request, jsonify
from src.predict import predict_transaction

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        raw = request.form["features"]

        features = [float(x.strip()) for x in raw.split(",")]

        if len(features) != 30:

            return render_template(
                "index.html",
                prediction_text="Enter exactly 30 values"
            )

        result = predict_transaction(features)

        return render_template(
            "index.html",
            prediction_text=result
        )

    except Exception as e:

        return render_template(
            "index.html",
            prediction_text=str(e)
        )


# API endpoint
@app.route("/api/predict", methods=["POST"])
def api_predict():

    data = request.json

    features = data["features"]

    result = predict_transaction(features)

    return jsonify({"prediction": result})


if __name__ == "__main__":

    app.run(debug=True)