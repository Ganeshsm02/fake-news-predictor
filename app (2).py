from flask import Flask, render_template, request
import joblib
import requests
import numpy as np
from newsdataapi import NewsDataApiClient

app = Flask(__name__)

# Load your trained model
model = joblib.load("model.joblib")
vectorizer = joblib.load("vectorizer.joblib")  # TF-IDF vectorizer

# Initialize NewsData.io
api = NewsDataApiClient(apikey="pub_072be9984bc542779757f993b83786fa")

# Verification function
def verify_with_newsdata_api(query):
    try:
        response = api.latest_api(q=query)  # searching latest news
        if "results" in response and len(response["results"]) > 0:
            return response["results"]
        return None
    except:
        return None


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        news_text = request.form["news"]

        # ML model prediction
        transformed_text = vectorizer.transform([news_text])
        prediction = model.predict(transformed_text)[0]
        result = "Real News" if prediction == 0 else "Fake News"

        # API verification
        api_results = verify_with_newsdata_api(news_text)

        return render_template("index.html", prediction=result, api_results=api_results, news_text=news_text)

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)

