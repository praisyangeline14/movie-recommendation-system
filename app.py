# ============================================================
#  Flask Web App — Movie Recommendation System
#  Author: Angeline Praisy
# ============================================================

from flask import Flask, render_template, request, jsonify
from recommender import get_recommendations, get_all_titles

app = Flask(__name__)


@app.route("/")
def home():
    titles = get_all_titles()
    return render_template("index.html", titles=titles)


@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json()
    movie = data.get("movie", "").strip()

    if not movie:
        return jsonify({"error": "Please enter a movie title."})

    recommendations, error = get_recommendations(movie)

    if error:
        return jsonify({"error": error})

    return jsonify({"recommendations": recommendations, "searched": movie})


if __name__ == "__main__":
    print("🎬 Movie Recommendation System running at http://127.0.0.1:5000")
    app.run(debug=True)
