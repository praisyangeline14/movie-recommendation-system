# 🎬 Movie Recommendation System

A content-based movie recommendation web app built with **Python, Flask, and Machine Learning**. Enter any movie you liked and get personalized recommendations instantly!

---

##  Live Demo

> Run locally and open `http://127.0.0.1:5000` in your browser



##  Features

-  Smart search with **autocomplete** dropdown
-  Recommendations based on **genre + description similarity**
-  Visual **match percentage** bar for each recommendation
-  Clean dark-themed UI
- Fast results powered by **Cosine Similarity**

---

## How It Works

1. Each movie's **genre and description** are combined into a text feature
2. **TF-IDF Vectorizer** converts text into numerical vectors
3. **Cosine Similarity** measures how similar two movies are
4. Top 6 most similar movies are returned as recommendations

---

##  Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, Flask |
| ML | scikit-learn (TF-IDF, Cosine Similarity) |
| Data | Pandas, NumPy |
| Frontend | HTML, CSS, JavaScript |

---

##  How to Run

**1. Clone the repository**
```bash
git clone https://github.com/praisyangeline14/movie-recommendation-system.git
cd movie-recommendation-system
```

**2. Create virtual environment**
```bash
python3 -m venv venv
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Run the app**
```bash
python app.py
```

**5. Open in browser**
```
http://127.0.0.1:5000
```

---

##  Sample Recommendations

**Input:** Inception
```
 The Matrix       — Sci-Fi Action          — 87% match
 Interstellar     — Sci-Fi Drama            — 81% match
The Dark Knight  — Action Crime Drama      — 74% match
```

---

##  Author

**Angeline Praisy**
B.Voc Software Development & Machine Learning
Auroville Institute of Applied Technology, Pondicherry University
GitHub: https://github.com/praisyangeline14

---

##  License

Open source under the [MIT License](LICENSE).
