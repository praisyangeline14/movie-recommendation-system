# ============================================================
#  Movie Recommendation System
#  Content-based filtering using Cosine Similarity
#  Author: Angeline Praisy
# ============================================================

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── SAMPLE DATASET ───────────────────────────────────────────
# In a real project, load from CSV: pd.read_csv("movies.csv")
movies_data = {
    "title": [
        "The Dark Knight", "Inception", "Interstellar", "The Matrix",
        "Avengers: Endgame", "Iron Man", "Spider-Man: No Way Home",
        "The Shawshank Redemption", "Forrest Gump", "The Godfather",
        "Pulp Fiction", "Fight Club", "Goodfellas", "Scarface",
        "Titanic", "The Notebook", "La La Land", "A Beautiful Mind",
        "The Wolf of Wall Street", "Catch Me If You Can",
        "Toy Story", "Finding Nemo", "The Lion King", "Frozen",
        "Shrek", "Inside Out", "Coco", "Moana",
        "Get Out", "Us", "A Quiet Place", "Bird Box",
        "The Conjuring", "It", "Hereditary", "Midsommar",
        "John Wick", "Mad Max: Fury Road", "Mission Impossible",
        "Die Hard", "Speed", "The Terminator", "RoboCop",
        "Parasite", "Oldboy", "Train to Busan", "Spirited Away",
        "Your Name", "Akira", "Princess Mononoke"
    ],
    "genre": [
        "Action Crime Drama", "Action Sci-Fi Thriller", "Sci-Fi Drama Adventure", "Sci-Fi Action",
        "Action Adventure Sci-Fi", "Action Sci-Fi Adventure", "Action Adventure Sci-Fi",
        "Drama", "Drama Romance Comedy", "Crime Drama",
        "Crime Drama Thriller", "Drama Thriller", "Crime Drama", "Crime Drama",
        "Romance Drama", "Romance Drama", "Romance Drama Music", "Drama Biography",
        "Biography Crime Comedy", "Biography Crime Drama",
        "Animation Comedy Adventure", "Animation Comedy Adventure", "Animation Drama Adventure", "Animation Comedy Adventure",
        "Animation Comedy Fantasy", "Animation Comedy Drama", "Animation Drama Adventure", "Animation Comedy Adventure",
        "Horror Thriller", "Horror Thriller", "Horror Sci-Fi Thriller", "Horror Thriller",
        "Horror Thriller", "Horror", "Horror Drama", "Horror Mystery",
        "Action Thriller Crime", "Action Sci-Fi Adventure", "Action Thriller Spy",
        "Action Thriller", "Action Thriller", "Action Sci-Fi Thriller", "Action Sci-Fi",
        "Drama Thriller", "Drama Thriller Mystery", "Action Horror Drama", "Animation Fantasy Adventure",
        "Animation Romance Drama", "Animation Sci-Fi", "Animation Fantasy Adventure"
    ],
    "description": [
        "Batman fights the Joker in Gotham crime thriller superhero",
        "A thief enters dreams to steal secrets mind bending thriller",
        "Astronauts travel through wormhole to save humanity space time",
        "A hacker discovers reality is a simulation artificial intelligence rebellion",
        "Superheroes unite to fight Thanos and save the universe infinity war",
        "Billionaire builds iron suit to fight evil technology superhero",
        "Spider-Man faces multiverse villains magic portals superheroes",
        "Wrongly imprisoned man finds hope and friendship in prison",
        "Simple man with low IQ witnesses historical American events kindness",
        "Mafia family power struggle loyalty betrayal organized crime",
        "Interconnected crime stories Los Angeles hitmen drug dealers",
        "Insomniac forms underground club challenging consumerism identity",
        "Rise and fall of a mob associate in New York crime family",
        "Cuban immigrant builds drug empire in Miami crime power",
        "Epic romance on ill-fated luxury ocean liner disaster love",
        "Small town love story reunion romance heartbreak",
        "Aspiring actress and jazz pianist chase dreams love Los Angeles",
        "Mathematician struggles with schizophrenia genius Nobel Prize",
        "Stockbroker rises to wealth through corruption greed Wall Street",
        "True story of con artist impersonating pilots doctors fraud FBI",
        "Toys come alive when humans leave friendship adventure",
        "Clownfish father searches ocean for missing son adventure",
        "Lion cub runs away returns to reclaim kingdom Africa pride",
        "Princess builds ice castle with magical powers sister love",
        "Ogre goes on adventure with talking donkey fairy tale parody",
        "Girl enters mind of tween to navigate emotions memories",
        "Dead boy guides his family through Land of the Dead music",
        "Polynesian girl sails ocean to save her people demigod",
        "Black man visits white girlfriend family discovers dark secret racism",
        "Family terrorized by doppelgangers on beach vacation",
        "Family survives alien invasion in silence noise kills",
        "Survivors navigate world blindfolded to avoid supernatural creatures",
        "Paranormal investigators face demonic haunting farmhouse",
        "Children terrorized by shapeshifting clown Pennywise sewer",
        "Grieving family discovers terrifying cult secrets occult",
        "American student attends Swedish midsummer festival cult rituals",
        "Retired assassin seeks vengeance for killed puppy underworld",
        "Woman and child escape post-apocalyptic wasteland desert chase",
        "Secret agent prevents global catastrophe impossible missions",
        "Cop battles terrorists in Los Angeles skyscraper Christmas",
        "Passenger and driver try to escape bomber on Los Angeles bus",
        "Soldier sent back to stop machine uprising future war",
        "Police officer gets robotic suit to fight crime corruption",
        "Poor family scheme to infiltrate rich household class warfare",
        "Man seeks revenge after being imprisoned fifteen years mystery",
        "Survivors fight off zombies on train to Busan outbreak",
        "Girl enters spirit world to save her parents magic bathhouse",
        "Two teenagers share dreams body swap supernatural romance",
        "Motorcycle gang battles military in dystopian Neo Tokyo",
        "Princess fights to save forest from industrial destruction spirits"
    ]
}

df = pd.DataFrame(movies_data)

# ── FEATURE ENGINEERING ──────────────────────────────────────
# Combine genre + description for richer similarity matching
df["combined_features"] = df["genre"] + " " + df["description"]

# ── TF-IDF VECTORIZATION ─────────────────────────────────────
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["combined_features"])

# ── COSINE SIMILARITY ────────────────────────────────────────
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Index map: movie title → dataframe index
indices = pd.Series(df.index, index=df["title"].str.lower()).drop_duplicates()


def get_recommendations(movie_title, top_n=6):
    """
    Returns top N movie recommendations for a given title.
    """
    movie_title_lower = movie_title.strip().lower()

    # Find closest match if exact title not found
    if movie_title_lower not in indices:
        matches = [t for t in indices.index if movie_title_lower in t]
        if not matches:
            return None, f"Movie '{movie_title}' not found. Try another title."
        movie_title_lower = matches[0]

    idx = indices[movie_title_lower]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n + 1]  # exclude the movie itself

    recommendations = []
    for i, score in sim_scores:
        recommendations.append({
            "title": df.iloc[i]["title"],
            "genre": df.iloc[i]["genre"],
            "similarity": round(score * 100, 1)
        })

    return recommendations, None


def get_all_titles():
    return sorted(df["title"].tolist())


if __name__ == "__main__":
    # Quick test
    print("Testing recommender...\n")
    recs, error = get_recommendations("Inception")
    if error:
        print(error)
    else:
        print("Because you liked 'Inception', you might also like:\n")
        for r in recs:
            print(f"  🎬 {r['title']} ({r['genre']}) — {r['similarity']}% match")
