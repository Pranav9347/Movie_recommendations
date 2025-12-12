# backend/app.py
import os
import json
import random
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# PySpark imports
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, split, explode, array_contains, count as spark_count

# ALS model import (if available)
from pyspark.ml.recommendation import ALSModel
import numpy as np

DATA_DIR = os.getenv("DATA_DIR", "./data")  # default relative path you provided
ALS_MODEL_PATH = "./backend/Models"

app = FastAPI(title="MovieLens Recommender API")

# Allow CORS for frontend at localhost:5173. Update as needed.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global holders
spark = None
movies_df = None
ratings_df = None
popular_movies_df = None
genre_to_movies = {}  # dict: genre -> list of dict(movieId, title, genres, count)
all_genres = []
als_model = None
item_factors_local = None  # dict movieId -> numpy array


class RecommendRequest(BaseModel):
    liked: List[int]
    k: int = 10
    genre: Optional[str] = None


@app.on_event("startup")
def startup_event():
    global spark, movies_df, ratings_df, popular_movies_df, genre_to_movies, all_genres, als_model, item_factors_local, popular_movie_ids, genre_to_movie_ids

    # create spark session
    spark = SparkSession.builder \
        .appName("MovieLensFastAPI") \
        .master("local[*]") \
        .getOrCreate()

    # read CSVs (paths per your instruction)
    ratings_path = os.path.join(DATA_DIR, "ratings.csv")
    movies_path = os.path.join(DATA_DIR, "movies.csv")

    # read with header & inferred schema
    ratings_df = spark.read.csv(ratings_path, header=True, inferSchema=True)
    movies_df = spark.read.csv(movies_path, header=True, inferSchema=True)

    # compute rating counts per movie
    rating_counts_df = ratings_df.groupBy("movieId").count()

    # popular movies with >= 50 ratings
    popular_movies_df = rating_counts_df.filter(col("count") >= 50)

    # After popular_movies_df is computed
    popular_movie_ids = set(
        int(row["movieId"])
        for row in popular_movies_df.select("movieId").collect()
    )
    print(">>> Popular movie id count:", len(popular_movie_ids))

    # join with movies to get titles + genres
    popular_joined = popular_movies_df.join(movies_df, on="movieId", how="inner")

    # Create a genre array column by splitting 'genres' on '|'
    popular_joined = popular_joined.withColumn("genreArray", split(col("genres"), "\\|"))

    # collect unique genres
    genres_df = movies_df.withColumn("genreArray", split(col("genres"), "\\|")).select(explode(col("genreArray")).alias("genre"))
    all_genres = sorted([row["genre"] for row in genres_df.distinct().collect() if row["genre"] and row["genre"] != "(no genres listed)"])

    # Build genre -> list of popular movies (collect to Python dict for fast serving)
    genre_to_movies = {}
    genre_to_movie_ids = {}
    for genre in all_genres:
        # filter popular_joined where genreArray contains genre
        filtered = popular_joined.where(array_contains(col("genreArray"), genre)).select("movieId", "title", "genres", "count")
        # collect as python list of dicts
        movies_list = [
            {"movieId": int(row["movieId"]), "title": row["title"], "genres": row["genres"], "rating_count": int(row["count"])}
            for row in filtered.collect()
        ]
        # Shuffle to avoid serving the exact same top items every time; we'll sample later
        random.shuffle(movies_list)
        genre_to_movies[genre] = movies_list
        genre_to_movie_ids[genre] = {m["movieId"] for m in movies_list}

        # print(all_genres)

    # Try to load ALS model (optional). If not present, continue but recommend endpoint will fail until model available.
    if ALS_MODEL_PATH:
        try:
            als_model = ALSModel.load(ALS_MODEL_PATH)
            # Extract item factors into a local dictionary for fast scoring:
            # itemFactors schema: id (movieId), features (array<double>)
            item_factors_df = als_model.itemFactors
            item_factors = item_factors_df.collect()
            item_factors_local = {int(r['id']): np.array(r['features'], dtype=float) for r in item_factors}
            print("ALS model loaded successfully with", len(item_factors_local), "item vectors.")
        except Exception as e:
            print("Warning: could not load ALS model from", ALS_MODEL_PATH, " —", str(e))
            als_model = None
            item_factors_local = None
    else:
        print("ALS_MODEL_PATH not set. /recommend endpoint will be unavailable until you set ALS_MODEL_PATH and restart.")


@app.get("/genres")
def get_genres():
    """
    Return list of available genres
    """
    return {"genres": all_genres}


@app.get("/popular")
def get_popular_movies(genre: str = Query(..., description="Genre to filter on"),
                       n: int = Query(10, description="How many movies to return (default 10)")):
    """
    Return up to n random popular movies for the given genre.
    Popularity filter: movies with >= 50 ratings (already applied).
    """
    if genre not in genre_to_movies:
        raise HTTPException(status_code=404, detail=f"Genre '{genre}' not found.")
    movies_list = genre_to_movies[genre]
    # sample min(n, len(list)) items randomly
    n_pick = min(n, len(movies_list))
    # use random.sample on a copy to avoid modifying cached list
    picked = random.sample(movies_list, n_pick) if n_pick > 0 else []
    return {"movies": picked}


@app.post("/recommend")
def recommend(req: RecommendRequest):
    """
    Accepts a JSON payload with 'liked': [movieId, ...] and returns top-k recommended movieIds and optional scores.
    Uses the ALS model item factors if available. For a new user, compute the average item vector of liked movies,
    score all items by dot-product, and return top-k highest scoring items (excluding liked ones).
    """
    if not item_factors_local:
        raise HTTPException(status_code=503, detail="Recommendation model not available. Set ALS_MODEL_PATH to a trained model and restart the server.")

    liked_ids = [int(x) for x in req.liked]
    k = int(req.k) if req.k else 10
    genre = req.genre
    # collect item vectors for liked movies
    # print(">>> /recommend liked_ids:", liked_ids)
    liked_vectors = []
    for mid in liked_ids:
        v = item_factors_local.get(mid)
        if v is not None:
            liked_vectors.append(v)
    if not liked_vectors:
        raise HTTPException(status_code=400, detail="None of the provided liked movieIds exist in the model's item vectors. Check IDs or re-train model including those items.")

    # compute average user vector
    user_vec = np.mean(liked_vectors, axis=0)
    print(">>> user_vec first 5 dims:", user_vec[:5])

    allowed_ids = popular_movie_ids & genre_to_movie_ids[genre]

    # compute scores for all items
    scores = []
    for mid, vec in item_factors_local.items():
        if mid in liked_ids:
            continue
        # popularity filter: keep only movies with >= 50 ratings
        if mid not in allowed_ids:
            continue
        score = float(np.dot(user_vec, vec))
        scores.append((mid, score))


    # top-k by score
    scores.sort(key=lambda x: -x[1])
    topk = scores[:k]

    # attach movie titles from movies_df using a broadcast-like lookup (collect small set)
    topk_ids = [mid for mid, _ in topk]
    # create a small lookup from movies_df
    movies_lookup = {int(r['movieId']): r['title'] for r in movies_df.filter(col("movieId").isin(topk_ids)).select("movieId", "title").collect()}
    recommendations = []
    for mid, sc in topk:
        recommendations.append({
            "movieId": int(mid),
            "score": float(sc),
            "title": movies_lookup.get(int(mid), None)
        })

    return {"recommendations": recommendations}


# Simple health endpoint
@app.get("/health")
def health():
    return {"status": "ok"}
