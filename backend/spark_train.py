import sys
import os
import numpy as np

# ==========================================
# SYSTEM SETUP
# ==========================================
# 1. FIX: Force Spark to use the active Python environment
# This ensures PySpark uses the same Python as your .venv, preventing "Python not found" errors on Windows.
current_python = sys.executable
os.environ['PYSPARK_PYTHON'] = current_python
os.environ['PYSPARK_DRIVER_PYTHON'] = current_python

from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.sql.functions import col

# 2. Initialize Spark
# 'local[*]' tells Spark to use all available CPU cores on your laptop.
spark = SparkSession.builder \
    .appName("MovieLens_Hybrid") \
    .master("local[*]") \
    .config("spark.driver.memory", "2g") \
    .getOrCreate()

# Set logging to ERROR to keep the terminal clean from warning noise
spark.sparkContext.setLogLevel("ERROR") 

print(">>> Spark Initialized. Loading Data...")

# ==========================================
# STEP 1: LOAD DATA
# ==========================================
# Load the raw CSV files. inferSchema=True automatically detects numbers vs strings.
ratings_df = spark.read.csv("../data/ratings.csv", header=True, inferSchema=True)
movies_df = spark.read.csv("../data/movies.csv", header=True, inferSchema=True)

print(">>> Data Loaded. Training ALS Model (This takes about 20-30 seconds)...")

# ==========================================
# STEP 2: TRAIN MODEL
# ==========================================
# We use Alternating Least Squares (ALS) to learn the latent factors.
als = ALS(
    maxIter=5,              # Number of training iterations
    regParam=0.1,           # Regularization parameter to prevent overfitting
    rank=20,                # The number of "features" (dimensions) per movie/user
    userCol="userId", 
    itemCol="movieId", 
    ratingCol="rating",
    coldStartStrategy="drop",
    nonnegative=True        # Ensures factors are positive numbers (easier to interpret)
)
model = als.fit(ratings_df)

# ==========================================
# STEP 2.5: PREPARE DATA WITH POPULARITY FILTER
# ==========================================
# This step fixes the "Popcorn Problem" where obscure movies with 1 rating get recommended.
print(">>> Computing Movie Popularity...")

# 1. Count ratings per movie using Spark (fast)
rating_counts_df = ratings_df.groupBy("movieId").count()

# 2. Filter: Keep only movies with >= 50 ratings.
# This ensures we only recommend movies that have a reliable consensus.
popular_movies_df = rating_counts_df.filter(col("count") >= 50)

# 3. Create a set of "Valid" Movie IDs
valid_movie_ids = set([row.movieId for row in popular_movies_df.collect()])

print(f">>> Filter applied. Only considering {len(valid_movie_ids)} popular movies out of {movies_df.count()}.")

# ==========================================
# STEP 3: EXTRACT TO PYTHON (The Hybrid Trick)
# ==========================================
# We move the learned "Item Factors" from Spark (JVM) to Python (RAM).
# This allows us to serve recommendations instantly without spinning up Spark jobs.
print(">>> Model Trained. Extracting factors to Python...")

item_factors_df = model.itemFactors.toPandas()
movies_pandas = movies_df.toPandas()

# Create Dictionaries for O(1) fast lookup
# Structure: {movieId: [feature_array]}
movie_factor_dict = dict(zip(item_factors_df['id'], item_factors_df['features']))
# Structure: {movieId: "Movie Title"}
movie_title_dict = dict(zip(movies_pandas['movieId'], movies_pandas['title']))

print(">>> Factors loaded into memory. Ready for User Input.")

# ==========================================
# STEP 4: GENERATE RECOMMENDATIONS
# ==========================================

# 1. USER INPUT
# Define the movies the new user likes.
new_user_ratings = {
    # 171751: 5.0,    # Munna Bhai M.B.B.S
    # You can add more movies here, e.g.:
    # 73881: 5.0,   # 3 Idiots
    260: 5.0,      # Star Wars IV
    45517: 5.0,  # Cars
    87876: 5.0,  # Cars 2
    109846: 5.0, # Mr. Peabody and Sherman
    720: 5.0 # Wallace and Gromit
}

# 2. CALCULATE USER VECTOR
# We calculate the "Center of Gravity" of the user's taste.
user_vector = np.zeros(20)
total_weight = 0.0

for movie_id, rating in new_user_ratings.items():
    if movie_id in movie_factor_dict:
        # Get the movie's mathematical position
        movie_vec = np.array(movie_factor_dict[movie_id])
        
        # Add it to the user vector, weighted by how much they liked it
        user_vector += movie_vec * rating
        total_weight += rating

# Normalize the vector so it represents an average direction
if total_weight > 0:
    user_vector /= total_weight 

print(f">>> User Vector Calculated: {user_vector[:4]}... (truncated)")

# 3. SCORE ALL MOVIES
scores = []

for movie_id, movie_vec in movie_factor_dict.items():
    # SKIP 1: Don't recommend movies the user already rated
    if movie_id in new_user_ratings:
        continue
    
    # SKIP 2: Don't recommend obscure movies (The Popularity Filter)
    if movie_id not in valid_movie_ids:
        continue
    
    # CALCULATE SIMILARITY
    # Dot Product measures how close the movie is to the User Vector
    sim_score = np.dot(user_vector, np.array(movie_vec))
    scores.append((movie_id, sim_score))

# 4. SORT AND DISPLAY
# Sort by score (Highest first)
scores.sort(key=lambda x: x[1], reverse=True)

print("\n=== TOP 10 RECOMMENDATIONS (Popularity Filtered) ===")
for movie_id, score in scores[:10]:
    title = movie_title_dict.get(movie_id, "Unknown Title")
    print(f"{title:<50} | Score: {score:.4f}")

# Stop Spark cleanly
spark.stop()