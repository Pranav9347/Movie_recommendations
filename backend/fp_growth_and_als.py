import sys
import os
import numpy as np
import pyspark.sql.functions as F
from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.ml.fpm import FPGrowth
from pyspark.sql.types import ArrayType, IntegerType

# ==========================================
# SETUP
# ==========================================
# 1. Windows Fix: Force Spark to use the active Python environment
current_python = sys.executable
os.environ['PYSPARK_PYTHON'] = current_python
os.environ['PYSPARK_DRIVER_PYTHON'] = current_python

# 2. Initialize Spark with Memory & Stack optimizations
spark = SparkSession.builder \
    .appName("MovieLens_Hybrid_Optimized") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .config("spark.executor.memory", "4g") \
    .config("spark.driver.extraJavaOptions", "-Xss512m") \
    .config("spark.executor.extraJavaOptions", "-Xss512m") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

print(">>> Loading Data...")
# Adjust paths if your data is in a different folder
ratings_df = spark.read.csv("../data/ratings.csv", header=True, inferSchema=True)
movies_df = spark.read.csv("../data/movies.csv", header=True, inferSchema=True)

# Cache movies for faster title lookup
movies_pandas = movies_df.toPandas()
movie_title_dict = dict(zip(movies_pandas['movieId'], movies_pandas['title']))

# ==========================================
# PART 1: OPTIMIZED FP-GROWTH (The Fix)
# ==========================================
print(">>> Optimizing Data for Association Rules...")

# 1. FILTER: Only look for patterns among movies with > 50 ratings
# This prevents the "Combinatorial Explosion" that was hanging your computer.
movie_counts = ratings_df.groupBy("movieId").count()
popular_subset = movie_counts.filter(F.col("count") >= 50)

# Join to keep only ratings for these popular movies
filtered_ratings = ratings_df.join(popular_subset, "movieId")

print(f">>> FP-Growth Input Reduced. Users: {filtered_ratings.select('userId').distinct().count()}")

# 2. CREATE BASKETS
transactions = filtered_ratings.groupBy("userId") \
    .agg(F.collect_set("movieId").alias("items"))

# 3. TRAIN FP-GROWTH
# minSupport=0.05 means: A pattern must appear in 5% of these baskets to count.
print(">>> Training FP-Growth on Popular Subset...")
fp_growth = FPGrowth(itemsCol="items", minSupport=0.5, minConfidence=0.1)
fp_model = fp_growth.fit(transactions)

print(">>> Mining Association Rules...")
association_rules = fp_model.associationRules
association_rules.cache()

rule_count = association_rules.count()
print(f">>> SUCCESS! Found {rule_count} association rules.")

# ==========================================
# PART 2: TRAIN ALS (Collaborative Filtering)
# ==========================================
# We train ALS on the FULL dataset to ensure we have vectors for all movies
print(">>> Training ALS Model on FULL Dataset...")
als = ALS(
    maxIter=5, 
    regParam=0.1, 
    rank=20, 
    userCol="userId", 
    itemCol="movieId", 
    ratingCol="rating",
    coldStartStrategy="drop",
    nonnegative=True
)
als_model = als.fit(ratings_df)

# Extract Factors to Python
item_factors_df = als_model.itemFactors.toPandas()
movie_factor_dict = dict(zip(item_factors_df['id'], item_factors_df['features']))

# ==========================================
# PART 3: THE HYBRID RECOMMENDER FUNCTION
# ==========================================

def get_hybrid_recs(input_movie_id, top_n=10):
    input_title = movie_title_dict.get(input_movie_id, "Unknown")
    print(f"\n--- Generating Recommendations for: {input_title} ({input_movie_id}) ---")

    # --- STRATEGY A: ASSOCIATION RULES (The "Hard" Links) ---
    print("1. Checking Association Rules (FP-Growth)...")
    
    # Find rules where input_movie is in the Antecedent
    matching_rules = association_rules.filter(
        F.array_contains(F.col("antecedent"), input_movie_id)
    ).sort(F.col("confidence").desc())

    fp_recs = {}
    rows = matching_rules.limit(10).collect()
    
    if rows:
        print(f"   > Found {len(rows)} strong rules!")
        for row in rows:
            rec_id = row['consequent'][0]
            conf = row['confidence']
            fp_recs[rec_id] = conf
            rec_title = movie_title_dict.get(rec_id, "Unknown")
            print(f"     Rule: Users who watched this -> {rec_title} (Conf: {conf:.2f})")
    else:
        print("   > No strong association rules found for this specific movie.")

    # --- STRATEGY B: ALS (The "Soft" Links) ---
    print("2. Calculating ALS Vector Scores...")
    
    if input_movie_id not in movie_factor_dict:
        print("   > Movie not found in ALS model training data.")
        return

    input_vec = np.array(movie_factor_dict[input_movie_id])
    als_candidates = []
    
    # Calculate Dot Product
    for movie_id, movie_vec in movie_factor_dict.items():
        if movie_id == input_movie_id: continue
        score = np.dot(input_vec, np.array(movie_vec))
        als_candidates.append((movie_id, score))

    # --- STRATEGY C: MERGE AND BOOST ---
    final_scores = []
    
    for movie_id, als_score in als_candidates:
        final_score = als_score
        is_boosted = False
        
        # HYBRID BOOST!
        if movie_id in fp_recs:
            confidence = fp_recs[movie_id]
            # Boost logic: Add (Confidence * 2.0) to the score
            boost = confidence * 2.0
            final_score += boost
            is_boosted = True
            
        final_scores.append((movie_id, final_score, is_boosted))

    # Sort and Display
    final_scores.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n--- FINAL HYBRID RANKING (Top {top_n}) ---")
    print(f"{'Movie Title':<50} | {'Score':<8} | {'Source'}")
    print("-" * 75)
    
    for mid, score, boosted in final_scores[:top_n]:
        title = movie_title_dict.get(mid, "Unknown")
        source = "** FP-GROWTH BOOST **" if boosted else "ALS Only"
        print(f"{title:<50} | {score:.4f}   | {source}")

# ==========================================
# PART 4: RUN IT
# ==========================================

# Test with 3 Idiots (73881)
get_hybrid_recs(73881)

# Test with Munna Bhai (171751) - Uncomment to test
# get_hybrid_recs(171751)

spark.stop()