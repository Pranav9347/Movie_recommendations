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

# --- Export trained ALSModel for later loading by FastAPI ---
MODEL_DIR = "./server"   # change path as needed (must be accessible by FastAPI)
# remove existing dir if you want overwrite (optional)
import shutil, os
if os.path.exists(MODEL_DIR):
    shutil.rmtree(MODEL_DIR)
model.save(MODEL_DIR)
print(f">>> ALSModel saved to {MODEL_DIR}")

# Stop Spark cleanly
spark.stop()