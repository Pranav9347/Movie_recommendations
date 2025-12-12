import os
import sys
import math

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

# ----------------------------------------------------
# 0. Force PySpark to use this Python (your venv)
# ----------------------------------------------------
current_python = sys.executable
os.environ["PYSPARK_PYTHON"] = current_python
os.environ["PYSPARK_DRIVER_PYTHON"] = current_python

# ----------------------------------------------------
# 1. Spark session
# ----------------------------------------------------
spark = SparkSession.builder \
    .appName("ALS_MovieLens_Eval") \
    .master("local[*]") \
    .config("spark.driver.memory", "2g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# ----------------------------------------------------
# 2. Load ratings as Spark DataFrame
# ----------------------------------------------------
ratings_df = spark.read.csv(
    "../data/ratings.csv",
    header=True,
    inferSchema=True
)

print("Number of ratings:", ratings_df.count())

# ----------------------------------------------------
# 3. Train / test split
# ----------------------------------------------------
train_df, test_df = ratings_df.randomSplit([0.8, 0.2], seed=42)

print("Train count:", train_df.count())
print("Test  count:", test_df.count())

# ----------------------------------------------------
# 4. Train ALS model on train_df
# ----------------------------------------------------
als = ALS(
    maxIter=5,
    regParam=0.1,
    rank=20,
    userCol="userId",
    itemCol="movieId",
    ratingCol="rating",
    coldStartStrategy="drop"
)

model = als.fit(train_df)

# ----------------------------------------------------
# 5. RMSE / MAE rating prediction evaluation
# ----------------------------------------------------
predictions = model.transform(test_df)

evaluator_rmse = RegressionEvaluator(
    metricName="rmse",
    labelCol="rating",
    predictionCol="prediction"
)
rmse = evaluator_rmse.evaluate(predictions)

evaluator_mae = RegressionEvaluator(
    metricName="mae",
    labelCol="rating",
    predictionCol="prediction"
)
mae = evaluator_mae.evaluate(predictions)

print("\n=== Rating Prediction Metrics ===")
print("RMSE:", rmse)
print("MAE :", mae)

# ----------------------------------------------------
# 6. Top-K ranking metrics on a SMALL user subset
# ----------------------------------------------------
K = 10

# users present in both train and test
train_users = train_df.select("userId").distinct()
test_users = test_df.select("userId").distinct()
eval_users = train_users.join(test_users, on="userId", how="inner")

# LIMIT to avoid huge jobs / OOM / worker crash
eval_users = eval_users.limit(500)
print("Users in eval subset:", eval_users.count())

# Generate top-K recommendations
user_recs = model.recommendForUserSubset(eval_users, K)

pred_rdd = user_recs.rdd.map(
    lambda row: (row.userId, [r.movieId for r in row.recommendations])
)

actual_df = test_df.join(eval_users, on="userId", how="inner") \
    .groupBy("userId") \
    .agg(F.collect_list("movieId").alias("actual_items"))

actual_rdd = actual_df.rdd.map(
    lambda row: (row.userId, row.actual_items)
)

pairs = pred_rdd.join(actual_rdd) \
    .map(lambda x: (x[1][0], x[1][1]))  # (pred_list, actual_list)

# Instead of .collect(), take a bounded number of users
pairs_local = pairs.take(500)
print("Users with preds+actuals in pairs_local:", len(pairs_local))

# ----------------------------------------------------
# 7. Manual ranking metric implementations
# ----------------------------------------------------
def precision_at_k(pairs, k):
    vals = []
    for pred, actual in pairs:
        if not pred:
            continue
        pred_k = pred[:k]
        inter = len(set(pred_k) & set(actual))
        vals.append(inter / float(k))
    return sum(vals) / len(vals) if vals else 0.0

def recall_at_k(pairs, k):
    vals = []
    for pred, actual in pairs:
        if not actual:
            continue
        pred_k = pred[:k]
        inter = len(set(pred_k) & set(actual))
        vals.append(inter / float(len(actual)))
    return sum(vals) / len(vals) if vals else 0.0

def apk(pred, actual, k):
    if not actual:
        return 0.0
    pred_k = pred[:k]
    score = 0.0
    hits = 0
    for i, p in enumerate(pred_k, start=1):
        if p in actual:
            hits += 1
            score += hits / float(i)
    return score / min(len(actual), k) if hits > 0 else 0.0

def map_at_k(pairs, k):
    vals = []
    for pred, actual in pairs:
        vals.append(apk(pred, actual, k))
    return sum(vals) / len(vals) if vals else 0.0

def dcg_at_k(rels, k):
    return sum(
        (2**rel - 1) / math.log2(idx + 2)
        for idx, rel in enumerate(rels[:k])
    )

def ndcg_at_k(pairs, k):
    vals = []
    for pred, actual in pairs:
        if not actual:
            continue
        rel_scores = [1 if p in actual else 0 for p in pred[:k]]
        dcg = dcg_at_k(rel_scores, k)
        ideal_rel = sorted(rel_scores, reverse=True)
        idcg = dcg_at_k(ideal_rel, k)
        vals.append(dcg / idcg if idcg > 0 else 0.0)
    return sum(vals) / len(vals) if vals else 0.0

if pairs_local:
    prec10   = precision_at_k(pairs_local, K)
    recall10 = recall_at_k(pairs_local, K)
    map10    = map_at_k(pairs_local, K)
    ndcg10   = ndcg_at_k(pairs_local, K)

    print("\n=== Top-K Ranking Metrics (manual, subset) ===")
    print("Precision@10:", prec10)
    print("Recall@10   :", recall10)
    print("MAP@10      :", map10)
    print("NDCG@10     :", ndcg10)
else:
    print("\nNo users in pairs_local; skipping ranking metrics.")

# ----------------------------------------------------
# 8. Clean up
# ----------------------------------------------------
spark.stop()
