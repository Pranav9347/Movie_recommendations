from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

spark = SparkSession.builder \
    .appName("ALS_Eval") \
    .master("local[*]") \
    .getOrCreate()

ratings_df = spark.read.csv(
    "../data/ratings.csv",
    header=True,
    inferSchema=True
)

train_df, test_df = ratings_df.randomSplit([0.8, 0.2], seed=42)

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

predictions = model.transform(test_df)  # has columns: userId, movieId, rating, prediction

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

print("RMSE:", rmse)
print("MAE:", mae)
