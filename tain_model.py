import pandas as pd
import joblib

from sklearn.metrics.pairwise import cosine_similarity

ratings = pd.read_csv("data/ratings.csv")

user_product_matrix = ratings.pivot_table(
    index="user_id",
    columns="product_id",
    values="rating"
).fillna(0)

similarity_matrix = cosine_similarity(
    user_product_matrix
)

joblib.dump(
    similarity_matrix,
    "models/similarity_matrix.pkl"
)

joblib.dump(
    user_product_matrix,
    "models/user_product_matrix.pkl"
)

print("Model Saved Successfully")