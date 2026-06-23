import pandas as pd

ratings = pd.read_csv("data/ratings.csv")

user_product_matrix = ratings.pivot_table(
    index="user_id",
    columns="product_id",
    values="rating"
).fillna(0)

print(user_product_matrix)