import pandas as pd
import random

NUM_USERS = 100
NUM_PRODUCTS = 50

ratings = []

for user in range(1, NUM_USERS + 1):

    rated_products = random.sample(
        range(1, NUM_PRODUCTS + 1),
        random.randint(10, 20)
    )

    for product in rated_products:

        ratings.append(
            [
                user,
                product,
                random.randint(1, 5)
            ]
        )

ratings_df = pd.DataFrame(
    ratings,
    columns=["user_id", "product_id", "rating"]
)

ratings_df.to_csv(
    "data/ratings.csv",
    index=False
)

print("ratings.csv created successfully")