def recommend_products(user_id):
    
    user_ratings = user_product_matrix.loc[user_id]
    
    unseen_products = user_ratings[
        user_ratings == 0
    ].index

    recommendations = list(unseen_products)

    return recommendations