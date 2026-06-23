from sklearn.metrics.pairwise import cosine_similarity

similarity = cosine_similarity(user_product_matrix)

print(similarity)