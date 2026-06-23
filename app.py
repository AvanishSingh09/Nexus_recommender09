import joblib

similarity_matrix = joblib.load(
    "models/similarity_matrix.pkl"
)

user_product_matrix = joblib.load(
    "models/user_product_matrix.pkl"
)
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity

import plotly.express as px

from streamlit_option_menu import option_menu

st.set_page_config(
    page_title="Product Recommendation System",
    page_icon="🛒",
    layout="wide"
)

products = pd.read_csv("data/products.csv")
ratings = pd.read_csv("data/ratings.csv")

user_product_matrix = ratings.pivot_table(
    index="user_id",
    columns="product_id",
    values="rating"
).fillna(0)

similarity_matrix = cosine_similarity(
    user_product_matrix
)

similarity_df = pd.DataFrame(
    similarity_matrix,
    index=user_product_matrix.index,
    columns=user_product_matrix.index
)

def recommend_products(user_id, top_n=5):

    similar_users = similarity_df[user_id].sort_values(
        ascending=False
    )

    similar_users = similar_users.drop(user_id)

    scores = {}

    rated_products = set(
        ratings[
            ratings.user_id == user_id
        ]["product_id"]
    )

    for sim_user in similar_users.index:

        sim_score = similar_users[sim_user]

        sim_user_ratings = ratings[
            ratings.user_id == sim_user
        ]

        for _, row in sim_user_ratings.iterrows():

            product = row["product_id"]

            if product not in rated_products:

                scores[product] = scores.get(
                    product,
                    0
                ) + sim_score * row["rating"]

    recommendations = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return recommendations[:top_n]

with st.sidebar:

    selected = option_menu(
        menu_title="Navigation",
        options=[
            "Home",
            "Recommendations",
            "Analytics",
            "Dataset"
        ],
        icons=[
            "house",
            "star",
            "bar-chart",
            "database"
        ]
    )

if selected == "Home":

    st.title("🛒 Product Recommendation System")

    st.markdown("""
    Personalized Recommendation Engine using
    Collaborative Filtering and Cosine Similarity.
    """)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Users",
        ratings.user_id.nunique()
    )

    c2.metric(
        "Products",
        products.product_id.nunique()
    )

    c3.metric(
        "Ratings",
        len(ratings)
    )

    st.image(
        "https://images.unsplash.com/photo-1556740749-887f6717d7e4",
        use_container_width=True
    )

elif selected == "Recommendations":

    st.title("⭐ Personalized Recommendations")

    user = st.selectbox(
        "Select User",
        sorted(
            ratings.user_id.unique()
        )
    )

    top_n = st.slider(
        "Number of Recommendations",
        1,
        10,
        5
    )

    if st.button(
        "Generate Recommendations"
    ):

        recommendations = recommend_products(
            user,
            top_n
        )

        for product_id, score in recommendations:

            product = products[
                products.product_id ==
                product_id
            ]

            name = product[
                "product_name"
            ].values[0]

            category = product[
                "category"
            ].values[0]

            st.container(border=True)

            st.markdown(
                f"""
### ⭐ {name}

Category: **{category}**

Recommendation Score:
**{score:.2f}**
"""
            )

elif selected == "Analytics":

    st.title("📊 Analytics Dashboard")

    fig1 = px.histogram(
        ratings,
        x="rating",
        title="Rating Distribution"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    category_count = products[
        "category"
    ].value_counts()

    fig2 = px.pie(
        names=category_count.index,
        values=category_count.values,
        title="Category Distribution"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    top_products = (
        ratings
        .groupby("product_id")
        ["rating"]
        .mean()
        .reset_index()
    )

    top_products = top_products.merge(
        products,
        on="product_id"
    )

    fig3 = px.bar(
        top_products.sort_values(
            "rating",
            ascending=False
        ).head(10),
        x="product_name",
        y="rating",
        title="Top Rated Products"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

elif selected == "Dataset":

    st.title("📁 Dataset")

    st.subheader("Products")

    st.dataframe(products)

    st.subheader("Ratings")

    st.dataframe(ratings)