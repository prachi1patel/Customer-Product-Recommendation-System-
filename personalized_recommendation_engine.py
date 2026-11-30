import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import zipfile
import requests
import os

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from scipy.sparse import csr_matrix

import warnings
warnings.filterwarnings("ignore")

print("Recommendation Engine Initialized!")

import os
import requests
import zipfile

# Download MovieLens dataset
url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

response = requests.get(url)
response.raise_for_status()

# Save dataset in your project folder
with open("ml-100k.zip", "wb") as file:
    file.write(response.content)

# Extract dataset
with zipfile.ZipFile("ml-100k.zip", "r") as zip_ref:
    zip_ref.extractall(".")

print("Dataset downloaded and extracted successfully!")

# Check that the files exist
print(os.path.exists("ml-100k/u.data"))
print(os.path.exists("ml-100k/u.item"))


ratings = pd.read_csv(
    "ml-100k/u.data",
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"]
)

movies = pd.read_csv(
    "ml-100k/u.item",
    sep="|",
    encoding="latin-1",
    header=None,
    usecols=[0, 1, *range(5, 24)],
    names=[
        "movie_id",
        "title",
        "unknown",
        "Action",
        "Adventure",
        "Animation",
        "Children",
        "Comedy",
        "Crime",
        "Documentary",
        "Drama",
        "Fantasy",
        "Film-Noir",
        "Horror",
        "Musical",
        "Mystery",
        "Romance",
        "Sci-Fi",
        "Thriller",
        "War",
        "Western"
    ]
)

print("Ratings Dataset:")
print(ratings.head())

print("\nMovies Dataset:")
print(movies.head())

print("\nDataset Shape:", ratings.shape)

print("Total Ratings:", len(ratings))
print("Unique Users:", ratings["user_id"].nunique())
print("Unique Movies:", ratings["movie_id"].nunique())

print("\nAverage Movie Rating:")
print(round(ratings["rating"].mean(), 2))

plt.figure(figsize=(9, 5))

sns.countplot(data=ratings, x="rating")

plt.title("Distribution of Movie Ratings")
plt.xlabel("Rating")
plt.ylabel("Number of Ratings")

plt.show()

# Create a user-movie matrix

user_movie_matrix = ratings.pivot_table(
    index="user_id",
    columns="movie_id",
    values="rating"
)

# Fill missing ratings with 0 for similarity calculations

user_movie_matrix_filled = user_movie_matrix.fillna(0)

# Calculate user similarity

user_similarity = cosine_similarity(
    user_movie_matrix_filled
)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_movie_matrix.index,
    columns=user_movie_matrix.index
)

print("Collaborative Filtering Model Created!")

genre_columns = movies.columns[2:]

movies["genres"] = movies[genre_columns].apply(
    lambda row: " ".join(
        genre_columns[row.values == 1]
    ),
    axis=1
)

tfidf = TfidfVectorizer()

genre_matrix = tfidf.fit_transform(
    movies["genres"]
)

content_similarity = cosine_similarity(
    genre_matrix
)

content_similarity_df = pd.DataFrame(
    content_similarity,
    index=movies["movie_id"],
    columns=movies["movie_id"]
)

print("Content-Based Model Created!")

def collaborative_recommendations(user_id, top_n=10):

    if user_id not in user_movie_matrix.index:
        raise ValueError("User ID not found.")

    # Find similar users
    similar_users = user_similarity_df[user_id].drop(user_id)

    similar_users = similar_users.sort_values(
        ascending=False
    ).head(20)

    # Movies the user has already rated
    watched_movies = set(
        ratings.loc[
            ratings["user_id"] == user_id,
            "movie_id"
        ]
    )

    recommendations = {}

    # Aggregate ratings from similar users
    for similar_user, similarity in similar_users.items():

        user_ratings = user_movie_matrix.loc[similar_user]

        for movie_id, rating in user_ratings.dropna().items():

            if movie_id not in watched_movies:

                if movie_id not in recommendations:
                    recommendations[movie_id] = [0, 0]

                recommendations[movie_id][0] += similarity * rating
                recommendations[movie_id][1] += similarity

    scores = {}

    for movie_id, values in recommendations.items():

        if values[1] > 0:
            scores[movie_id] = values[0] / values[1]

    results = pd.DataFrame(
        scores.items(),
        columns=["movie_id", "predicted_rating"]
    )

    results = results.sort_values(
        "predicted_rating",
        ascending=False
    )

    return results.merge(
        movies[["movie_id", "title"]],
        on="movie_id"
    ).head(top_n)


def content_recommendations(movie_title, top_n=10):

    matching_movies = movies[
        movies["title"].str.contains(
            movie_title,
            case=False,
            regex=False
        )
    ]

    if matching_movies.empty:
        raise ValueError("Movie not found.")

    movie_id = matching_movies.iloc[0]["movie_id"]

    similarity_scores = content_similarity_df[movie_id]

    similar_movies = similarity_scores.sort_values(
        ascending=False
    ).iloc[1:top_n + 1]

    results = pd.DataFrame({
        "movie_id": similar_movies.index,
        "similarity_score": similar_movies.values
    })

    return results.merge(
        movies[["movie_id", "title", "genres"]],
        on="movie_id"
    )

def hybrid_recommendations(user_id, top_n=10):

    if user_id not in user_movie_matrix.index:
        raise ValueError("User ID not found.")

    # Collaborative recommendations
    collaborative = collaborative_recommendations(
        user_id,
        top_n=100
    )

    # User's previously rated movies
    watched = ratings[
        ratings["user_id"] == user_id
    ]

    if watched.empty:
        raise ValueError("User has no rating history.")

    # Calculate user's genre preferences
    user_genres = watched.merge(
        movies[["movie_id", "genres"]],
        on="movie_id"
    )

    genre_preferences = {}

    for _, row in user_genres.iterrows():

        for genre in row["genres"].split():

            genre_preferences[genre] = (
                genre_preferences.get(genre, 0)
                + row["rating"]
            )

    # Score candidate movies by genre preference
    results = collaborative.copy()

    def genre_score(movie_id):

        movie_genres = movies.loc[
            movies["movie_id"] == movie_id,
            "genres"
        ].iloc[0].split()

        if not movie_genres:
            return 0

        return np.mean([
            genre_preferences.get(genre, 0)
            for genre in movie_genres
        ])

    results["genre_score"] = results["movie_id"].apply(
        genre_score
    )

    # Normalize both scores
    results["collaborative_score"] = (
        results["predicted_rating"] / 5
    )

    max_genre = results["genre_score"].max()

    if max_genre > 0:
        results["content_score"] = (
            results["genre_score"] / max_genre
        )
    else:
        results["content_score"] = 0

    # Weighted hybrid score
    results["hybrid_score"] = (
        0.7 * results["collaborative_score"]
        + 0.3 * results["content_score"]
    )

    return results.sort_values(
        "hybrid_score",
        ascending=False
    ).head(top_n)[
        ["title", "predicted_rating", "hybrid_score"]
    ]

# Select a user
user_id = 1

print(f"Personalized Recommendations for User {user_id}")

recommendations = hybrid_recommendations(
    user_id,
    top_n=10
)

print(recommendations)

movie_name = input("Enter a movie title: ")

recommendations = content_recommendations(
    movie_name,
    top_n=10
)

print("\nMovies Similar To Your Selection:\n")

print(recommendations)

recommendations = hybrid_recommendations(
    user_id=1,
    top_n=10
)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=recommendations,
    x="hybrid_score",
    y="title"
)

plt.title("Top 10 Personalized Movie Recommendations")
plt.xlabel("Hybrid Recommendation Score")
plt.ylabel("Movie")

plt.tight_layout()
plt.show()

train_data, test_data = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)

train_matrix = train_data.pivot_table(
    index="user_id",
    columns="movie_id",
    values="rating"
).fillna(0)

test_matrix = train_data.pivot_table(
    index="user_id",
    columns="movie_id",
    values="rating"
)

predicted_matrix = train_matrix.to_numpy()

similarity = cosine_similarity(predicted_matrix)

user_means = train_matrix.mean(axis=1).to_numpy()

similarity_df = pd.DataFrame(
    similarity,
    index=train_matrix.index,
    columns=train_matrix.index
)

def predict_rating(user_id, movie_id):

    if user_id not in train_matrix.index:
        return np.nan

    if movie_id not in train_matrix.columns:
        return np.nan

    similar_users = similarity_df[user_id].drop(user_id)

    rated_users = train_matrix[
        movie_id
    ].dropna()

    rated_users = rated_users[
        rated_users.index.isin(similar_users.index)
    ]

    if rated_users.empty:
        return user_means[
            list(train_matrix.index).index(user_id)
        ]

    weights = similar_users.loc[
        rated_users.index
    ]

    denominator = np.abs(weights).sum()

    if denominator == 0:
        return np.nan

    prediction = np.dot(
        weights,
        rated_users
    ) / denominator

    return np.clip(prediction, 1, 5)


actual = []
predicted = []

for _, row in test_data.iterrows():

    prediction = predict_rating(
        row["user_id"],
        row["movie_id"]
    )

    if not np.isnan(prediction):

        actual.append(row["rating"])
        predicted.append(prediction)

from sklearn.metrics import mean_squared_error, mean_absolute_error

rmse = np.sqrt(
    mean_squared_error(actual, predicted)
)

mae = mean_absolute_error(
    actual,
    predicted
)

print("Model Evaluation")
print("-------------------------")
print("RMSE:", round(rmse, 4))
print("MAE:", round(mae, 4))
print("Predictions Evaluated:", len(actual))

