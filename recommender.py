import pandas as pd
import numpy as np


def recommend_v1(user_id, model, user_movie_matrix, user_movie_matrix_filled, n=5):
    
  ##  Strict recommender:
  ##  recommends movies rated highly (>=4) by similar users
    

    user_index = user_id - 1

    distances, indices = model.kneighbors(
        user_movie_matrix_filled.iloc[user_index].values.reshape(1, -1),
        n_neighbors=6
    )

    similar_users = indices.flatten()[1:]
    user_ratings = user_movie_matrix.iloc[user_index]

    recommendations = []

    for sim_user in similar_users:
        sim_ratings = user_movie_matrix.iloc[sim_user]

        for movie in sim_ratings.index:
            if pd.isna(user_ratings[movie]) and sim_ratings[movie] >= 4:
                ## checks if movie is already watched
                recommendations.append(movie)

    return list(set(recommendations))[:n]


def recommend_v2(user_id, model, user_movie_matrix, user_movie_matrix_filled, n=5):
    
   ## Averaged recommender:
   ## aggregates ratings from similar users and ranks movies
    

    user_index = user_id - 1

    distances, indices = model.kneighbors(
        user_movie_matrix_filled.iloc[user_index].values.reshape(1, -1),
        n_neighbors=6
    )

    similar_users = indices.flatten()[1:]
    user_ratings = user_movie_matrix.iloc[user_index]

    movie_scores = {}

    for sim_user in similar_users:
        sim_ratings = user_movie_matrix.iloc[sim_user]

        for movie in sim_ratings.index:
            if pd.isna(user_ratings[movie]) and not pd.isna(sim_ratings[movie]):
                movie_scores.setdefault(movie, []).append(sim_ratings[movie])

    avg_scores = {
        movie: np.mean(ratings)
        for movie, ratings in movie_scores.items()
    }

    ranked = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)

    return [movie for movie, _ in ranked[:n]]
