# def recommended_movies(user_id,num_recommendations=5):
#     user_index=user_id-1
#     distances,indices=model.kneighbors(
#         user_movie_matrix_filled.iloc[user_index].values.reshape(1,-1),
#         n_neighbors=num_recommendations+1
#     )
#     similar_users=indices.flatten()[1:]
#     user_ratings=user_movie_matrix.iloc[user_index]
#     recommendations=[]
#     for similar_user in similar_users:
#         sim_user_ratings=user_movie_matrix_filled.iloc[similar_user]
#         for movie in sim_user_ratings.index:
#             if user_ratings[movie]!=user_ratings[movie]:
#             ## very important note here
#             ## this checks if the user has already watched the movie or not
#             ## it is because nan!=nan is true in python whereas 3!=3 is false
#             ## so nan says the user has not watvhed the movie and then only we consider that movie for recommendation
      
#                 if sim_user_ratings[movie]>=2:
#                     recommendations.append(movie)
                    
#     return list(set(recommendations))[:num_recommendations]

# print(recommended_movies(user_id=15))