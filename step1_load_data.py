import pandas as pd
from sklearn.neighbors import NearestNeighbors

##ratingss data
ratings=pd.read_csv(
    r"data\ml-100k\u.data",
    sep='\t',
    names=['user_id','movie_id','ratings']
)

##movie info
movies=pd.read_csv(
    r'data\ml-100k\u.item',
    sep='|',
    encoding='latin-1',
    header=None
)

movies=movies[[0,1]]
movies.columns=['movie_id','title']

# print(ratings.head())
# print(movies.head())

## merge data
data=pd.merge(ratings,movies,on='movie_id')
# print(data.head())


##matric creation for collaborative filtering
user_movie_matrix=data.pivot_table(
    index='user_id',        
    columns='title',
    values='ratings'
)


# print(user_movie_matrix.head())

##titles are used of movie_ids because we need to give movie title in output 

##idea used for collaborative filtering
##users who rate movies similarly have same taste some the movies the other user has liked can be recommended

##knn is used for collaborative filtering

user_movie_matrix_filled=user_movie_matrix.fillna(0)
# print(user_movie_matrix_filled.head())

model=NearestNeighbors(
    metric='cosine',
    algorithm='brute'
)

model.fit(user_movie_matrix_filled)

def recommended_movies(user_id,num_recommendations=5):
    user_index=user_id-1
    distances,indices=model.kneighbors(
        user_movie_matrix_filled.iloc[user_index].values.reshape(1,-1),
        n_neighbors=num_recommendations+1
    )
    similar_users=indices.flatten()[1:]
    user_ratings=user_movie_matrix.iloc[user_index]
    recommendations=[]
    for similar_user in similar_users:
        sim_user_ratings=user_movie_matrix_filled.iloc[similar_user]
        for movie in sim_user_ratings.index:
            if user_ratings[movie]!=user_ratings[movie]:
            ## very important note here
            ## this checks if the user has already watched the movie or not
            ## it is because nan!=nan is true in python whereas 3!=3 is false
            ## so nan says the user has not watvhed the movie and then only we consider that movie for recommendation
      
                if sim_user_ratings[movie]>=2:
                    recommendations.append(movie)
                    
    return list(set(recommendations))[:num_recommendations]

print(recommended_movies(user_id=15))