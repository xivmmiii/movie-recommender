import pandas as pd
from sklearn.neighbors import NearestNeighbors
import joblib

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

joblib.dump(model, "model.pkl")
joblib.dump(user_movie_matrix, "user_movie_matrix.pkl")
joblib.dump(user_movie_matrix_filled, "user_movie_matrix_filled.pkl")

print("Training complete, model saved.")