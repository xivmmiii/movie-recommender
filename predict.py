import joblib
from recommender import recommend_v1, recommend_v2

## Load trained objects
model = joblib.load("model.pkl")
user_movie_matrix = joblib.load("user_movie_matrix.pkl")
user_movie_matrix_filled = joblib.load("user_movie_matrix_filled.pkl")


## User input
user_id = int(input("Enter user id (1 to 943): "))

print("\nChoose recommendation version:")
print("1 → Strict recommender")
print("2 → Averaged recommender")

choice = input("Enter choice (1 or 2): ")


## Prediction
if choice == "1":
    recommendations = recommend_v1(
        user_id,
        model,
        user_movie_matrix,
        user_movie_matrix_filled
    )
else:
    recommendations = recommend_v2(
        user_id,
        model,
        user_movie_matrix,
        user_movie_matrix_filled
    )


if recommendations:
    print("\nRecommended movies:")
    for movie in recommendations:
        print("-", movie)
else:
    print("\nNo recommendations found. Try another user.")
