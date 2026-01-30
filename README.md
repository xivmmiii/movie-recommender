# Movie Recommendation System (AI / Machine Learning)

## Project Overview
This project is an AI-based movie recommendation system built using collaborative filtering.
The system analyzes user–movie interaction data and recommends movies based on similarity
between users.

The goal of this project is to understand how real-world recommendation engines work
and to implement them using machine learning concepts.


## Problem Statement
Given historical data of users and their movie ratings, predict and recommend movies
that a user is likely to enjoy but has not watched yet.


## Dataset
MovieLens 100K Dataset

- 100,000 ratings
- 943 users
- 1682 movies

Files used:
- u.data → user ratings
- u.item → movie information


## Approach

1. Load and merge rating and movie datasets
2. Create user–movie interaction matrix
3. Handle missing values using zero-filling
4. Train a collaborative filtering model using cosine similarity
5. Identify similar users using K-Nearest Neighbors
6. Generate movie recommendations based on neighbor preferences

---

## Recommendation Strategies

### Version 1: Strict Recommender
- Recommends movies rated ≥ 4 by similar users
- High confidence recommendations
- May return fewer results

### Version 2: Averaged Recommender
- Aggregates ratings from multiple similar users
- Computes average score for unseen movies
- Produces richer and more flexible recommendations


## Project Structure

movie_recommendation_system/
│
├── data/
│   └── ml-100k/
│
├── train.py
├── recommender.py
├── predict.py
└── README.md


## How to Run

Step 1: Train the model
Step 2: Get recommendations



## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- KNN (Collaborative Filtering)




