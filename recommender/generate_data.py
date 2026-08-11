
import io
import zipfile
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import pickle

from sklearn.metrics.pairwise import cosine_similarity

def download():
    '''Get Movie Lens Dataset'''
    url = 'https://files.grouplens.org/datasets/movielens/ml-100k.zip'
    response = requests.get(url)

    # Create read-only zipfile object in memory from response content
    return zipfile.ZipFile(io.BytesIO(response.content))


def load(z):
    '''Loads data from zip archive'''
    ratings = pd.read_csv(
        z.open('ml-100k/u.data'),
        sep='\t',
        names=['user_id', 'movie_id', 'rating', 'timestamp']
    ).drop(columns=['timestamp'])

    # Load genre/name list
    genre_names = pd.read_csv(
        z.open('ml-100k/u.genre'),
        sep='|',
        names=['genre', 'genre_id'],
        encoding='latin-1'
    )['genre'].tolist()

    movie_cols = ['movie_id', 'title', 'release_date', 'video_release', 'imdb_url'] + genre_names

    movies = pd.read_csv(
        z.open('ml-100k/u.item'),
        sep='|',
        names=movie_cols,
        encoding='latin-1'
    )[['movie_id', 'title'] + genre_names]

    print(f'Ratings: {len(ratings):,} rows')
    print(f'Movies:  {len(movies):,} rows')
    print(f'Users:   {ratings["user_id"].nunique():,}')
    print(f'Rating scale: {ratings["rating"].min()}-{ratings["rating"].max()}')

    return ratings, genre_names, movies

def build(ratings, genre_names, movies):
    '''Builds user-item and item-item matrics'''

    user_item_matrix = ratings.pivot_table(
        index='user_id',
        columns='movie_id',
        values='rating'
    )

    # Fill unrated entries with 0 for cosine similarity
    user_item_filled = user_item_matrix.fillna(0)

    # make item-item similarity matrix 
    # Transpose so items are rows, then compute pairwise cosine  
    print('Building item-item similarity matrix')

    item_similarity = cosine_similarity(user_item_filled.T)

    item_similarity_df = pd.DataFrame(
        item_similarity,
        index=user_item_matrix.columns,
        columns=user_item_matrix.columns
    )

    #Build genre feature matrix(row = movies, columns = genres)
    genre_matrix = movies[genre_names].values

    genre_similarity = cosine_similarity(genre_matrix)

    genre_similarity_df = pd.DataFrame(
        genre_similarity,
        index=movies['movie_id'],
        columns=movies['movie_id']
    )

    return item_similarity_df, genre_similarity_df

def main():
    '''Runs the data generation'''

    z = download()
    ratings, genre_names, movies = load(z)
    item_similarity_df, genre_similarity_df = build(ratings, genre_names, movies)

    # Save 
    return {
        'item_similarity_df': item_similarity_df,
        'genre_similarity_df': genre_similarity_df
    }

if __name__ == '__main__':
    result = main()

    with open('data/matricies.pkl', 'wb') as f:
        pickle.dump(result, f)

