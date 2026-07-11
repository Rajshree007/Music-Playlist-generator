# precompute.py

import os
import pandas as pd
from sklearn.cluster import KMeans
from backend.data_loader import load_spotify_csv
from backend.preprocess import normalize_features, compute_emotion_score

def precompute_data(raw_csv_path, output_path):

    df = load_spotify_csv(raw_csv_path, nrows=40000)
    feature_cols = ['danceability', 'energy', 'valence', 'tempo', 'acousticness', 'speechiness', 'instrumentalness']
    df, scaler = normalize_features(df, feature_cols)

    df = compute_emotion_score(df) 

    if 'popularity' not in df.columns:
        df['popularity'] = 50 

    print("Performing K-Means clustering...")
    X = df[[f'norm_{c}' for c in ['danceability', 'energy', 'valence', 'tempo']]].values
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10) 
    df["cluster"] = kmeans.fit_predict(X)

    print(f"Saving processed data to {output_path}...")
    df.to_parquet(output_path, index=False)

    print("\n Pre-computation complete!")
    print("\n Cluster distribution:")
    print(df['cluster'].value_counts())


if __name__ == "__main__":
    
    RAW_DATA_PATH = os.path.join("data", "spotify_sample.csv")
    PROCESSED_DATA_PATH = os.path.join("data", "processed_spotify.parquet")
    os.makedirs("data", exist_ok=True)
    precompute_data(RAW_DATA_PATH, PROCESSED_DATA_PATH)