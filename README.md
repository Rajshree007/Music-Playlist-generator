# 🎵 Emotion-Aware Music Playlist Generator

A Python-based playlist recommendation system that curates personalized playlists using Spotify audio features, emotion mapping, clustering, and optimization algorithms.

## Overview

This project analyzes a dataset of songs (based on Spotify audio features like danceability, energy, valence, and tempo) and generates smart playlists tailored to a user's mood, favorite artist, and desired playlist duration. It combines machine learning, graph theory, and dynamic programming to produce coherent, emotionally-aligned playlists.

## Features

- **Data Preprocessing** – Cleans and normalizes raw Spotify track data using Min-Max scaling.
- **Emotion Scoring** – Converts a user's mood input (e.g., "happy", "sad", "calm") into a numeric target and matches it against track valence/energy.
- **Clustering** – Groups songs into mood-based clusters using K-Means on normalized audio features.
- **Optimized Playlist Selection** – Uses a 0/1 knapsack dynamic programming algorithm to select the highest-scoring combination of songs that fits within a target playlist duration.
- **Smart Track Ordering** – Builds a cosine-similarity graph between songs and orders the final playlist so that similar-sounding tracks flow into one another.

## Project Structure

```
emotion-playlist-generator/
├── data_loader.py          # Loads and standardizes the raw Spotify CSV dataset
├── preprocess.py           # Normalizes features and computes emotion scores
├── similarity_cluster.py   # Builds similarity graph and clusters songs by mood
├── playlist_generator.py   # Core playlist generation logic (knapsack + graph ordering)
├── run_preprocess.py       # Script to run the preprocessing pipeline end-to-end
├── requirements.txt        # Python dependencies
└── README.md
```

## How It Works

1. **Load & Clean Data** (`data_loader.py`) — Reads the raw CSV, standardizes column names, and drops incomplete rows.
2. **Normalize & Score** (`preprocess.py`) — Scales audio features to a 0–1 range and computes an `emotion_score` from valence and energy.
3. **Cluster Songs** (`similarity_cluster.py`) — Groups songs into mood-based clusters using K-Means and builds a similarity graph.
4. **Generate Playlist** (`playlist_generator.py`) —
   - Filters songs by the user's requested mood/artist.
   - Runs a knapsack algorithm to pick the best combination of songs that maximizes total emotion score within the given time limit.
   - Reorders the selected songs using graph traversal so that sonically similar tracks are placed next to each other.

## Getting Started

### Prerequisites

- Python 3.8+
- A Spotify tracks dataset (e.g., from [Kaggle](https://www.kaggle.com/datasets)) in CSV format with columns such as `track_name`, `artist_name`, `duration_ms`, `danceability`, `energy`, `valence`, `tempo`, `popularity`, etc.

### Installation

```bash
git clone https://github.com/yourusername/emotion-playlist-generator.git
cd emotion-playlist-generator
pip install -r requirements.txt
```

### Usage

1. Place your Spotify dataset CSV in a `data/` folder (not included in this repo).
2. Update the dataset path in `run_preprocess.py` or pass it as an argument.
3. Run the preprocessing pipeline:

```bash
python run_preprocess.py
```

4. Generate a playlist (example usage in Python):

```python
from playlist_generator import generate_smart_playlist

playlist = generate_smart_playlist(
    df,
    user_emotion="happy",
    artist="Coldplay",
    max_duration_min=30
)
print(playlist[['track_name', 'artist_name', 'duration_min']])
```

## Tech Stack

- **Python**
- **pandas / NumPy** — data handling
- **scikit-learn** — feature scaling, K-Means clustering, cosine similarity
- **NetworkX** — similarity graph construction and traversal

## Future Improvements

- Add a CLI or web interface for interactive playlist generation
- Integrate live Spotify API data instead of static CSVs
- Improve track-ordering with more advanced graph traversal (e.g., TSP-approximation)
- Add unit tests and input validation

## License

This project is open source and available under the [MIT License](LICENSE).
