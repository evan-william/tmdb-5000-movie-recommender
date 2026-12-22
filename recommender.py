import ast
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path(__file__).resolve().parent
MOVIES_FILE = "tmdb_5000_movies.csv"
CREDITS_FILE = "tmdb_5000_credits.csv"


def _read_catalog():
    movies_path = DATA_DIR / MOVIES_FILE
    credits_path = DATA_DIR / CREDITS_FILE
    if movies_path.is_file() and credits_path.is_file():
        return pd.read_csv(movies_path), pd.read_csv(credits_path)

    with ZipFile(DATA_DIR / "data.zip") as archive:
        with archive.open(MOVIES_FILE) as movies, archive.open(CREDITS_FILE) as credits:
            return pd.read_csv(movies), pd.read_csv(credits)


def load_and_process_data(): # loads the data and return as df
    print("Loading local CSV files...")
    try:
        movies_df, credits_df = _read_catalog()
    except FileNotFoundError:
        print("\nERROR: Could not find CSV files.")
        print("Keep data.zip or both TMDB CSV files in the project directory.\n")
        return None, None
    except Exception as e:
        print(f"\nAn error occurred while reading the CSV files: {e}\n")
        return None, None

    print("Data loaded successfully. Processing...")
    
    movies = movies_df.merge(credits_df.drop(columns="title"), left_on="id", right_on="movie_id")
    movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
    movies.dropna(inplace=True)

    # function to help extract DATA FEATURES
    def convert(text):
        L = []
        try:
            for i in ast.literal_eval(text):
                L.append(i['name'])
        except (ValueError, SyntaxError):
            pass
        return L

    def convert_cast(text):
        L = []
        counter = 0
        try:
            for i in ast.literal_eval(text):
                if counter < 3:
                    L.append(i['name'])
                counter += 1
        except (ValueError, SyntaxError):
            pass
        return L

    def fetch_director(text):
        L = []
        try:
            for i in ast.literal_eval(text):
                if i['job'] == 'Director':
                    L.append(i['name'])
                    break
        except (ValueError, SyntaxError):
            pass
        return L
    
    def collapse(L):
        L1 = []
        for i in L:
            L1.append(i.replace(" ", ""))
        return L1

    # apply transforms
    movies['genres'] = movies['genres'].apply(convert).apply(collapse)
    movies['keywords'] = movies['keywords'].apply(convert).apply(collapse)
    movies['cast'] = movies['cast'].apply(convert_cast).apply(collapse)
    movies['crew'] = movies['crew'].apply(fetch_director).apply(collapse)
    movies['overview'] = movies['overview'].apply(lambda x: x.split())

   # create a new column "tags"
    movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']
    
    new_df = movies[['movie_id', 'title', 'tags']].reset_index(drop=True)
    new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x).lower())

    # similiarity calculation and vectorizing THE TEXT!!!
    print("Vectorizing text and calculating similarity matrix...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    vectors = vectorizer.fit_transform(new_df['tags'])
    similarity = cosine_similarity(vectors)
    
    print("Processing complete.")
    return new_df, similarity

def get_recommendations(movie_title, df, similarity_matrix):
    title = movie_title.strip().casefold()
    position = next((i for i, current in enumerate(df["title"]) if current.casefold() == title), None)
    if position is None:
        return []

    scores = similarity_matrix[position]
    candidates = (i for i in range(len(scores)) if i != position)
    closest = sorted(candidates, key=lambda i: scores[i], reverse=True)[:5]
    return [df.iloc[i]["title"] for i in closest]
