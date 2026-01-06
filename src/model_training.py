import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from scipy.sparse import hstack, csr_matrix

def vectorize_text(text_data: list, max_features: int = 5000):
    """
    Convert text data to TF-IDF features.

    Args:
        text_data (list): List of text strings.
        max_features (int): Maximum number of features for TF-IDF.

    Returns:
        tuple: (TfidfVectorizer object, transformed feature matrix)
    """
    # TODO [ML Engineer]: Initialize TfidfVectorizer with stop_words='english'.
    # TODO [ML Engineer]: Fit and transform the text_data.

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
        norm='l2',
        max_features=max_features
    )

    tfidf_matrix = vectorizer.fit_transform(text_data)
    return vectorizer, tfidf_matrix

def train_kmeans(features, n_clusters: int = 15):
    """
    Train a K-Means clustering model.

    Args:
        features: Numerical/TF-IDF features.
        n_clusters (int): Number of clusters.

    Returns:
        KMeans: Trained K-Means model.
    """
    # TODO [ML Engineer]: Initialize KMeans with n_clusters and random_state.
    # TODO [ML Engineer]: Fit the model on features.
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    kmeans.fit(features)
    return kmeans

def save_model(model, filepath: str):
    """
    Save the trained model to a file using pickle/joblib.

    Args:
        model: Trained model object.
        filepath (str): Path to save the model.
    """
    with open(filepath, "wb") as f:
        pickle.dump(model, f)

def train_pipeline():
    """
    Main training pipeline.
    """
    # TODO [ML Engineer]: Load preprocessed data (import from preprocessing).
    # TODO [ML Engineer]: Vectorize text features.
    # TODO [ML Engineer]: Combine text features with scaled numerical features.
    # TODO [ML Engineer]: Train KMeans model.
    # TODO [ML Engineer]: Save the model and the vectorizer.
    df = pd.read_csv("../data/processed/udemy_courses_processed.csv")

    # Drop rows with missing titles
    df = df.dropna(subset=["course_title"])

    # -------------------------------
    # Text features (TF-IDF)
    # -------------------------------
    course_titles = df["course_title"].tolist()
    tfidf_vectorizer, tfidf_features = vectorize_text(course_titles)

    # -------------------------------
    # Scaled numerical features
    # -------------------------------
    scaled_numeric_columns = [
        "scaled_price",
        "scaled_content_duration",
        "scaled_log_subscribers",
        "scaled_log_reviews",
        "scaled_level_encoded",
        "scaled_num_lectures"
    ]

    numeric_features = df[scaled_numeric_columns].values

    # Convert numeric features to sparse format
    numeric_features_sparse = csr_matrix(numeric_features)

    # -------------------------------
    # Combine text + numeric features
    # -------------------------------
    combined_features = hstack([tfidf_features, numeric_features_sparse])

    # --------------------------------
    # Train K-Means model
    # --------------------------------
    kmeans_model = train_kmeans(combined_features, n_clusters=15)

    # Assign clusters to courses
    df["cluster_label"] = kmeans_model.labels_

    # --------------------------------
    # Save clustered dataset
    # --------------------------------
    output_dir = "../data/clustered"
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "udemy_courses_clustered.csv")
    df.to_csv(output_path, index=False)

    # --------------------------------
    # Save models
    # --------------------------------
    model_dir = "../models"
    os.makedirs(model_dir, exist_ok=True)

    save_model(kmeans_model, os.path.join(model_dir, "kmeans_model.pkl"))
    save_model(tfidf_vectorizer, os.path.join(model_dir, "tfidf_vectorizer.pkl"))

train_pipeline()