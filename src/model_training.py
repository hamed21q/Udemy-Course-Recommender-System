import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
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
    # Custom stop words to remove marketing bias
    custom_stop_words = [
        'course', 'complete', 'ultimate', 'guide', 'tutorial', 'introduction',
        'bootcamp', 'masterclass', 'beginner', 'advanced', 'zero', 'hero',
        'scratch', 'essential', 'step', 'learn'
    ]
    stop_words = list(ENGLISH_STOP_WORDS.union(custom_stop_words))

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=stop_words,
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
    df = pd.read_csv("data/processed/udemy_courses_processed.csv")

    # Drop rows with missing titles
    df = df.dropna(subset=["course_title"])

    # -------------------------------
    # Text features (TF-IDF)
    # -------------------------------
    course_titles = df["course_title"].tolist()
    tfidf_vectorizer, tfidf_features = vectorize_text(course_titles)

    # Apply weight to text features to dominate numerical features
    TEXT_WEIGHT = 3.0
    tfidf_features = tfidf_features * TEXT_WEIGHT

    # -------------------------------
    # Scaled numerical features
    # -------------------------------
    scaled_numeric_columns = [
        "scaled_level_encoded"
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
    kmeans_model = train_kmeans(combined_features, n_clusters=30)

    # Assign clusters to courses
    df["cluster_label"] = kmeans_model.labels_

    # --------------------------------
    # Save clustered dataset
    # --------------------------------
    output_dir = "data/clustered"
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "udemy_courses_clustered.csv")
    df.to_csv(output_path, index=False)

    # --------------------------------
    # Save models
    # --------------------------------
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)

    save_model(kmeans_model, os.path.join(model_dir, "kmeans_model.pkl"))
    save_model(tfidf_vectorizer, os.path.join(model_dir, "tfidf_vectorizer.pkl"))

    # --------------------------------
    # Verification
    # --------------------------------
    print("\n🔍 Verifying Cluster Purity (Top 3 clusters):")
    for cluster_id in range(3):
        cluster_courses = df[df["cluster_label"] == cluster_id]["course_title"].head(5).tolist()
        print(f"\nCluster {cluster_id}:")
        for title in cluster_courses:
            print(f" - {title}")

    # Specific check for Investment Banking
    target_course = "The Complete Investment Banking Course 2017"
    if target_course in df["course_title"].values:
        cluster_id = df[df["course_title"] == target_course]["cluster_label"].values[0]
        print(f"\n🔍 Specific Check for '{target_course}':")
        print(f"   Found in Cluster {cluster_id}")
        
        # Get top terms for this cluster
        print(f"   Top Terms for Cluster {cluster_id}:")
        order_centroids = kmeans_model.cluster_centers_.argsort()[:, ::-1]
        terms = tfidf_vectorizer.get_feature_names_out()
        
        top_terms = []
        # Check first 20 centroid components to find text features
        for ind in order_centroids[cluster_id, :20]:
            if ind < len(terms):
                top_terms.append(terms[ind])
        print(f"   {', '.join(top_terms)}")

        print(f"\n   Other courses in Cluster {cluster_id}:")
        cluster_courses = df[df["cluster_label"] == cluster_id]["course_title"].head(10).tolist()
        for title in cluster_courses:
            print(f"   - {title}")
    else:
        print(f"\n⚠️ Course '{target_course}' not found in dataset.")

train_pipeline()