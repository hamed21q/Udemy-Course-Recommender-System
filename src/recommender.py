import pandas as pd
import numpy as np
import pickle
import os
import difflib
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import hstack, csr_matrix

class CourseRecommender:
    def __init__(self, model_path: str, vectorizer_path: str, data_path: str):
        """
        Initialize the recommender system.

        Args:
            model_path (str): Path to the saved K-Means/KNN model.
            vectorizer_path (str): Path to the saved TF-IDF vectorizer.
            data_path (str): Path to the processed dataset.
        """
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.data_path = data_path
        self.model = None
        self.vectorizer = None
        self.data = None
        self.feature_matrix = None
        
        # Load resources automatically on initialization
        self.load_resources()

    def load_resources(self):
        """
        Load models and data, and build the weighted feature matrix for KNN.
        """
        try:
            # Load K-Means model (Optional, kept for compatibility/reference)
            if os.path.exists(self.model_path):
                with open(self.model_path, 'rb') as f:
                    self.model = pickle.load(f)
                print(f"✅ Loaded K-Means model from {self.model_path}")
            else:
                print(f"⚠️ K-Means model not found at {self.model_path} (Not critical for Hybrid Filtering)")

            # Load TF-IDF vectorizer
            if os.path.exists(self.vectorizer_path):
                with open(self.vectorizer_path, 'rb') as f:
                    self.vectorizer = pickle.load(f)
                print(f"✅ Loaded TF-IDF vectorizer from {self.vectorizer_path}")
            else:
                print(f"❌ TF-IDF vectorizer not found at {self.vectorizer_path}")
                return

            # Load clustered data
            if os.path.exists(self.data_path):
                self.data = pd.read_csv(self.data_path)
                print(f"✅ Loaded dataset with {len(self.data)} courses from {self.data_path}")

                # Verify required columns exist
                required_columns = [
                    'course_id', 'course_title', 'cluster_label',
                    'scaled_price', 'scaled_content_duration',
                    'scaled_log_subscribers', 'scaled_log_reviews',
                    'scaled_level_encoded', 'scaled_num_lectures'
                ]
                missing_columns = [col for col in required_columns if col not in self.data.columns]
                if missing_columns:
                    print(f"⚠️ Missing required columns: {missing_columns}")
                else:
                    print("✅ All required columns found in dataset")
            else:
                print(f"❌ Dataset not found at {self.data_path}")
                return

            # ---------------------------------------------------------
            # Step 2: Feature Re-Weighting (Fixing the Clusters)
            # ---------------------------------------------------------
            print("🏗️ Building Weighted Feature Matrix for Content-Based Filtering...")

            # 1. Generate TF-IDF vectors for course_title
            # We transform the titles in the current dataset to ensure alignment
            titles = self.data['course_title'].fillna('')
            tfidf_matrix = self.vectorizer.transform(titles)

            # CRITICAL: Multiply TF-IDF matrix by a scalar weight
            # This increases the importance of semantic similarity (title match) over numerical similarity
            TEXT_WEIGHT = 3.0
            tfidf_matrix = tfidf_matrix * TEXT_WEIGHT
            print(f"   - Applied scalar weight of {TEXT_WEIGHT} to Text Features (TF-IDF)")

            # 2. Get Scaled Numerical Features
            numerical_cols = [
                'scaled_price', 'scaled_content_duration',
                'scaled_log_subscribers', 'scaled_log_reviews',
                'scaled_level_encoded', 'scaled_num_lectures'
            ]
            numerical_matrix = self.data[numerical_cols].fillna(0).values

            # 3. Combine Features (Sparse Stack)
            # We use csr_matrix for numerical features to efficiently stack with sparse TF-IDF matrix
            self.feature_matrix = hstack([tfidf_matrix, csr_matrix(numerical_matrix)])
            # Convert to CSR for efficient slicing/computations
            self.feature_matrix = self.feature_matrix.tocsr()
            print(f"   - Constructed Feature Matrix with shape: {self.feature_matrix.shape}")

        except Exception as e:
            print(f"❌ Error loading resources: {e}")
            self.model = None
            self.vectorizer = None
            self.data = None

    def recommend(self, course_title: str = None, n_recommendations: int = 5,
                 min_price: float = None, max_price: float = None,
                 min_duration: float = None, max_duration: float = None,
                 level: str = None) -> pd.DataFrame:
        """
        Generate course recommendations using Cluster-Based Filtering (Hybrid Approach).

        Methodology:
        1. Fuzzy Match: Find the closest existing course title (Anchor).
        2. Cluster Identification: Determine the cluster of the Anchor course.
        3. Cluster Filtering: Restrict candidates ONLY to that cluster.
        4. Similarity Ranking: Calculate Cosine Similarity between Anchor and Candidates.
        5. Filtering: Apply user filters (price, duration, level).
        """
        # Validation checks
        if self.data is None or self.feature_matrix is None:
            print("❌ System not initialized (missing data or model).")
            return pd.DataFrame()

        if course_title is None:
            print("❌ Please provide a course title.")
            return pd.DataFrame()

        # ---------------------------------------------------------
        # Step 1: Fuzzy Matching (Anchor Course Strategy)
        # ---------------------------------------------------------
        all_titles = self.data['course_title'].astype(str).tolist()
        
        # Use difflib to find close matches
        matches = difflib.get_close_matches(course_title, all_titles, n=1, cutoff=0.4)

        if not matches:
            print(f"❌ No similar course found for '{course_title}'.")
            print("💡 Try checking the spelling or using broader terms.")
            return pd.DataFrame()

        anchor_title = matches[0]
        print(f"🔗 Fuzzy Match Found: '{anchor_title}' (Anchor for recommendation)")

        # Find the index of the anchor course
        anchor_indices = self.data.index[self.data['course_title'] == anchor_title].tolist()
        if not anchor_indices:
            print("❌ Error finding anchor index.")
            return pd.DataFrame()
        
        anchor_idx = anchor_indices[0]
        anchor_course_id = self.data.loc[anchor_idx, 'course_id']
        
        # ---------------------------------------------------------
        # Step 2: Context Extraction (Cluster Identification)
        # ---------------------------------------------------------
        target_cluster = self.data.loc[anchor_idx, 'cluster_label']
        print(f"🎯 Target Cluster: {target_cluster}")

        # ---------------------------------------------------------
        # Step 3: Filter Candidates (Cluster Boundary Enforcement)
        # ---------------------------------------------------------
        # Create a subset of courses that belong ONLY to that specific cluster
        candidate_indices = self.data.index[self.data['cluster_label'] == target_cluster].tolist()
        
        if not candidate_indices:
            print("❌ No candidates found in the target cluster.")
            return pd.DataFrame()

        # Get vectors for anchor and candidates
        anchor_vector = self.feature_matrix[anchor_idx]
        candidate_vectors = self.feature_matrix[candidate_indices]

        # ---------------------------------------------------------
        # Step 4: Similarity Ranking (Cosine Similarity)
        # ---------------------------------------------------------
        # Compute cosine similarity manually between anchor and cluster candidates
        # Result is shape (1, n_candidates)
        similarities = cosine_similarity(anchor_vector, candidate_vectors).flatten()

        # Create a DataFrame for candidates
        candidates = self.data.iloc[candidate_indices].copy()
        candidates['similarity_score'] = similarities
        candidates['cosine_distance'] = 1 - similarities # for reference

        # Remove the anchor course itself
        candidates = candidates[candidates['course_id'] != anchor_course_id]

        # ---------------------------------------------------------
        # Step 5: Apply User Filters
        # ---------------------------------------------------------
        if min_price is not None:
            candidates = candidates[candidates['price'] >= min_price]
        if max_price is not None:
            candidates = candidates[candidates['price'] <= max_price]
        
        if min_duration is not None:
            candidates = candidates[candidates['content_duration'] >= min_duration]
        if max_duration is not None:
            candidates = candidates[candidates['content_duration'] <= max_duration]

        if level is not None and level != 'All Levels':
             candidates = candidates[candidates['level'] == level]

        # Sort by similarity score (descending)
        candidates = candidates.sort_values(by='similarity_score', ascending=False)

        # ---------------------------------------------------------
        # Step 6: Quality Ranking (Re-introduce Popularity)
        # ---------------------------------------------------------
        # Take the top N candidates based on semantic similarity (e.g., top 20)
        # This ensures we are only ranking RELEVANT courses
        top_candidates_pool = candidates.head(20).copy()

        # Sort this pool by number of reviews (descending) to surface the "Best" courses
        # We can also use a mix of rating and reviews if available, but reviews is a strong signal of social proof
        if 'num_reviews' in top_candidates_pool.columns:
            top_candidates_pool = top_candidates_pool.sort_values(by='num_reviews', ascending=False)
        
        # Limit to requested number
        result = top_candidates_pool.head(n_recommendations).copy()

        if len(result) == 0:
            print("❌ No courses found matching the criteria after filtering.")
            return pd.DataFrame()

        # Select relevant columns for output
        output_columns = [
            'course_id', 'course_title', 'url', 'price', 'level',
            'num_subscribers', 'num_reviews', 'num_lectures', 'content_duration',
            'subject', 'cluster_label', 'similarity_score', 'cosine_distance'
        ]

        # Only include columns that exist in the data
        available_columns = [col for col in output_columns if col in result.columns]
        result = result[available_columns].reset_index(drop=True)

        print(f"✅ Generated {len(result)} recommendations")
        return result

    def search_courses(self, query: str, max_results: int = 10) -> pd.DataFrame:
        """
        Search for courses by title using case-insensitive substring matching.

        Args:
            query (str): Search query (partial course title).
            max_results (int): Maximum number of results to return.

        Returns:
            pd.DataFrame: Matching courses with relevant information.
        """
        if self.data is None:
            print("❌ No data loaded. Cannot search courses.")
            return pd.DataFrame()

        if not query or query.strip() == "":
            print("❌ Please provide a search query.")
            return pd.DataFrame()

        query = query.strip()
        print(f"🔍 Searching for courses containing: '{query}'")

        # Case-insensitive search in course titles
        mask = self.data['course_title'].str.contains(query, case=False, na=False)
        search_results = self.data[mask].copy()

        if search_results.empty:
            print(f"❌ No courses found matching '{query}'")
            print("💡 Try using broader search terms or check spelling.")
            return pd.DataFrame()

        # Limit results
        search_results = search_results.head(max_results)

        # Select relevant columns for display
        display_columns = [
            'course_id', 'course_title', 'price', 'level', 'num_subscribers',
            'num_reviews', 'content_duration', 'subject', 'cluster_label'
        ]

        # Only include columns that exist
        available_columns = [col for col in display_columns if col in search_results.columns]
        result = search_results[available_columns].reset_index(drop=True)

        print(f"✅ Found {len(result)} courses (showing top {max_results})")
        return result

    def get_random_course(self) -> pd.DataFrame:
        """
        Get a random course for testing/demonstration purposes.

        Returns:
            pd.DataFrame: A single random course.
        """
        if self.data is None:
            print("❌ No data loaded. Cannot get random course.")
            return pd.DataFrame()

        random_course = self.data.sample(n=1).copy()

        display_columns = [
            'course_id', 'course_title', 'price', 'level', 'num_subscribers',
            'num_reviews', 'content_duration', 'subject', 'cluster_label'
        ]

        available_columns = [col for col in display_columns if col in random_course.columns]
        result = random_course[available_columns].reset_index(drop=True)

        print(f"🎲 Random course: {result.iloc[0]['course_title']}")
        return result


# Example usage and testing
if __name__ == "__main__":
    # Test the recommender system
    print("🚀 Testing Udemy Course Recommender System (Hybrid Cluster-Based)")
    print("=" * 50)

    # Initialize recommender with paths relative to project root
    try:
        import os
        # Get the project root directory (parent of src)
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        recommender = CourseRecommender(
            model_path=os.path.join(project_root, "models", "kmeans_model.pkl"),
            vectorizer_path=os.path.join(project_root, "models", "tfidf_vectorizer.pkl"),
            data_path=os.path.join(project_root, "data", "clustered", "udemy_courses_clustered.csv")
        )

        print("\n1. Testing 'Web Design' query (Quality Ranking Check):")
        print("-" * 50)
        recommendations = recommender.recommend("Web Design", n_recommendations=5)
        
        if not recommendations.empty:
            print("\nRecommended courses:")
            display_cols = ['course_title', 'cluster_label', 'similarity_score', 'num_reviews']
            available_display_cols = [col for col in display_cols if col in recommendations.columns]
            print(recommendations[available_display_cols].to_string(index=False))

    except Exception as e:
        print(f"❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
