import pandas as pd
import numpy as np
import pickle
import os
from sklearn.neighbors import NearestNeighbors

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
        
        # Load resources automatically on initialization
        self.load_resources()

    def load_resources(self):
        """
        Load models and data.
        """
        try:
            # Load K-Means model
            if os.path.exists(self.model_path):
                with open(self.model_path, 'rb') as f:
                    self.model = pickle.load(f)
                print(f"✅ Loaded K-Means model from {self.model_path}")
            else:
                print(f"❌ K-Means model not found at {self.model_path}")

            # Load TF-IDF vectorizer
            if os.path.exists(self.vectorizer_path):
                with open(self.vectorizer_path, 'rb') as f:
                    self.vectorizer = pickle.load(f)
                print(f"✅ Loaded TF-IDF vectorizer from {self.vectorizer_path}")
            else:
                print(f"❌ TF-IDF vectorizer not found at {self.vectorizer_path}")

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

        except Exception as e:
            print(f"❌ Error loading resources: {e}")
            self.model = None
            self.vectorizer = None
            self.data = None

    def recommend(self, course_title: str = None, n_recommendations: int = 5) -> pd.DataFrame:
        """
        Generate course recommendations using two-stage hybrid approach:
        Stage 1: Filter by same cluster (K-Means on TF-IDF + numerical features)
        Stage 2: KNN similarity on scaled numerical features within cluster

        Args:
            course_title (str): Title of the course to find similar courses for.
            n_recommendations (int): Number of recommendations to return.

        Returns:
            pd.DataFrame: DataFrame of recommended courses with similarity scores.
        """
        # Validation checks
        if self.data is None:
            print("❌ No data loaded. Cannot generate recommendations.")
            return pd.DataFrame()

        if course_title is None:
            print("❌ Please provide a course title.")
            return pd.DataFrame()

        # Stage 1: Find the input course and its cluster
        input_course = self.data[self.data['course_title'].str.contains(course_title, case=False, na=False)]

        if input_course.empty:
            print(f"❌ Course '{course_title}' not found in dataset.")
            print("💡 Try using the search_courses method to find available courses.")
            return pd.DataFrame()

        # Use the first match if multiple courses found
        if len(input_course) > 1:
            print(f"⚠️ Found {len(input_course)} courses matching '{course_title}'. Using the first match:")
            print(f"   Selected: {input_course.iloc[0]['course_title']}")

        input_course = input_course.iloc[0]
        input_cluster = input_course['cluster_label']
        input_course_id = input_course['course_id']

        print(f"📚 Input course: {input_course['course_title']}")
        print(f"🏷️ Cluster: {input_cluster}")

        # Filter courses in the same cluster
        cluster_courses = self.data[self.data['cluster_label'] == input_cluster].copy()
        print(f"🔍 Found {len(cluster_courses)} courses in the same cluster")

        # Remove the input course from recommendations
        cluster_courses = cluster_courses[cluster_courses['course_id'] != input_course_id]

        if len(cluster_courses) == 0:
            print("❌ No other courses found in the same cluster.")
            return pd.DataFrame()

        # Stage 2: KNN on scaled numerical features within the cluster
        feature_columns = [
            'scaled_price', 'scaled_content_duration',
            'scaled_log_subscribers', 'scaled_log_reviews',
            'scaled_level_encoded', 'scaled_num_lectures'
        ]

        # Prepare feature matrices
        input_features = input_course[feature_columns].values.reshape(1, -1)
        cluster_features = cluster_courses[feature_columns].values

        # Handle edge case: if cluster has fewer courses than requested
        actual_n_recommendations = min(n_recommendations, len(cluster_courses))

        # Calculate Euclidean distances
        from sklearn.metrics.pairwise import euclidean_distances
        distances = euclidean_distances(input_features, cluster_features)[0]

        # Get indices of most similar courses (smallest distances)
        similar_indices = np.argsort(distances)[:actual_n_recommendations]

        # Prepare results
        recommendations = cluster_courses.iloc[similar_indices].copy()
        recommendations['similarity_score'] = 1 / (1 + distances[similar_indices])  # Convert distance to similarity (0-1)
        recommendations['euclidean_distance'] = distances[similar_indices]

        # Select relevant columns for output
        output_columns = [
            'course_id', 'course_title', 'url', 'price', 'level',
            'num_subscribers', 'num_reviews', 'num_lectures', 'content_duration',
            'subject', 'cluster_label', 'similarity_score', 'euclidean_distance'
        ]

        # Only include columns that exist in the data
        available_columns = [col for col in output_columns if col in recommendations.columns]
        result = recommendations[available_columns].reset_index(drop=True)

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
    print("🚀 Testing Udemy Course Recommender System")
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

        print("\n1. Testing search functionality:")
        print("-" * 30)
        # Search for Python courses
        search_results = recommender.search_courses("python", max_results=3)
        if not search_results.empty:
            print(search_results[['course_title', 'price', 'level']].to_string())

        print("\n2. Testing recommendation system:")
        print("-" * 30)
        # Get recommendations for the first course found (if any)
        if not search_results.empty:
            test_course_title = search_results.iloc[0]['course_title']
            print(f"Getting recommendations for: {test_course_title}")

            recommendations = recommender.recommend(test_course_title, n_recommendations=3)
            if not recommendations.empty:
                print("\nRecommended courses:")
                display_cols = ['course_title', 'similarity_score', 'price', 'level']
                available_display_cols = [col for col in display_cols if col in recommendations.columns]
                print(recommendations[available_display_cols].to_string())
            else:
                print("No recommendations generated.")
        else:
            print("No courses found to test recommendations with.")

    except Exception as e:
        print(f"❌ Error during testing: {e}")
        print("💡 Make sure to run the preprocessing and model training scripts first:")
        print("   python src/preprocessing.py")
        print("   python src/model_training.py")
