import pandas as pd
import os
import sys

# Ensure src is in the path
sys.path.append(os.path.join(os.path.dirname(__file__)))

from recommender import CourseRecommender

def test_hybrid_recommender():
    print("🚀 Testing Hybrid Cluster-Based Recommender System")
    print("=" * 60)

    # Initialize recommender
    try:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        recommender = CourseRecommender(
            model_path=os.path.join(project_root, "models", "kmeans_model.pkl"),
            vectorizer_path=os.path.join(project_root, "models", "tfidf_vectorizer.pkl"),
            data_path=os.path.join(project_root, "data", "clustered", "udemy_courses_clustered.csv")
        )
    except Exception as e:
        print(f"❌ Error initializing recommender: {e}")
        return

    queries = ["Web Design", "Piano", "Python"]
    
    for query in queries:
        print(f"\n🔍 Query: '{query}'")
        print("-" * 30)
        
        try:
            recommendations = recommender.recommend(query, n_recommendations=3)
            
            if not recommendations.empty:
                print(f"{'Title':<60} | {'Cluster':<8} | {'Score':<6}")
                print("-" * 80)
                for _, row in recommendations.iterrows():
                    title = row['course_title'][:57] + "..." if len(row['course_title']) > 57 else row['course_title']
                    cluster = row['cluster_label']
                    score = f"{row['similarity_score']:.4f}"
                    print(f"{title:<60} | {cluster:<8} | {score:<6}")
            else:
                print("❌ No recommendations found.")
                
        except Exception as e:
            print(f"❌ Error processing query '{query}': {e}")

if __name__ == "__main__":
    test_hybrid_recommender()
