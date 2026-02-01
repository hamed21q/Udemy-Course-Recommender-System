import os
import sys
import pandas as pd
from recommender import CourseRecommender

def test_filtering():
    print("🚀 Testing Filtering Logic")
    
    # Setup paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(base_dir)
    model_path = os.path.join(project_root, "models", "kmeans_model.pkl")
    vectorizer_path = os.path.join(project_root, "models", "tfidf_vectorizer.pkl")
    data_path = os.path.join(project_root, "data", "clustered", "udemy_courses_clustered.csv")
    
    # Initialize
    recommender = CourseRecommender(model_path, vectorizer_path, data_path)
    
    if recommender.data is None:
        print("❌ Data not found. Skipping test.")
        return

    # Find a course to test with
    search = recommender.search_courses("Python", max_results=1)
    if search.empty:
        print("❌ No 'Python' courses found.")
        return
        
    course_title = search.iloc[0]['course_title']
    print(f"Testing with course: {course_title}")
    
    # Test 1: No filters
    print("\n--- Test 1: No filters ---")
    recs = recommender.recommend(course_title, n_recommendations=5)
    print(f"Got {len(recs)} recommendations")
    if not recs.empty:
        print(recs[['course_title', 'price', 'content_duration']].head())

    # Test 2: Price Filter (e.g., Free courses only or specific range)
    print("\n--- Test 2: Price Filter (Max $50) ---")
    
    # Debug: Check prices in cluster
    input_course = recommender.data[recommender.data['course_title'] == course_title].iloc[0]
    cluster_label = input_course['cluster_label']
    cluster_courses = recommender.data[recommender.data['cluster_label'] == cluster_label]
    print(f"Cluster {cluster_label} has {len(cluster_courses)} courses.")
    print("Price distribution in cluster:")
    print(cluster_courses['price'].describe())
    
    recs_price = recommender.recommend(course_title, n_recommendations=5, max_price=50.0)
    print(f"Got {len(recs_price)} recommendations")
    if not recs_price.empty:
        print(recs_price[['course_title', 'price']].head())
        if (recs_price['price'] > 50).any():
            print("❌ Price filter failed!")
        else:
            print("✅ Price filter passed!")
            
    # Test 3: Duration Filter (e.g., Short courses < 5 hours)
    print("\n--- Test 3: Duration Filter (Max 5 hours) ---")
    recs_dur = recommender.recommend(course_title, n_recommendations=5, max_duration=5.0)
    print(f"Got {len(recs_dur)} recommendations")
    if not recs_dur.empty:
        print(recs_dur[['course_title', 'content_duration']].head())
        if (recs_dur['content_duration'] > 5).any():
            print("❌ Duration filter failed!")
        else:
            print("✅ Duration filter passed!")
            
    # Test 4: Level Filter
    print("\n--- Test 4: Level Filter (Expert Level) ---")
    recs_level = recommender.recommend(course_title, n_recommendations=5, level='Expert Level')
    print(f"Got {len(recs_level)} recommendations")
    if not recs_level.empty:
        print(recs_level[['course_title', 'level']].head())
        if (recs_level['level'] != 'Expert Level').any():
            print("❌ Level filter failed!")
        else:
            print("✅ Level filter passed!")

if __name__ == "__main__":
    test_filtering()
