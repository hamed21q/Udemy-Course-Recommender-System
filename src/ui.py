import streamlit as st
import os
import pandas as pd
from recommender import CourseRecommender

# Set page configuration
st.set_page_config(
    page_title="Udemy Course Recommender",
    page_icon="📚",
    layout="wide"
)

# Title and description
st.title("📚 Udemy Course Recommender System")
st.markdown("""
This application recommends Udemy courses based on content similarity and clustering.
Enter a course title to find similar courses!
""")

@st.cache_resource
def load_recommender():
    """
    Initialize and cache the recommender system.
    """
    # Define paths relative to this file
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(base_dir)
    
    # Paths based on project structure in src/model_training.py
    model_path = os.path.join(project_root, "models", "kmeans_model.pkl")
    vectorizer_path = os.path.join(project_root, "models", "tfidf_vectorizer.pkl")
    data_path = os.path.join(project_root, "data", "clustered", "udemy_courses_clustered.csv")
    
    recommender = CourseRecommender(
        model_path=model_path,
        vectorizer_path=vectorizer_path,
        data_path=data_path
    )
    return recommender

try:
    recommender = load_recommender()
    
    if recommender.data is None:
        st.error("Failed to load data. Please check if the models and data are generated.")
        # Provide option to see what paths were tried
        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(base_dir)
        st.info(f"Looking for data at: {os.path.join(project_root, 'data', 'clustered', 'udemy_courses_clustered.csv')}")
        st.stop()
        
except Exception as e:
    st.error(f"Error initializing recommender: {e}")
    st.stop()

# Sidebar for configuration
st.sidebar.header("Configuration")
n_recommendations = st.sidebar.slider(
    "Number of Recommendations",
    min_value=1,
    max_value=20,
    value=5,
    step=1
)

# Filters
st.sidebar.subheader("Filters")

# Dynamic ranges
max_price = 200.0
max_duration = 100.0
if recommender.data is not None:
    if 'price' in recommender.data.columns:
        max_price = float(recommender.data['price'].max())
    if 'content_duration' in recommender.data.columns:
        max_duration = float(recommender.data['content_duration'].max())

price_range = st.sidebar.slider(
    "Price Range ($)",
    min_value=0.0,
    max_value=max_price,
    value=(0.0, max_price),
    step=5.0
)

duration_range = st.sidebar.slider(
    "Duration (Hours)",
    min_value=0.0,
    max_value=max_duration,
    value=(0.0, max_duration),
    step=1.0
)

# Level Filter
level_options = ['All Levels', 'Beginner Level', 'Intermediate Level', 'Expert Level']
selected_level = st.sidebar.selectbox("Difficulty Level", level_options)

# Main input area
course_title = st.text_input("Enter Course Title:", placeholder="e.g., Python for Beginners")

if st.button("Recommend", type="primary"):
    if course_title:
        with st.spinner("Finding recommendations..."):
            # Call the recommend method as requested
            recommendations = recommender.recommend(
                course_title=course_title,
                n_recommendations=n_recommendations,
                min_price=price_range[0],
                max_price=price_range[1],
                min_duration=duration_range[0],
                max_duration=duration_range[1],
                level=selected_level
            )
            
            if not recommendations.empty:
                st.success(f"Found {len(recommendations)} recommendations!")
                
                # Display recommendations
                # Display the columns mentioned in requirements
                st.dataframe(
                    recommendations,
                    use_container_width=True,
                    column_config={
                        "url": st.column_config.LinkColumn("Course Link"),
                        "similarity_score": st.column_config.ProgressColumn(
                            "Similarity",
                            format="%.2f",
                            min_value=0,
                            max_value=1,
                        ),
                        "price": st.column_config.NumberColumn(
                            "Price",
                            format="$%.2f"
                        ),
                        "content_duration": st.column_config.NumberColumn(
                            "Duration (Hrs)",
                            format="%.1f"
                        )
                    }
                )
            else:
                st.warning("No recommendations found matching your criteria. Try adjusting filters or using a different course title.")
    else:
        st.warning("Please enter a course title.")

# Footer
st.markdown("---")
st.caption("Built with Streamlit & Scikit-learn")
