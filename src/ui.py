import streamlit as st
import os
import pandas as pd
from recommender import CourseRecommender

# Set page configuration
st.set_page_config(
    page_title="سیستم پیشنهاد دوره‌های یودمی",
    page_icon="📚",
    layout="wide"
)

# Title and description
st.title("📚 سیستم پیشنهاد دوره‌های یودمی")
st.markdown("""
این برنامه بر اساس شباهت محتوا و خوشه‌بندی، دوره‌های یودمی را پیشنهاد می‌دهد.
عنوان یک دوره را وارد کنید تا دوره‌های مشابه را بیابید!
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
        st.error("بارگذاری داده‌ها ناموفق بود. لطفاً بررسی کنید مدل‌ها و داده‌ها تولید شده باشند.")
        # Provide option to see what paths were tried
        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(base_dir)
        st.info(f"مسیر داده: {os.path.join(project_root, 'data', 'clustered', 'udemy_courses_clustered.csv')}")
        st.stop()
        
except Exception as e:
    st.error(f"خطا در راه‌اندازی سامانه پیشنهاددهنده: {e}")
    st.stop()

# Sidebar for configuration
st.sidebar.header("تنظیمات")
n_recommendations = st.sidebar.slider(
    "تعداد پیشنهادها",
    min_value=1,
    max_value=20,
    value=5,
    step=1
)

# Filters
st.sidebar.subheader("فیلترها")

# Dynamic ranges
max_price = 200.0
max_duration = 100.0
if recommender.data is not None:
    if 'price' in recommender.data.columns:
        max_price = float(recommender.data['price'].max())
    if 'content_duration' in recommender.data.columns:
        max_duration = float(recommender.data['content_duration'].max())

price_range = st.sidebar.slider(
    "بازه قیمت (دلار)",
    min_value=0.0,
    max_value=max_price,
    value=(0.0, max_price),
    step=5.0
)

duration_range = st.sidebar.slider(
    "مدت زمان (ساعت)",
    min_value=0.0,
    max_value=max_duration,
    value=(0.0, max_duration),
    step=1.0
)

# Level Filter
level_display = ['همه سطوح', 'سطح مبتدی', 'سطح متوسط', 'سطح پیشرفته']
level_values = ['All Levels', 'Beginner Level', 'Intermediate Level', 'Expert Level']
selected_level_label = st.sidebar.selectbox("سطح دشواری", level_display)
selected_level = level_values[level_display.index(selected_level_label)]

# Main input area
course_title = st.text_input("عنوان دوره را وارد کنید:", placeholder="مثلاً: Python for Beginners")

if st.button("دریافت پیشنهادها", type="primary"):
    if course_title:
        with st.spinner("در حال یافتن پیشنهادها..."):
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
                st.success(f"{len(recommendations)} پیشنهاد یافت شد!")
                
                # Display recommendations
                # Display the columns mentioned in requirements
                st.dataframe(
                    recommendations,
                    use_container_width=True,
                    column_config={
                        "url": st.column_config.LinkColumn("لینک دوره"),
                        "similarity_score": st.column_config.ProgressColumn(
                            "شباهت",
                            format="%.2f",
                            min_value=0,
                            max_value=1,
                        ),
                        "price": st.column_config.NumberColumn(
                            "قیمت",
                            format="$%.2f"
                        ),
                        "content_duration": st.column_config.NumberColumn(
                            "مدت زمان (ساعت)",
                            format="%.1f"
                        )
                    }
                )
            else:
                st.warning("هیچ پیشنهادی مطابق معیارهای شما یافت نشد. فیلترها را تغییر دهید یا عنوان دیگری وارد کنید.")
    else:
        st.warning("لطفاً عنوان دوره را وارد کنید.")

# Footer
st.markdown("---")
st.caption("ساخته شده با Streamlit و Scikit-learn")
