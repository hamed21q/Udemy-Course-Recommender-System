import pandas as pd
import numpy as np
import os
import kagglehub
from kagglehub import KaggleDatasetAdapter
from sklearn.preprocessing import MinMaxScaler

# تنظیمات نمایش پانداس
pd.set_option('display.max_columns', None)

def load_data(save_raw_path='data/raw/udemy_courses.csv'):
    """
    Load data from KaggleHub or local raw file.
    If local file doesn't exist, it downloads from Kaggle and saves a copy.
    """
    print("⏳ [Data Engineer] Loading dataset...")
    
    # اگر فایل قبلاً ذخیره شده، از لوکال بخوان (برای سرعت بیشتر در دفعات بعد)
    if os.path.exists(save_raw_path):
        print(f"✅ Found local raw data at {save_raw_path}")
        return pd.read_csv(save_raw_path)
    
    try:
        # استفاده از کدی که شما فرستادید برای دانلود
        print("⬇️ Downloading from KaggleHub...")
        df = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            "andrewmvd/udemy-courses",
            "" # file_path argument
        )
        
        # اطمینان از ساخت پوشه
        os.makedirs(os.path.dirname(save_raw_path), exist_ok=True)
        
        # ذخیره نسخه خام برای استفاده‌های بعدی
        df.to_csv(save_raw_path, index=False)
        print(f"✅ Dataset downloaded and saved to {save_raw_path}")
        return df
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None

def clean_data(df):
    """
    Perform basic data cleaning:
    - Drop duplicates
    - Parse dates
    - Remove useless columns for ML
    """
    print("🧹 [Data Engineer] Cleaning data...")
    
    # 1. حذف تکراری‌ها بر اساس ID دوره
    initial_count = len(df)
    df = df.drop_duplicates(subset=['course_id'])
    print(f"   - Removed {initial_count - len(df)} duplicate records.")
    
    # 2. تبدیل تاریخ انتشار به فرمت datetime (شاید برای تحلیل‌های بعدی لازم شود)
    df['published_timestamp'] = pd.to_datetime(df['published_timestamp'])
    
    # 3. حذف ستون url (چون در یادگیری ماشین استفاده نمی‌شود، اما در UI شاید لازم باشد. 
    # پس فعلا نگه می‌داریم اما اگر ID ایندکس باشد بهتر است)
    
    return df

def preprocess_features(df):
    """
    Feature Engineering specifically for K-Means & KNN:
    - Log Transform on skewed data (subscribers, reviews)
    - Encoding Categorical data (level, is_paid)
    - Min-Max Scaling on numerical features
    """
    print("🔧 [Data Engineer] Feature Engineering...")
    
    df_processed = df.copy()
    
    # --- 1. Log Transformation ---
    # داده‌های تعداد مشترکین و نظرات معمولاً چولگی (Skewness) زیادی دارند.
    # log(x + 1) را اعمال می‌کنیم تا صفرها مشکل ایجاد نکنند.
    df_processed['log_subscribers'] = np.log1p(df_processed['num_subscribers'])
    df_processed['log_reviews'] = np.log1p(df_processed['num_reviews'])
    
    # --- 2. Categorical Encoding ---
    # تبدیل سطح دشواری به عدد (Ordinal Encoding) چون ترتیب مهم است
    level_mapping = {
        'All Levels': 0,
        'Beginner Level': 1,
        'Intermediate Level': 2,
        'Expert Level': 3
    }
    df_processed['level_encoded'] = df_processed['level'].map(level_mapping).fillna(0)
    
    # تبدیل is_paid به عدد (True=1, False=0)
    df_processed['is_paid_encoded'] = df_processed['is_paid'].astype(int)
    
    # --- 3. Scaling ---
    # نرمال‌سازی ویژگی‌ها بین 0 و 1 برای الگوریتم‌های فاصله‌محور (KNN/K-Means)
    scaler = MinMaxScaler()
    
    # ستون‌هایی که باید اسکیل شوند
    features_to_scale = [
        'price', 
        'content_duration', 
        'log_subscribers', 
        'log_reviews', 
        'level_encoded',
        'num_lectures'
    ]
    
    # ساخت نام ستون‌های جدید اسکیل شده
    scaled_columns = [f"scaled_{col}" for col in features_to_scale]
    
    # اعمال اسکیلر
    df_processed[scaled_columns] = scaler.fit_transform(df_processed[features_to_scale])
    
    print("✅ Feature Engineering Complete.")
    print(f"   - Created scaled features: {scaled_columns}")
    
    return df_processed

def save_processed_data(df, path='data/processed/udemy_courses_processed.csv'):
    """Save the final dataframe ready for ML."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"💾 [Data Engineer] Processed data saved to {path}")

# --- Execution Block (برای تست کد توسط خودتان) ---
if __name__ == "__main__":
    # 1. Load
    raw_df = load_data()
    
    if raw_df is not None:
        # 2. Clean
        cleaned_df = clean_data(raw_df)
        
        # 3. Feature Engineering
        final_df = preprocess_features(cleaned_df)
        
        # 4. Save
        save_processed_data(final_df)
        
        print("\n--- Sample of Processed Data ---")
        cols_to_show = ['course_title', 'scaled_price', 'scaled_content_duration', 'scaled_level_encoded']
        print(final_df[cols_to_show].head())
