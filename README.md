# 🎓 Udemy Course Recommender System
### سیستم توصیه‌گر دوره‌های آموزشی یودمی

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-success?style=for-the-badge)

</div>

---

## 📄 درباره پروژه (About Project)

این پروژه یک سیستم هوشمند برای پیشنهاد دوره‌های آموزشی بر اساس دیتاست Udemy است. ما با استفاده از تکنیک‌های یادگیری ماشین (Machine Learning)، دوره‌هایی را پیشنهاد می‌دهیم که هم از نظر محتوایی و هم از نظر ویژگی‌های ساختاری به نیاز کاربر نزدیک باشند.

### 🎯 اهداف اصلی
- **تحلیل محتوا (Content Analysis):** کلاسترینگ دوره‌ها با استفاده از **K-Means** و TF-IDF بر روی عناوین.
- **پیشنهاد دقیق (Recommendation):** استفاده از الگوریتم **KNN** و فاصله اقلیدسی روی ویژگی‌های عددی (قیمت، سطح، محبوبیت).
- **رابط کاربری (UI):** یک محیط تعاملی وب با استفاده از **Streamlit**.

---

## 🛠 تکنولوژی‌های مورد استفاده (Tech Stack)

| دسته بندی | تکنولوژی | توضیحات |
| :--- | :--- | :--- |
| **زبان** | `Python 3.10+` | زبان اصلی پروژه |
| **داده** | `Pandas`, `NumPy` | پردازش و تحلیل داده‌ها |
| **ML** | `Scikit-Learn` | الگوریتم‌های K-Means و KNN |
| **NLP** | `NLTK`, `TF-IDF` | پردازش متن عنوان دوره‌ها |
| **UI** | `Streamlit` | رابط کاربری وب |

---

## 📂 ساختار پروژه (Directory Structure)

درک ساختار پوشه‌ها برای هماهنگی تیم ضروری است. لطفاً فایل‌های خود را دقیقاً در مسیرهای تعیین شده قرار دهید.

```text
udemy-recommender/
├── 📁 app/                 # رابط کاربری (Frontend)
│   └── main.py             # فایل اصلی اجرای استریم‌لیت
├── 📁 data/                # داده‌ها (Data)
│   ├── 📄 raw/             # فایل خام دیتاست (دانلود شده از Kaggle)
│   └── 📄 processed/       # فایل‌های تمیز و اسکیل شده (خروجی کدها)
├── 📁 models/              # مدل‌های ذخیره شده (Saved Models)
│   ├── kmeans_model.pkl    
│   └── tfidf_vectorizer.pkl
├── 📁 notebooks/           # محیط‌های آزمایشی (Jupyter Notebooks)
├── 📁 src/                 # کدهای اصلی (Source Code)
│   ├── preprocessing.py    # پیش‌پردازش داده‌ها
│   ├── model_training.py   # آموزش مدل‌های ML
│   └── recommender.py      # منطق سیستم پیشنهاددهنده
├── 📄 requirements.txt     # لیست کتابخانه‌ها
└── 📄 README.md            # مستندات پروژه
```

---

## 👥 نقش‌ها و وظایف (Roles & Responsibilities)

| نقش (Role) | وظیفه (Task) | فایل‌های مرتبط |
| :--- | :--- | :--- |
| **👨‍💻 Data Engineer** | تمیزسازی داده‌ها، مدیریت مقادیر گم‌شده، اسکیل کردن ویژگی‌ها (Log/MinMax) | `src/preprocessing.py` |
| **🧠 ML Engineer (Clustering)** | تبدیل متن به بردار (TF-IDF)، آموزش مدل K-Means برای یافتن تاپیک‌ها | `src/model_training.py` |
| **🤝 ML Engineer (Recommender)** | پیاده‌سازی منطق KNN، لود کردن مدل‌ها و تابع `recommend` | `src/recommender.py` |
| **🎨 UI Developer** | طراحی رابط کاربری، فیلترها (قیمت، سطح)، و اتصال توابع به UI | `app/main.py` |

---

## � راهنمای راه‌اندازی (Installation Guide)

### ۱. دریافت پروژه (Clone)
```bash
git clone https://github.com/mohammadha98/Udemy-Course-Recommender-System.git
cd udemy-recommender
```

### ۲. ساخت محیط مجازی (Virtual Environment)
برای جلوگیری از تداخل کتابخانه‌ها، حتما از محیط مجازی استفاده کنید.

**Windows:**
```bash
python -m venv venv
.\venv\Scripts\activate
```

**Mac/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### ۳. نصب وابستگی‌ها (Dependencies)
```bash
pip install -r requirements.txt
```

---

## 🏃‍♂️ نحوه اجرا (How to Run)

برای اجرای کامل پایپ‌لاین، دستورات زیر را به ترتیب در ترمینال وارد کنید:

#### ۱. آماده‌سازی داده‌ها
```bash
python src/preprocessing.py
```

#### ۲. آموزش مدل
```bash
python src/model_training.py
```

#### ۳. اجرای اپلیکیشن
```bash
streamlit run app/main.py
```

---

<div align="center">

**موفق باشید! 💪**
<br>
<sub>Created for the University ML Project Team</sub>

</div>
