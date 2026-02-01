import pandas as pd
import os

def sample_clusters():
    # Define path to the clustered dataset
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(base_dir)
    data_path = os.path.join(project_root, "data", "clustered", "udemy_courses_clustered.csv")
    
    print(f"📂 Loading data from: {data_path}")
    
    if not os.path.exists(data_path):
        print("❌ File not found! Please ensure 'src/model_training.py' has been run.")
        return

    try:
        df = pd.read_csv(data_path)
        print(f"✅ Loaded dataset with {len(df)} records.")
        
        if 'cluster_label' not in df.columns:
            print("❌ 'cluster_label' column not found in dataset.")
            return
            
        # Get unique clusters
        clusters = sorted(df['cluster_label'].unique())
        print(f"🔢 Found {len(clusters)} unique clusters: {clusters}")
        
        print("\n" + "="*80)
        print(f"{'Cluster':<10} | {'Subject':<20} | {'Course Title'}")
        print("="*80)
        
        # Sample 3 courses from each cluster
        for cluster in clusters:
            cluster_data = df[df['cluster_label'] == cluster]
            
            # Sample up to 3 courses (handle cases where cluster has < 3 items)
            n_samples = min(3, len(cluster_data))
            samples = cluster_data.sample(n=n_samples, random_state=42)
            
            for _, row in samples.iterrows():
                title = row['course_title']
                subject = row['subject']
                # Truncate long titles for display
                if len(title) > 60:
                    title = title[:57] + "..."
                    
                print(f"{cluster:<10} | {subject:<20} | {title}")
            
            print("-" * 80)
            
    except Exception as e:
        print(f"❌ An error occurred: {e}")

if __name__ == "__main__":
    sample_clusters()
