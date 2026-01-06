import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import os
import sys

# Set visualization style
sns.set_style("whitegrid")
sns.set_context("talk")

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the clustered dataset.
    """
    if not os.path.exists(filepath):
        print(f"Error: File not found at {filepath}")
        sys.exit(1)
    return pd.read_csv(filepath)

def perform_pca(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform PCA to reduce scaled features to 2 dimensions for visualization.
    """
    # Identify scaled columns
    scaled_cols = [col for col in df.columns if col.startswith('scaled_')]
    
    if not scaled_cols:
        print("Warning: No columns starting with 'scaled_' found. Using numeric columns instead.")
        scaled_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
        # Exclude cluster_label if present
        if 'cluster_label' in scaled_cols:
            scaled_cols.remove('cluster_label')

    print(f"Using {len(scaled_cols)} features for PCA: {scaled_cols}")

    pca = PCA(n_components=2)
    components = pca.fit_transform(df[scaled_cols])
    
    pca_df = pd.DataFrame(data=components, columns=['PC1', 'PC2'])
    pca_df['cluster_label'] = df['cluster_label']
    return pca_df

def plot_pca_scatter(pca_df: pd.DataFrame, output_dir: str):
    """
    Create a scatter plot of the clusters in 2D PCA space.
    """
    plt.figure(figsize=(12, 8))
    sns.scatterplot(
        x='PC1', y='PC2', 
        hue='cluster_label', 
        palette='viridis', 
        data=pca_df, 
        legend='full',
        alpha=0.7
    )
    plt.title('Clusters Visualization (PCA Reduced)')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.legend(bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.)
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'pca_clusters_scatter.png')
    plt.savefig(output_path)
    print(f"Saved PCA scatter plot to {output_path}")
    plt.close()

def plot_cluster_distribution(df: pd.DataFrame, output_dir: str):
    """
    Create a bar chart showing the number of courses in each cluster.
    """
    plt.figure(figsize=(12, 6))
    sns.countplot(x='cluster_label', data=df, palette='viridis')
    plt.title('Number of Courses per Cluster')
    plt.xlabel('Cluster Label')
    plt.ylabel('Count')
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'cluster_distribution_bar.png')
    plt.savefig(output_path)
    print(f"Saved cluster distribution plot to {output_path}")
    plt.close()

def plot_boxplots(df: pd.DataFrame, output_dir: str):
    """
    Create box plots for key metrics across clusters.
    """
    metrics = {
        'price': 'Price',
        'content_duration': 'Content Duration (Hours)',
        'num_subscribers': 'Number of Subscribers'
    }
    
    for col, title in metrics.items():
        if col not in df.columns:
            print(f"Warning: Column '{col}' not found in dataset. Skipping boxplot.")
            continue
            
        plt.figure(figsize=(14, 8))
        
        # Use log scale for subscribers if it's too skewed, or just plot as is.
        # The user asked for "Log Subscribers (or Subscribers)". 
        # If 'num_subscribers' is very large, log scale helps visualization.
        if col == 'num_subscribers':
            # Create a temporary log column for plotting if needed, or just use yscale
            plt.yscale('log')
            title += ' (Log Scale)'
            
        sns.boxplot(x='cluster_label', y=col, data=df, palette='viridis')
        plt.title(f'{title} Distribution by Cluster')
        plt.xlabel('Cluster Label')
        plt.ylabel(title)
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, f'boxplot_{col}.png')
        plt.savefig(output_path)
        print(f"Saved boxplot for {col} to {output_path}")
        plt.close()

def print_summary(df: pd.DataFrame):
    """
    Print summary statistics for each cluster.
    """
    print("\n--- Cluster Summary Statistics ---")
    cols_to_summarize = ['price', 'content_duration', 'num_subscribers']
    
    # Filter only columns that exist
    cols_to_summarize = [c for c in cols_to_summarize if c in df.columns]
    
    if not cols_to_summarize:
        print("No key metrics found to summarize.")
        return

    summary = df.groupby('cluster_label')[cols_to_summarize].mean().round(2)
    print(summary)
    print("\n----------------------------------")

def main():
    # Define paths
    # Note: We found the file in data/clustered/, but user prompt said data/processed/.
    # We will try data/clustered/ first as it is more likely correct based on previous checks.
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'clustered', 'udemy_courses_clustered.csv')
    
    # Fallback to processed if clustered not found
    if not os.path.exists(data_path):
        data_path = os.path.join(base_dir, 'data', 'processed', 'udemy_courses_clustered.csv')
    
    output_dir = os.path.join(base_dir, 'reports', 'figures')
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading data from: {data_path}")
    df = load_data(data_path)
    
    if 'cluster_label' not in df.columns:
        print("Error: 'cluster_label' column not found in dataset. Please run K-Means training first.")
        return

    # 1. PCA & Scatter Plot
    pca_df = perform_pca(df)
    plot_pca_scatter(pca_df, output_dir)
    
    # 2. Cluster Distribution
    plot_cluster_distribution(df, output_dir)
    
    # 3. Feature Profiling (Box Plots)
    plot_boxplots(df, output_dir)
    
    # 4. Summary Stats
    print_summary(df)
    
    print(f"\nAnalysis complete. Visualizations saved to: {output_dir}")

if __name__ == "__main__":
    main()
