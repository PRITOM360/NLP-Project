import os
import argparse
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, confusion_matrix
import warnings

# Suppress warnings for cleaner output (e.g. from DBSCAN noise)
warnings.filterwarnings("ignore")

def purity_score(y_true, y_pred):
    """
    Computes clustering purity.
    """
    # Compute confusion matrix
    contingency_matrix = confusion_matrix(y_true, y_pred)
    # Return sum of max value in each column / total samples
    return np.sum(np.amax(contingency_matrix, axis=0)) / np.sum(contingency_matrix)

class ClusteringEvaluator:
    def __init__(self, output_csv="results/clustering_metrics.csv"):
        self.output_csv = output_csv
        self.results = []

    def evaluate(self, method_name, latent_vectors, true_labels=None, n_clusters=5):
        """
        Runs clustering algorithms and computes metrics for a given representation.
        """
        print(f"\nEvaluating Method: {method_name} (Shape: {latent_vectors.shape})")
        
        # 1. Algorithms to Test
        algorithms = {
            'KMeans': KMeans(n_clusters=n_clusters, random_state=42, n_init=10),
            'Agglomerative': AgglomerativeClustering(n_clusters=n_clusters),
            'DBSCAN': DBSCAN(eps=0.5, min_samples=5) # Default params, might need tuning
        }

        for alg_name, model in algorithms.items():
            try:
                # Fit
                labels = model.fit_predict(latent_vectors)
                
                # Check for single cluster or noise-only (DBSCAN)
                unique_labels = set(labels)
                if len(unique_labels) < 2:
                    print(f"  [Skipping {alg_name}] < 2 clusters found.")
                    continue
                
                # Internal Metrics
                sil = silhouette_score(latent_vectors, labels)
                ch = calinski_harabasz_score(latent_vectors, labels)
                db = davies_bouldin_score(latent_vectors, labels)
                
                result = {
                    'Method': method_name,
                    'Algorithm': alg_name,
                    'k': n_clusters,
                    'Silhouette': sil,
                    'Calinski_Harabasz': ch,
                    'Davies_Bouldin': db,
                    'ARI': np.nan,
                    'NMI': np.nan,
                    'Purity': np.nan
                }

                # External Metrics (if labels provided)
                if true_labels is not None:
                    # Align lengths if mismatched (simple truncation for safety)
                    min_len = min(len(labels), len(true_labels))
                    if min_len < len(labels):
                        labels_eval = labels[:min_len]
                        true_eval = true_labels[:min_len]
                    else:
                        labels_eval = labels
                        true_eval = true_labels

                    result['ARI'] = adjusted_rand_score(true_eval, labels_eval)
                    result['NMI'] = normalized_mutual_info_score(true_eval, labels_eval)
                    result['Purity'] = purity_score(true_eval, labels_eval)
                
                self.results.append(result)
                print(f"  {alg_name}: Sil={sil:.3f}, ARI={result['ARI']:.3f}")
                
            except Exception as e:
                print(f"  [Error {alg_name}]: {e}")

    def save_results(self):
        df = pd.DataFrame(self.results)
        os.makedirs(os.path.dirname(self.output_csv), exist_ok=True)
        df.to_csv(self.output_csv, index=False)
        print(f"\nResults saved to {self.output_csv}")
        return df

    def generate_latex_table(self, df):
        """
        Generates a LaTeX table summarizing the best score for each method.
        """
        # Select best algorithm per method based on Silhouette
        best_per_method = df.loc[df.groupby("Method")["Silhouette"].idxmax()]
        
        latex = "\n\\begin{table}[h]\n\\centering\n\\begin{tabular}{l|c|ccc|ccc}\n"
        latex += "\\hline\n"
        latex += "Method & Alg & Sil $\\uparrow$ & CH $\\uparrow$ & DB $\\downarrow$ & ARI $\\uparrow$ & NMI $\\uparrow$ & Purity $\\uparrow$ \\\\n"
        latex += "\\hline\n"
        
        for _, row in best_per_method.iterrows():
            # Format numbers
            sil = f"{row['Silhouette']:.3f}"
            ch = f"{row['Calinski_Harabasz']:.1f}"
            db = f"{row['Davies_Bouldin']:.3f}"
            ari = f"{row['ARI']:.3f}" if not np.isnan(row['ARI']) else "-"
            nmi = f"{row['NMI']:.3f}" if not np.isnan(row['NMI']) else "-"
            pur = f"{row['Purity']:.3f}" if not np.isnan(row['Purity']) else "-"
            
            latex += f"{row['Method']} & {row['Algorithm']} & {sil} & {ch} & {db} & {ari} & {nmi} & {pur} \\\\n"
            
        latex += "\\hline\n\\end{tabular}\n\\caption{Clustering performance comparison.}\n\\label{tab:results}\n\\end{table}\n"
        
        print("\n--- LaTeX Table ---\n")
        print(latex)
        print("-------------------\n")
        
        return best_per_method

def main(args):
    evaluator = ClusteringEvaluator()
    
    # Define Methods and their file paths
    # We look for files passed via args or standard locations
    methods_to_test = {}
    
    if args.methods:
        # Expected format: "Name:path.npy,Name2:path2.npy"
        for item in args.methods.split(','):
            name, path = item.split(':')
            methods_to_test[name] = path
    else:
        # Defaults
        defaults = {
            "Basic VAE": "results/latent_visualization/latent_vectors.npy",
            "Conv VAE": "results/latent_visualization/conv_latent.npy", 
            "Fused (MLP)": "results/fused_latent.npy",
            "PCA": "results/pca_latent.npy"
        }
        # Filter only existing
        methods_to_test = {k: v for k, v in defaults.items() if os.path.exists(v)}

    if not methods_to_test:
        print("No latent files found to evaluate. Provide via --methods 'Name:path.npy'")
        return

    # Load Ground Truth Labels (Optional)
    true_labels = None
    if args.labels_path and os.path.exists(args.labels_path):
        print(f"Loading labels from {args.labels_path}")
        true_labels = np.load(args.labels_path)
    
    # Run Evaluation
    for name, path in methods_to_test.items():
        try:
            vectors = np.load(path)
            evaluator.evaluate(name, vectors, true_labels, n_clusters=args.n_clusters)
        except Exception as e:
            print(f"Error loading {name} at {path}: {e}")
            
    # Save & Summarize
    df = evaluator.save_results()
    best_df = evaluator.generate_latex_table(df)
    
    # Generate Prompt
    if not best_df.empty:
        top_method = best_df.iloc[0] # Just taking first sorted by silhouette for now logic
        # Ideally find absolute max
        top_row = best_df.loc[best_df['Silhouette'].idxmax()]
        
        print("\n--- Summary Prompt for Paper ---\n")
        print(f"The evaluation results demonstrate that **{top_row['Method']}** achieves the highest clustering quality with a Silhouette Score of **{top_row['Silhouette']:.3f}** using the **{top_row['Algorithm']}** algorithm.")
        if not np.isnan(top_row['ARI']):
            print(f"Furthermore, it aligns well with ground truth labels, securing an ARI of {top_row['ARI']:.3f} and NMI of {top_row['NMI']:.3f}.")
        print("This suggests that [Reasoning: e.g., the multimodal fusion/convolutional features] successfully capture the underlying semantic structure of the dataset.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", type=str, help="Comma-separated list of 'Name:path.npy'")
    parser.add_argument("--labels_path", type=str, help="Path to ground truth labels .npy")
    parser.add_argument("--n_clusters", type=int, default=5)
    
    args = parser.parse_args()
    main(args)
