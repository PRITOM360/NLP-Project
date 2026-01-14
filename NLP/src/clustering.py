import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.manifold import TSNE
import umap

def evaluate_clustering(latent_vectors, k_range=range(2, 11)):
    """
    Runs KMeans for a range of k and computes evaluation metrics.
    """
    results = []
    print(f"Evaluating KMeans for k={list(k_range)}...")
    
    best_k = -1
    best_score = -1
    best_labels = None
    best_model = None

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(latent_vectors)
        
        sil = silhouette_score(latent_vectors, labels)
        ch = calinski_harabasz_score(latent_vectors, labels)
        db = davies_bouldin_score(latent_vectors, labels)
        
        print(f"k={k}: Silhouette={sil:.4f}, CH={ch:.1f}, DB={db:.4f}")
        
        results.append({
            'k': k,
            'silhouette': sil,
            'calinski_harabasz': ch,
            'davies_bouldin': db
        })
        
        if sil > best_score:
            best_score = sil
            best_k = k
            best_labels = labels
            best_model = kmeans
            
    print(f"\nBest k found: {best_k} (Silhouette: {best_score:.4f})")
    return best_k, best_labels, results

def visualize_clusters(latent_vectors, labels, output_dir):
    """
    Generates t-SNE and UMAP visualizations.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # UMAP
    print("Generating UMAP...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    embedding_umap = reducer.fit_transform(latent_vectors)
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=embedding_umap[:, 0], y=embedding_umap[:, 1], hue=labels, palette="viridis", s=50, legend="full")
    plt.title("UMAP Projection of Latent Space")
    plt.savefig(os.path.join(output_dir, "umap.png"))
    plt.close()
    
    # t-SNE
    print("Generating t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(latent_vectors)-1))
    embedding_tsne = tsne.fit_transform(latent_vectors)
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=embedding_tsne[:, 0], y=embedding_tsne[:, 1], hue=labels, palette="viridis", s=50, legend="full")
    plt.title("t-SNE Projection of Latent Space")
    plt.savefig(os.path.join(output_dir, "tsne.png"))
    plt.close()
    
    print(f"Visualizations saved to {output_dir}")

def evaluate_against_labels(latent_vectors, predicted_labels, true_labels_path):
    """
    Computes ARI and NMI against ground truth labels (if available).
    Expected true_labels_path is a .npy or text file matching the order of latent_vectors.
    """
    if not os.path.exists(true_labels_path):
        print(f"True labels file not found at {true_labels_path}. Skipping external evaluation.")
        return

    # Load labels depending on extension
    if true_labels_path.endswith('.npy'):
        true_labels = np.load(true_labels_path)
    else:
        # Assume text file with one label per line
        with open(true_labels_path, 'r') as f:
            true_labels = [line.strip() for line in f if line.strip()]
    
    # Encode string labels to integers if necessary
    if isinstance(true_labels[0], str):
        unique_labels = list(set(true_labels))
        label_map = {label: i for i, label in enumerate(unique_labels)}
        true_labels = np.array([label_map[l] for l in true_labels])
    
    if len(true_labels) != len(predicted_labels):
        print(f"Warning: Number of true labels ({len(true_labels)}) does not match samples ({len(predicted_labels)}). skipping.")
        return

    ari = adjusted_rand_score(true_labels, predicted_labels)
    nmi = normalized_mutual_info_score(true_labels, predicted_labels)
    
    print("\nExternal Evaluation (vs Ground Truth):")
    print(f"Adjusted Rand Index (ARI): {ari:.4f}")
    print(f"Normalized Mutual Info (NMI): {nmi:.4f}")

def main(args):
    if not os.path.exists(args.latent_path):
        raise FileNotFoundError(f"Latent vectors not found at {args.latent_path}")
        
    print(f"Loading latent vectors from {args.latent_path}...")
    latent_vectors = np.load(args.latent_path)
    print(f"Data shape: {latent_vectors.shape}")
    
    # 1. Clustering & Internal Evaluation
    best_k, best_labels, results = evaluate_clustering(latent_vectors, k_range=range(2, 11))
    
    # 2. Save Results
    os.makedirs(os.path.dirname(args.output_labels), exist_ok=True)
    np.save(args.output_labels, best_labels)
    print(f"Saved clustering labels to {args.output_labels}")
    
    # 3. Visualization
    visualize_clusters(latent_vectors, best_labels, args.viz_dir)
    
    # 4. External Evaluation (Optional)
    if args.true_labels:
        evaluate_against_labels(latent_vectors, best_labels, args.true_labels)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent_path", type=str, default="results/latent_visualization/latent_vectors.npy")
    parser.add_argument("--output_labels", type=str, default="results/clustering_labels.npy")
    parser.add_argument("--viz_dir", type=str, default="results/latent_visualization")
    parser.add_argument("--true_labels", type=str, help="Path to ground truth labels file (.npy or .txt) for ARI/NMI")
    
    args = parser.parse_args()
    main(args)