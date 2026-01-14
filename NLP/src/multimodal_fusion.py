import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import normalize

# --- Alignment ---
def align_data(audio_path, lyrics_path, audio_meta, lyrics_meta):
    """
    Aligns audio and lyrics data based on filenames (intersecting).
    Returns aligned audio_vecs, lyrics_vecs, and common_ids.
    """
    print("Loading data for alignment...")
    audio_vecs = np.load(audio_path)
    lyrics_vecs = np.load(lyrics_path)
    
    with open(audio_meta, 'r') as f:
        audio_files = [os.path.splitext(line.strip())[0] for line in f]
        
    with open(lyrics_meta, 'r') as f:
        lyrics_files = [os.path.splitext(line.strip())[0] for line in f]
        
    # Create Dictionaries
    audio_dict = {name: vec for name, vec in zip(audio_files, audio_vecs)}
    lyrics_dict = {name: vec for name, vec in zip(lyrics_files, lyrics_vecs)}
    
    # Find Intersection
    common_ids = sorted(list(set(audio_dict.keys()) & set(lyrics_dict.keys())))
    
    if not common_ids:
        print("Warning: No matching IDs found between audio and lyrics!")
        return None, None, []
        
    print(f"Found {len(common_ids)} overlapping tracks.")
    
    aligned_audio = np.stack([audio_dict[uid] for uid in common_ids])
    aligned_lyrics = np.stack([lyrics_dict[uid] for uid in common_ids])
    
    return aligned_audio, aligned_lyrics, common_ids

# --- Fusion Model ---
class FusionMLP(nn.Module):
    def __init__(self, audio_dim, lyrics_dim, output_dim=64, hidden_dim=128):
        super(FusionMLP, self).__init__()
        
        # Audio Encoder
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # Lyrics Encoder
        self.lyrics_proj = nn.Sequential(
            nn.Linear(lyrics_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        self.fusion_head = nn.Linear(output_dim * 2, output_dim)
        
    def forward(self, audio_emb, lyrics_emb):
        # Project both to shared dimension
        a_feat = self.audio_proj(audio_emb)
        l_feat = self.lyrics_proj(lyrics_emb)
        
        # Method 1: Concatenation -> Dense
        cat = torch.cat([a_feat, l_feat], dim=1)
        fused = self.fusion_head(cat)
        
        # Normalize for cosine similarity tasks
        fused = torch.nn.functional.normalize(fused, p=2, dim=1)
        a_feat = torch.nn.functional.normalize(a_feat, p=2, dim=1)
        l_feat = torch.nn.functional.normalize(l_feat, p=2, dim=1)
        
        return fused, a_feat, l_feat

# --- Contrastive Loss ---
class ContrastiveLoss(nn.Module):
    """
    InfoNCE / CLIP Loss: Maximizes diagonal (matching pairs) in similarity matrix.
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss()
        
    def forward(self, audio_feat, lyrics_feat):
        # audio_feat, lyrics_feat are (Batch, Dim) and Normalized
        
        # Similarity Matrix (Batch x Batch)
        logits = torch.matmul(audio_feat, lyrics_feat.T) / self.temperature
        
        # Targets are 0, 1, 2, ... BatchSize-1 (Diagonal)
        labels = torch.arange(logits.shape[0]).to(logits.device)
        
        loss_a = self.cross_entropy(logits, labels)
        loss_l = self.cross_entropy(logits.T, labels)
        
        return (loss_a + loss_l) / 2

# --- Evaluation ---
def evaluate_clustering(latent_vectors, true_labels=None, n_clusters=5):
    print("\nRunning Clustering Evaluation...")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(latent_vectors)
    
    sil = silhouette_score(latent_vectors, labels)
    print(f"Silhouette Score (k={n_clusters}): {sil:.4f}")
    
    if true_labels is not None:
        # Filter true_labels to match aligned data size
        # NOTE: This assumes true_labels passed in matches the ALIGNED data order.
        # In a real pipeline, we'd need to align labels too. 
        # For now, we skip if lengths differ.
        if len(true_labels) == len(labels):
            ari = adjusted_rand_score(true_labels, labels)
            nmi = normalized_mutual_info_score(true_labels, labels)
            print(f"ARI: {ari:.4f}, NMI: {nmi:.4f}")
        else:
            print(f"Skipping ARI/NMI: Label count {len(true_labels)} != Data count {len(labels)}")
    
    return labels

def main(args):
    # 1. Align Data
    audio_np, lyrics_np, ids = align_data(
        args.audio_path, args.lyrics_path, args.audio_meta, args.lyrics_meta
    )
    
    if audio_np is None:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Mode A: Simple Concatenation
    if args.mode == "concat":
        print("\nMode: Simple Concatenation")
        # Normalize individually before concat
        a_norm = normalize(audio_np)
        l_norm = normalize(lyrics_np)
        fused_vectors = np.hstack([a_norm, l_norm])
    
    # Mode B: Learned Fusion (Contrastive Training)
    elif args.mode == "mlp":
        print("\nMode: Learned MLP Fusion (Contrastive)")
        
        # Setup Tensors
        dataset = TensorDataset(torch.FloatTensor(audio_np), torch.FloatTensor(lyrics_np))
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
        
        # Initialize Model
        model = FusionMLP(
            audio_dim=audio_np.shape[1], 
            lyrics_dim=lyrics_np.shape[1],
            output_dim=args.output_dim
        ).to(device)
        
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        criterion = ContrastiveLoss(temperature=0.1)
        
        # Training Loop
        print(f"Training for {args.epochs} epochs...")
        model.train()
        for epoch in range(args.epochs):
            total_loss = 0
            for a_batch, l_batch in dataloader:
                a_batch, l_batch = a_batch.to(device), l_batch.to(device)
                
                optimizer.zero_grad()
                fused, a_proj, l_proj = model(a_batch, l_batch)
                
                # Contrastive Loss between projected audio and lyrics
                loss = criterion(a_proj, l_proj)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if (epoch+1) % 5 == 0:
                print(f"Epoch {epoch+1}: Loss = {total_loss / len(dataloader):.4f}")
        
        # Extract Fused Vectors
        model.eval()
        all_fused = []
        full_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        with torch.no_grad():
            for a_batch, l_batch in full_loader:
                a_batch, l_batch = a_batch.to(device), l_batch.to(device)
                fused, _, _ = model(a_batch, l_batch)
                all_fused.append(fused.cpu().numpy())
        
        fused_vectors = np.concatenate(all_fused, axis=0)

    # 3. Save Results
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    np.save(args.output_path, fused_vectors)
    print(f"Saved fused vectors shape {fused_vectors.shape} to {args.output_path}")
    
    # 4. Save Aligned Metadata (for reference)
    aligned_meta_path = args.output_path.replace(".npy", "_ids.txt")
    with open(aligned_meta_path, 'w') as f:
        for uid in ids:
            f.write(f"{uid}\n")
    
    # 5. Evaluate
    # Load labels if provided (optional)
    true_labels = None
    if args.labels_path and os.path.exists(args.labels_path):
        # We need to align labels too. This is complex without a dict.
        # For simplicity, we assume the labels_path file corresponds to the 
        # ORIGINAL audio order, which makes alignment tricky here.
        # In a real app, load labels into a dict {id: label} and align above.
        pass
        
    evaluate_clustering(fused_vectors, n_clusters=args.n_clusters)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    # Inputs
    parser.add_argument("--audio_path", default="results/latent_visualization/latent_vectors.npy")
    parser.add_argument("--lyrics_path", default="data/processed/lyrics_embeddings.npy")
    parser.add_argument("--audio_meta", default="data/processed/audio_filenames.txt")
    parser.add_argument("--lyrics_meta", default="data/processed/lyrics_filenames.txt")
    parser.add_argument("--labels_path", default=None, help="Path to ground truth labels for ARI/NMI")
    
    # Output
    parser.add_argument("--output_path", default="results/fused_latent.npy")
    
    # Config
    parser.add_argument("--mode", choices=["concat", "mlp"], default="mlp")
    parser.add_argument("--output_dim", type=int, default=64)
    parser.add_argument("--n_clusters", type=int, default=5)
    
    # Training
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    
    args = parser.parse_args()
    main(args)
