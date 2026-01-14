import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.vae import BasicVAE

def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Data
    print(f"Loading data from {args.data_path}...")
    data_raw = np.load(args.data_path)
    
    # Flatten if needed
    if len(data_raw.shape) > 2:
        N = data_raw.shape[0]
        data_flat = data_raw.reshape(N, -1)
    else:
        data_flat = data_raw
        
    data_tensor = torch.FloatTensor(data_flat)
    data_loader = DataLoader(TensorDataset(data_tensor), batch_size=args.batch_size, shuffle=False)
    
    # Initialize Model
    input_dim = data_flat.shape[1]
    model = BasicVAE(input_dim=input_dim, latent_dim=args.latent_dim).to(device)
    
    # Load Weights
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")
        
    print(f"Loading model weights from {args.model_path}...")
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    
    latent_vectors = []
    
    print("Extracting latent vectors...")
    with torch.no_grad():
        for batch in data_loader:
            x = batch[0].to(device)
            mu, _ = model.encode(x) # We use mu as the latent representation
            latent_vectors.append(mu.cpu().numpy())
            
    latent_vectors = np.concatenate(latent_vectors, axis=0)
    
    # Save
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    np.save(args.output_path, latent_vectors)
    print(f"Saved latent vectors shape {latent_vectors.shape} to {args.output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True, help="Path to input .npy data")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained .pt model checkpoint")
    parser.add_argument("--output_path", type=str, default="results/latent_visualization/latent_vectors.npy")
    parser.add_argument("--latent_dim", type=int, default=32, help="Must match training latent dim")
    parser.add_argument("--batch_size", type=int, default=64)
    
    args = parser.parse_args()
    evaluate(args)