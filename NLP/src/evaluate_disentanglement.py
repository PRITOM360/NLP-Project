import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from src.vae import BasicVAE
# Use BasicVAE for generic traversing, can be adapted for CVAE if needed

def traverse_latent_space(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Load Data just to get input dim
    # In real scenario, store input_dim in config
    data_sample = np.load(args.data_path)[0] # Load one sample
    input_dim = np.prod(data_sample.shape)
    
    # 2. Load Model
    model = BasicVAE(input_dim=input_dim, latent_dim=args.latent_dim).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    
    # 3. Traversal
    # We will traverse top N dimensions
    traversal_range = torch.linspace(-3, 3, steps=10).to(device)
    
    print(f"Traversing top {args.n_dims} latent dimensions...")
    
    for dim in range(args.n_dims):
        # Base vector (zeros)
        z = torch.zeros(1, args.latent_dim).to(device)
        
        reconstructions = []
        for val in traversal_range:
            z_temp = z.clone()
            z_temp[0, dim] = val
            
            with torch.no_grad():
                recon = model.decode(z_temp)
                
            reconstructions.append(recon.cpu().numpy().reshape(data_sample.shape))
            
        # 4. Visualization (assuming spectrogram-like 2D or 1D)
        # If 1D, plot lines. If 2D, plot images.
        sample_shape = data_sample.shape
        
        plt.figure(figsize=(15, 2))
        
        if len(sample_shape) == 2: # Spectrogram (Freq, Time)
            # Concat horizontally
            grid = np.concatenate(reconstructions, axis=1)
            plt.imshow(grid, origin='lower', aspect='auto', cmap='viridis')
            plt.title(f"Latent Dimension {dim} Traversal (-3 to 3)")
            plt.colorbar()
        else: 
            # 1D feature (like MFCC flat or raw vector)
            # Plot as heatmap of features
            grid = np.concatenate([r.reshape(-1, 1) for r in reconstructions], axis=1)
            plt.imshow(grid, origin='lower', aspect='auto', cmap='viridis')
            plt.title(f"Latent Dimension {dim} Traversal")
            
        plt.tight_layout()
        save_path = os.path.join(args.output_dir, f"traversal_dim_{dim}.png")
        plt.savefig(save_path)
        plt.close()
        print(f"Saved {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True, help="Needed for input shape inference")
    parser.add_argument("--output_dir", type=str, default="results/latent_visualization/traversal")
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--n_dims", type=int, default=5, help="Number of dimensions to traverse")
    
    args = parser.parse_args()
    traverse_latent_space(args)
