import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.decomposition import PCA
import joblib

# --- Simple Autoencoder Model ---
class Autoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dims=[512, 256], latent_dim=32):
        super(Autoencoder, self).__init__()
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, h_dim))
            encoder_layers.append(nn.ReLU())
            prev_dim = h_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        self.fc_latent = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Decoder
        decoder_layers = []
        reversed_hidden = hidden_dims[::-1]
        prev_dim = latent_dim
        for h_dim in reversed_hidden:
            decoder_layers.append(nn.Linear(prev_dim, h_dim))
            decoder_layers.append(nn.ReLU())
            prev_dim = h_dim
            
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        h = self.encoder(x)
        z = self.fc_latent(h)
        recon = self.decoder(z)
        return recon, z

def run_pca(data, n_components=32, output_path="results/pca_latent.npy"):
    print(f"Running PCA (n_components={n_components})...")
    # Flatten if needed
    if len(data.shape) > 2:
        data_flat = data.reshape(data.shape[0], -1)
    else:
        data_flat = data
        
    pca = PCA(n_components=n_components, random_state=42)
    latent_pca = pca.fit_transform(data_flat)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, latent_pca)
    print(f"Saved PCA latent shape {latent_pca.shape} to {output_path}")

def train_autoencoder(data, args, output_path="results/ae_latent.npy"):
    print("Training Baseline Autoencoder...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Preprocess
    if len(data.shape) > 2:
        data_flat = data.reshape(data.shape[0], -1)
    else:
        data_flat = data
        
    dataset = TensorDataset(torch.FloatTensor(data_flat))
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    # Model
    input_dim = data_flat.shape[1]
    model = Autoencoder(input_dim=input_dim, latent_dim=args.latent_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    # Train Loop
    model.train()
    for epoch in range(args.epochs):
        total_loss = 0
        for batch in dataloader:
            x = batch[0].to(device)
            optimizer.zero_grad()
            recon, z = model(x)
            loss = criterion(recon, x)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        if (epoch+1) % 10 == 0:
            print(f"AE Epoch {epoch+1}/{args.epochs} - Loss: {total_loss/len(dataloader):.4f}")
            
    # Extract Latents
    model.eval()
    latents = []
    full_loader = DataLoader(dataset, batch_size=64, shuffle=False)
    with torch.no_grad():
        for batch in full_loader:
            x = batch[0].to(device)
            _, z = model(x)
            latents.append(z.cpu().numpy())
            
    latents = np.concatenate(latents, axis=0)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, latents)
    print(f"Saved Autoencoder latent shape {latents.shape} to {output_path}")

def main(args):
    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"Data not found: {args.data_path}")
        
    data = np.load(args.data_path)
    print(f"Loaded data: {data.shape}")
    
    # 1. PCA Baseline
    run_pca(data, n_components=args.latent_dim, output_path=args.pca_out)
    
    # 2. Autoencoder Baseline
    train_autoencoder(data, args, output_path=args.ae_out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="data/processed/audio_mfcc.npy")
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--pca_out", default="results/baselines/pca_latent.npy")
    parser.add_argument("--ae_out", default="results/baselines/ae_latent.npy")
    
    args = parser.parse_args()
    main(args)
